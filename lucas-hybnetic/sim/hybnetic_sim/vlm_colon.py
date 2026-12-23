"""Colon frames: can Qwen point at a lesion, and can it be taught a new finding from words?

Frames come from ``spotter collect`` (128 x 128, full label maps; values 1 + ALL_KINDS index).
Training data never contains the held-out findings (bleeding spot, cancer-like mass): the known set
is collected with the default kinds, the held-out set with ``--kinds`` including them.

1. Localisation, known kinds (bump, rough patch, narrowing) on held-out scenes:
       "Locate the <name> in this image and output its bbox coordinates in JSON format."
   Scored as pointing accuracy (box centre on the lesion's pixels, 3 px tolerance) and IoU with the
   lesion's bounding box. Models: off-the-shelf Qwen, Qwen + LoRA trained on known kinds with yes/no
   and box answers, and a small fully convolutional detector trained on the same frames.
2. New findings (bleeding, mass) that no model trained on:
     - yes/no AUROC for Qwen given the medical name ("a bleeding spot", "a cancerous mass": what
       Qwen already knows, zero labelled frames), a description of the appearance only that avoids
       the words bleeding / blood / tumour / cancer (can a doctor teach something with no name?),
       name and appearance together, and a wrong description
       (the bleeding is described as the red stain decoy; the mass as a narrowing), plus the red
       colour filter (bleeding is red, and so are the decoys);
     - localisation from the description.
   Frames with a decoy and no target are reported separately (hard negatives).
3. CLIP-type baselines (a smaller model that also matches images to words): general SigLIP and
   medical BiomedCLIP, with the same four prompt types, as they come and with a small adapter trained
   on the known kinds (the counterpart of the Qwen LoRA). They answer yes/no only (no boxes).
   BiomedCLIP needs ``pip install open_clip_torch``.

    # frames: known kinds (copy the colon thread's, or collect), then held-out kinds
    for w in 0 1 2 3; do python -m hybnetic_sim.spotter collect --frames 2600 --worker $w; done
    for w in 10 11; do python -m hybnetic_sim.spotter collect --frames 1500 --worker $w --name heldout \\
        --kinds bump,rough,narrowing,decoy,bleeding,mass; done
    python -m hybnetic_sim.vlm_colon --known data/colon_frames/colon_w*.npz \\
        --heldout data/colon_frames/heldout_w*.npz --out runs/vlm_colon
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from .colon_lesions import ALL_KINDS, FINDINGS, HELD_OUT, NAMES
from .vlm_eval import auroc

CTX = 'This image is from a small camera at the tip of a catheter moving inside a colon phantom. '
ARTICLE = {'bump': 'a raised bump', 'rough': 'a rough patch', 'narrowing': 'a narrowing',
           'decoy': 'a red stain', 'bleeding': 'a bleeding spot', 'mass': 'a cancerous mass'}
DESC = {   # appearance only: no "bleeding", "blood", "tumour", "cancer"
    'bump': 'a smooth raised dome on the wall, the same colour as the wall',
    'rough': 'a small patch of many tiny nodules on the wall, the same colour as the wall',
    'narrowing': 'a ring around the whole tube that makes the opening smaller',
    'bleeding': 'an irregular dark-red, almost brown patch on the wall, darkest in the middle, '
                'with a few small dark-red drops trailing away from it',
    'mass': 'an irregular raised lump with a bumpy, pinkish rim around a sunken, darker, uneven centre',
}
WRONG = {'bleeding': 'a round, evenly bright red disc with a sharp edge',          # = the decoy
         'mass': DESC['narrowing']}
MIN_PX = 12


def value(kind):
    return 1 + ALL_KINDS.index(kind)


def load(paths):
    parts = [dict(np.load(p)) for p in paths]
    off, scenes = 0, []
    for p in parts:                      # make scene ids unique across files
        scenes.append(p['scene'] + off)
        off = scenes[-1].max() + 1
    return {'images': np.concatenate([p['images'] for p in parts]),
            'maps': np.concatenate([p['maps'] for p in parts]), 'scene': np.concatenate(scenes)}


def bbox(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)


def yes_no_question(kind, mode):
    """mode: name (medical name, what Qwen already knows), correct (appearance only, no name),
    both (name and appearance), wrong (a wrong appearance, no name)."""
    q = f'Is there {ARTICLE[kind]} visible in this image? Answer Yes or No.'
    if mode == 'name':
        return CTX + q
    if mode == 'both':
        return CTX + f'{ARTICLE[kind].capitalize()} looks like {DESC[kind]}. ' + q
    desc = DESC[kind] if mode == 'correct' else WRONG[kind]
    return CTX + f'We are looking for {desc}. Is there one visible in this image? Answer Yes or No.'


def locate_question(kind, mode='name'):
    what = {'name': ARTICLE[kind], 'desc': f'the spot that looks like {DESC[kind]}',
            'both': f'{ARTICLE[kind]} ({DESC[kind]})'}[mode]
    return CTX + f'Locate {what} in this image and output its bbox coordinates in JSON format.'


def box_answer(mask, kind, scale):
    if mask.sum() < MIN_PX:
        return f'There is no {NAMES[kind]} in this image.'
    b = (bbox(mask) * scale).round().astype(int).tolist()
    return json.dumps([{'bbox_2d': b, 'label': NAMES[kind]}])


def parse_box(text, scale, size):
    m = re.search(r'bbox_2d"?\s*:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)', text)
    if not m:
        return None
    b = np.array([float(v) for v in m.groups()]) / scale
    return np.clip(b, 0, size)


def score_box(pred, mask):
    if pred is None:
        return 0.0, 0.0
    cx, cy = int((pred[0] + pred[2]) / 2), int((pred[1] + pred[3]) / 2)
    y0, y1, x0, x1 = max(cy - 3, 0), cy + 4, max(cx - 3, 0), cx + 4
    hit = float(mask[y0:y1, x0:x1].any())
    g = bbox(mask)
    iw = max(0.0, min(pred[2], g[2]) - max(pred[0], g[0]))
    ih = max(0.0, min(pred[3], g[3]) - max(pred[1], g[1]))
    inter = iw * ih
    union = (pred[2] - pred[0]) * (pred[3] - pred[1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter
    return hit, float(inter / union) if union > 0 else 0.0


# ---------------------------------------------------------------- Qwen

class QwenColon:
    def __init__(self, model_id, upscale, lora_rank=None):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map='cuda')
        self.proc = AutoProcessor.from_pretrained(model_id)
        tok = self.proc.tokenizer
        self.tok = tok
        self.yes = [tok.encode(w, add_special_tokens=False)[0] for w in ('Yes', ' Yes', 'yes')]
        self.no = [tok.encode(w, add_special_tokens=False)[0] for w in ('No', ' No', 'no')]
        self.upscale = upscale
        if lora_rank:
            from peft import LoraConfig, get_peft_model
            self.model.gradient_checkpointing_enable()
            self.model.enable_input_require_grads()
            self.model = get_peft_model(self.model, LoraConfig(
                r=lora_rank, lora_alpha=2 * lora_rank, lora_dropout=0.05, task_type='CAUSAL_LM',
                target_modules=r'.*(language_model|model\.layers).*\.(q_proj|k_proj|v_proj|o_proj)$'))

    def _inputs(self, img, text, answer=None):
        from PIL import Image
        im = Image.fromarray(img).resize((self.upscale, self.upscale), Image.BICUBIC)
        msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}]
        prompt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full = prompt + (answer + '<|im_end|>' if answer is not None else '')
        return self.proc(text=[full], images=[im], return_tensors='pt').to(self.model.device), prompt, im

    def p_yes(self, img, text):
        inputs, _, _ = self._inputs(img, text)
        with self.torch.no_grad():
            lg = self.model(**inputs).logits[0, -1].float()
        return float(self.torch.sigmoid(lg[self.yes].logsumexp(0) - lg[self.no].logsumexp(0)))

    def generate(self, img, text, max_new=64):
        inputs, _, _ = self._inputs(img, text)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        return self.tok.decode(out[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)

    def lm_loss(self, img, text, answer):
        """Cross-entropy on the answer tokens only."""
        inputs, prompt, im = self._inputs(img, text, answer)
        n_prompt = self.proc(text=[prompt], images=[im], return_tensors='pt')['input_ids'].shape[1]
        labels = inputs['input_ids'].clone()
        labels[:, :n_prompt] = -100
        return self.model(**inputs, labels=labels).loss


# ---------------------------------------------------------------- detector baseline

def train_detector(x, maps, steps, device):
    """Tiny fully convolutional net: per-pixel class over background + FINDINGS (+ decoy)."""
    import torch
    nn = torch.nn
    n_cls = 1 + len(FINDINGS) + 1
    net = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=2, dilation=2), nn.ReLU(), nn.Conv2d(128, 128, 3, padding=4, dilation=4),
        nn.ReLU(), nn.Conv2d(128, n_cls, 1), nn.Upsample(scale_factor=4, mode='bilinear')).to(device)
    lab = np.where(maps <= len(FINDINGS) + 1, maps, 0).astype(np.int64)     # held-out never present here
    w = torch.tensor([0.1] + [1.0] * (n_cls - 1), device=device)    # lesions are ~1 % of pixels
    opt = torch.optim.AdamW(net.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    rng = np.random.default_rng(0)
    for k in range(steps):
        i = rng.integers(len(x), size=32)
        xb = torch.as_tensor(x[i], device=device).permute(0, 3, 1, 2).float() / 255
        yb = torch.as_tensor(lab[i], device=device)
        if rng.random() < 0.5:
            xb, yb = xb.flip(3), yb.flip(2)
        loss = nn.functional.cross_entropy(net(xb), yb, weight=w)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (k + 1) % 1000 == 0:
            print(f'  detector step {k + 1}/{steps} loss {float(loss.detach()):.3f}', flush=True)
    net.eval()
    return net


def detector_box(net, img, kind, device):
    import torch
    with torch.no_grad():
        p = torch.softmax(net(torch.as_tensor(img[None], device=device).permute(0, 3, 1, 2).float() / 255), 1)
    m = (p[0, value(kind)] > 0.5).cpu().numpy()
    return bbox(m) if m.sum() >= 4 else None


# ---------------------------------------------------------------- CLIP-type baselines

CLIP_MODELS = {
    'siglip': 'google/siglip-so400m-patch14-384',                                  # general
    'biomedclip': 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',  # medical
}


def clip_text(kind, mode):
    if mode == 'neg':
        return 'a camera image of the smooth wall of a colon phantom with nothing unusual on it'
    what = {'name': ARTICLE[kind], 'correct': DESC[kind], 'both': f'{ARTICLE[kind]}, {DESC[kind]}',
            'wrong': WRONG.get(kind, '')}[mode]
    return f'a camera image of {what} on the wall of a colon phantom'


class Clip:
    """Image and text embeddings (L2-normalised) from SigLIP (transformers) or BiomedCLIP (open_clip)."""

    def __init__(self, name, device):
        import torch
        self.torch, self.device, self.name = torch, device, name
        if name == 'biomedclip':
            import open_clip
            self.model, self.pre = open_clip.create_model_from_pretrained(CLIP_MODELS[name])
            self.tok = open_clip.get_tokenizer(CLIP_MODELS[name])
            self.model = self.model.to(device).eval()
        else:
            from transformers import AutoModel, AutoProcessor
            self.model = AutoModel.from_pretrained(CLIP_MODELS[name], dtype=torch.float16).to(device).eval()
            self.proc = AutoProcessor.from_pretrained(CLIP_MODELS[name])

    @staticmethod
    def _t(x):
        return x if hasattr(x, 'norm') else getattr(x, 'pooler_output', x[0])

    def images(self, imgs, batch=64):
        from PIL import Image
        torch, out = self.torch, []
        with torch.no_grad():
            for s in range(0, len(imgs), batch):
                ims = [Image.fromarray(i) for i in imgs[s:s + batch]]
                if self.name == 'biomedclip':
                    e = self.model.encode_image(torch.stack([self.pre(i) for i in ims]).to(self.device))
                else:
                    px = self.proc(images=ims, return_tensors='pt')['pixel_values'].to(self.device, torch.float16)
                    e = self._t(self.model.get_image_features(pixel_values=px))
                out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu())
        return torch.cat(out)

    def texts(self, texts):
        torch = self.torch
        with torch.no_grad():
            if self.name == 'biomedclip':
                e = self.model.encode_text(self.tok(texts).to(self.device))
            else:
                t = self.proc(text=texts, padding='max_length', truncation=True, max_length=64,
                              return_tensors='pt').to(self.device)
                e = self._t(self.model.get_text_features(**t))
        return torch.nn.functional.normalize(e.float(), dim=-1).cpu()


def train_clip_adapter(E, labels, T, torch, epochs=30):
    """Residual linear map on frozen image embeddings, trained so cos(adapted image, text) separates
    known kinds present / absent. E: (N, d); labels: list of (frame row, text row, 0/1); T: (M, d)."""
    d = E.shape[1]
    W = torch.zeros(d, d, requires_grad=True)
    scale = torch.tensor(10.0, requires_grad=True)
    bias = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.Adam([W, scale, bias], lr=1e-3)
    rows = torch.as_tensor(np.array(labels))
    for _ in range(epochs):
        perm = rows[torch.randperm(len(rows))]
        for s in range(0, len(perm), 512):
            b = perm[s:s + 512]
            e = torch.nn.functional.normalize(E[b[:, 0]] + E[b[:, 0]] @ W, dim=-1)
            logit = scale * (e * T[b[:, 1]]).sum(-1) + bias
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, b[:, 2].float()) + 1e-3 * (W ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return lambda E2: torch.nn.functional.normalize(E2 + E2 @ W.detach(), dim=-1)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--known', nargs='+', required=True)
    ap.add_argument('--heldout', nargs='+', required=True)
    ap.add_argument('--out', default='runs/vlm_colon')
    ap.add_argument('--model', default='Qwen/Qwen2.5-VL-7B-Instruct')
    ap.add_argument('--upscale', type=int, default=448)
    ap.add_argument('--test-frac', type=float, default=0.2, help='known scenes held out for testing')
    ap.add_argument('--n-loc', type=int, default=150, help='localisation test frames per kind')
    ap.add_argument('--n-yn', type=int, default=300, help='yes/no test frames per held-out finding')
    ap.add_argument('--lora-steps', type=int, default=3000)
    ap.add_argument('--detector-steps', type=int, default=6000)
    ap.add_argument('--skip-lora', action='store_true')
    ap.add_argument('--skip-qwen', action='store_true', help='colour filter, detector and CLIP only')
    ap.add_argument('--clip', default='siglip,biomedclip', help='CLIP-type baselines to run ("" for none)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    K, Hd = load(a.known), load(a.heldout)
    assert not np.isin(K['maps'], [value(h) for h in HELD_OUT]).any(), 'held-out finding in the known set'
    scenes = np.unique(K['scene'])
    test_sc = set(rng.choice(scenes, int(a.test_frac * len(scenes)), replace=False).tolist())
    is_test = np.isin(K['scene'], list(test_sc))
    tr = np.flatnonzero(~is_test)
    size = K['images'].shape[1]
    scale = a.upscale / size

    def pick(maps, idx, kind, n, positive=True):
        px = (maps[idx] == value(kind)).sum((1, 2))
        c = idx[px >= MIN_PX] if positive else idx[px == 0]
        return rng.choice(c, size=min(n, len(c)), replace=False) if len(c) else c

    loc_sets = {k: pick(K['maps'], np.flatnonzero(is_test), k, a.n_loc) for k in FINDINGS}
    h_idx = np.arange(len(Hd['images']))
    yn_sets = {}
    for h in HELD_OUT:
        pos = pick(Hd['maps'], h_idx, h, a.n_yn // 2)
        neg_all = h_idx[(Hd['maps'] == value(h)).sum((1, 2)) == 0]
        dec = neg_all[(Hd['maps'][neg_all] == value('decoy')).sum((1, 2)) >= MIN_PX]
        hneg = rng.choice(dec, size=min(a.n_yn // 4, len(dec)), replace=False) if len(dec) else dec
        rest = np.setdiff1d(neg_all, hneg)
        eneg = rng.choice(rest, size=min(a.n_yn // 2 - len(hneg), len(rest)), replace=False)
        yn_sets[h] = (pos, hneg, eneg)
    print(f'known: {len(K["images"])} frames, train {len(tr)}, test scenes {len(test_sc)}; '
          + ', '.join(f'loc {k} {len(v)}' for k, v in loc_sets.items()))
    print('held-out: ' + ', '.join(f'{h} {len(p)} pos / {len(hn)} decoy-only / {len(en)} other'
                                   for h, (p, hn, en) in yn_sets.items()))
    if a.dry_run:
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {'localisation': {}, 'new_findings': {}, 'timing': {}}

    def loc_eval(tag, fn, sets, data):
        for k, idx in sets.items():
            hits, ious, t0 = [], [], time.time()
            for i in idx:
                h, iou = score_box(fn(data['images'][i], k), data['maps'][i] == value(k))
                hits.append(h)
                ious.append(iou)
            r = {'pointing': float(np.mean(hits)), 'iou': float(np.mean(ious)), 'n': len(idx),
                 'sec_per_frame': round((time.time() - t0) / max(1, len(idx)), 4)}
            res['localisation'].setdefault(tag, {})[k] = r
            print(f'  {tag:22s} {k:10s} pointing {r["pointing"]:.2f}  IoU {r["iou"]:.2f}  n={r["n"]}', flush=True)

    def yn_eval(tag, p_fn):
        for h, (pos, hneg, eneg) in yn_sets.items():
            idx = np.concatenate([pos, hneg, eneg])
            y = np.r_[np.ones(len(pos)), np.zeros(len(hneg) + len(eneg))]
            dec = np.r_[np.zeros(len(pos)), np.ones(len(hneg)), np.zeros(len(eneg))].astype(bool)
            for mode in ('name', 'correct', 'both', 'wrong'):
                s = np.array([p_fn(Hd['images'][i], yes_no_question(h, mode)) for i in idx])
                r = {'auroc': auroc(y, s),
                     'auroc_vs_decoys': auroc(np.r_[np.ones(len(pos)), np.zeros(dec.sum())],
                                              np.r_[s[:len(pos)], s[dec]]),
                     'decoy_yes_at_0.5': float((s[dec] >= 0.5).mean()) if dec.any() else None}
                res['new_findings'].setdefault(tag, {}).setdefault(h, {})[mode] = r
                print(f'  {tag:10s} {h:9s} {mode:8s} AUROC {r["auroc"]:.2f}  vs decoys '
                      f'{r["auroc_vs_decoys"]:.2f}', flush=True)

    # colour filter on the held-out findings (red fraction of the image)
    import cv2

    def red_frac(img):
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(int)
        return float(((hsv[..., 1] > 120) & (hsv[..., 2] > 25) & ((hsv[..., 0] <= 8) | (hsv[..., 0] >= 172))).mean())
    for h, (pos, hneg, eneg) in yn_sets.items():
        idx = np.concatenate([pos, hneg, eneg])
        s = np.array([red_frac(Hd['images'][i]) for i in idx])
        y = np.r_[np.ones(len(pos)), np.zeros(len(hneg) + len(eneg))]
        res['new_findings'].setdefault('colour_filter', {})[h] = {
            'auroc': auroc(y, s), 'auroc_vs_decoys': auroc(np.r_[np.ones(len(pos)), np.zeros(len(hneg))],
                                                           np.r_[s[:len(pos)], s[len(pos):len(pos) + len(hneg)]])}
        print(f'  colour filter {h:9s} AUROC {res["new_findings"]["colour_filter"][h]["auroc"]:.2f}  vs decoys '
              f'{res["new_findings"]["colour_filter"][h]["auroc_vs_decoys"]:.2f}')

    # detector baseline (known kinds only; it has no output for a new finding)
    print('detector baseline:')
    t0 = time.time()
    net = train_detector(K['images'][tr], K['maps'][tr], a.detector_steps, a.device)
    res['timing']['detector_train_s'] = round(time.time() - t0, 1)
    loc_eval('detector', lambda img, k: detector_box(net, img, k, a.device), loc_sets, K)

    held_loc = {h: yn_sets[h][0][:a.n_loc] for h in HELD_OUT}

    def run_qwen(q, tag):
        loc_eval(f'{tag}', lambda img, k: parse_box(q.generate(img, locate_question(k)), scale, size), loc_sets, K)
        loc_eval(f'{tag}_new_by_name', lambda img, k: parse_box(q.generate(img, locate_question(k)), scale, size),
                 held_loc, Hd)
        loc_eval(f'{tag}_new_by_desc', lambda img, k: parse_box(q.generate(img, locate_question(k, 'desc')),
                                                                scale, size), held_loc, Hd)
        loc_eval(f'{tag}_new_by_both', lambda img, k: parse_box(q.generate(img, locate_question(k, 'both')),
                                                                scale, size), held_loc, Hd)
        yn_eval(tag, q.p_yes)

    # CLIP-type baselines: as they come, and with an adapter trained on the known kinds
    import torch
    rng_c = np.random.default_rng(a.seed + 7)
    tr_sub = rng_c.choice(tr, size=min(4000, len(tr)), replace=False)
    for cname in [c for c in a.clip.split(',') if c]:
        try:
            clip = Clip(cname, a.device)
        except Exception as e:                                     # missing package or no download
            print(f'{cname}: skipped ({e})')
            continue
        t0 = time.time()
        held_E = {h: clip.images(Hd['images'][np.concatenate(yn_sets[h])]) for h in HELD_OUT}
        n_emb = sum(len(np.concatenate(yn_sets[h])) for h in HELD_OUT)
        per_frame = (time.time() - t0) / max(1, n_emb)
        E_tr = clip.images(K['images'][tr_sub])
        texts = [(k, m) for k in FINDINGS for m in ('name', 'correct', 'both')]
        T_known = clip.texts([clip_text(k, m) for k, m in texts])
        labels = []
        for r, i in enumerate(tr_sub):
            for j, (k, m) in enumerate(texts):
                px = int((K['maps'][i] == value(k)).sum())
                if px >= MIN_PX or px == 0:
                    labels.append((r, j, int(px >= MIN_PX)))
        t1 = time.time()
        adapt = train_clip_adapter(E_tr, labels, T_known, torch)
        res['timing'][f'{cname}_adapter_train_s'] = round(time.time() - t1, 1)
        neg = clip.texts([clip_text('bump', 'neg')])[0]
        for tag, f in ((cname, lambda E: E), (f'{cname}_adapted', adapt)):
            for h in HELD_OUT:
                pos, hneg, eneg = yn_sets[h]
                y = np.r_[np.ones(len(pos)), np.zeros(len(hneg) + len(eneg))]
                E = f(held_E[h])
                for mode in ('name', 'correct', 'both', 'wrong'):
                    tvec = clip.texts([clip_text(h, mode)])[0]
                    s = ((E @ tvec) - (E @ neg)).numpy()
                    r = {'auroc': auroc(y, s),
                         'auroc_vs_decoys': auroc(np.r_[np.ones(len(pos)), np.zeros(len(hneg))],
                                                  np.r_[s[:len(pos)], s[len(pos):len(pos) + len(hneg)]]),
                         'sec_per_frame': round(per_frame, 4)}
                    res['new_findings'].setdefault(tag, {}).setdefault(h, {})[mode] = r
                    print(f'  {tag:18s} {h:9s} {mode:8s} AUROC {r["auroc"]:.2f}  vs decoys '
                          f'{r["auroc_vs_decoys"]:.2f}', flush=True)
        del clip
        torch.cuda.empty_cache()

    if a.skip_qwen:
        (out / 'summary.json').write_text(json.dumps(res, indent=2))
        return
    print('off-the-shelf Qwen:')
    q = QwenColon(a.model, a.upscale)
    run_qwen(q, 'qwen_base')
    del q
    torch.cuda.empty_cache()

    if not a.skip_lora:
        print('Qwen + LoRA on known kinds (yes/no and boxes):')
        q = QwenColon(a.model, a.upscale, lora_rank=16)
        opt = torch.optim.AdamW([p for p in q.model.parameters() if p.requires_grad], lr=1e-4)
        q.model.train()
        t0, losses = time.time(), []
        for step in range(a.lora_steps):
            i = int(rng.choice(tr))
            k = FINDINGS[rng.integers(len(FINDINGS))]
            mask = K['maps'][i] == value(k)
            r = rng.random()
            if r < 0.5:                                     # localisation answer (or "no ...")
                loss = q.lm_loss(K['images'][i], locate_question(k, 'name' if rng.random() < 0.5 else 'desc'),
                                 box_answer(mask, k, scale))
            else:                                           # yes/no, name or description
                mode = 'name' if r < 0.75 else 'correct'
                yes = mask.sum() >= MIN_PX
                if not yes and mask.sum() > 0:
                    continue                                # a sliver: ambiguous
                loss = q.lm_loss(K['images'][i], yes_no_question(k, mode), 'Yes' if yes else 'No')
            (loss / 8).backward()
            losses.append(float(loss.detach()))
            if (step + 1) % 8 == 0:
                torch.nn.utils.clip_grad_norm_([p for p in q.model.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad()
            if (step + 1) % 250 == 0:
                print(f'  step {step + 1}/{a.lora_steps} loss {np.mean(losses[-250:]):.3f} '
                      f'{(time.time() - t0) / 60:.1f} min', flush=True)
        res['timing']['lora_train_s'] = round(time.time() - t0, 1)
        q.model.eval()
        q.model.save_pretrained(out / 'adapter')
        run_qwen(q, 'qwen_lora')

    (out / 'summary.json').write_text(json.dumps(res, indent=2))
    print('wrote', out / 'summary.json')


if __name__ == '__main__':
    main()
