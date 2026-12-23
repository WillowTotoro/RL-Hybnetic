"""LoRA fine-tune of Qwen2.5-VL on sim lesion frames, tested on held-out episodes and domains.

Question per frame (same as vlm_eval's 'generic' prompt): "is there a <bump | rough patch |
narrowing> visible?". The model is trained on the next-token Yes/No logits only (binary
cross-entropy on logit(Yes) - logit(No)), so one forward pass per frame, no generation.

Split (no episode is in two splits):
    test   every frame whose LED colour temperature is in --holdout-kelvin, or whose wall colour
           is in the held-out hue band (--holdout-wall-quantile, by the image's median hue when the
           frames have no wall_r/g/b label), plus --test-frac of the remaining episodes
    val    --val-frac of the remaining episodes: fits the yes/no cutoff for each model
    train  the rest; balanced per batch over positives / hard negatives / easy negatives,
           narrowing frames drawn --narrowing-weight times as often

Reported on the same test frames, with the cutoff fitted on val, 95 % CI by bootstrap over episodes:
    base_generic   the off-the-shelf model, bare question
    base_calib     the off-the-shelf model with 4 labelled train frames (vlm_eval's best condition)
    lora           the fine-tuned model, bare question
also split into held-out-domain and in-domain test frames, and per lesion type.

    pip install peft          # in the vlm env, once
    python -m hybnetic_sim.vlm_lora --frames data/frames_lesion --out runs/vlm_lora

On a 24 GB GPU: bf16 weights + LoRA r=16 on the language model's attention + gradient
checkpointing, batch 1 with gradient accumulation. ``--dry-run`` checks the split and sampling
without loading a model.
"""
from __future__ import annotations

import argparse
import colorsys
import json
import time
from pathlib import Path

import numpy as np

from .vlm_eval import calib_examples, label_frames, load_frames, question
from .vlm_threshold import best_cutoff, with_ci

LORA_TARGETS = r'.*(language_model|model\.layers).*\.(q_proj|k_proj|v_proj|o_proj)$'


# ---------------------------------------------------------------- split

def wall_hue(d):
    if 'wall_r' in d:
        rgb = np.stack([d['wall_r'], d['wall_g'], d['wall_b']], 1).astype(float)
    else:                                       # older frames: median colour of the image's outer ring
        im = d['images'].astype(float) / 255
        n = im.shape[1]
        yy, xx = np.mgrid[:n, :n]
        ring = np.hypot(yy - n / 2, xx - n / 2) > 0.35 * n
        rgb = np.median(im[:, ring], axis=1)
    return np.array([colorsys.rgb_to_hsv(*c)[0] for c in rgb])


def make_split(d, lab, a, rng):
    ep = d['episode']
    k = d['led_kelvin'].astype(float)
    hue = (wall_hue(d) + 0.5) % 1.0             # reds sit near 0/1: unwrap so the band is contiguous
    # One hue per episode (the wall is drawn once per episode; the image estimate varies by frame).
    eps_u, inv = np.unique(ep, return_inverse=True)
    ep_hue = np.array([np.median(hue[inv == j]) for j in range(len(eps_u))])
    hot = set(eps_u[ep_hue >= np.quantile(ep_hue, 1 - a.holdout_wall_quantile)].tolist())
    dom = ((k >= a.holdout_kelvin[0]) & (k <= a.holdout_kelvin[1])) | np.isin(ep, list(hot))
    # Whole episodes: an episode is held-out-domain if any of its frames is (LED and wall are per episode).
    dom_eps = set(np.unique(ep[dom]).tolist())
    rest = np.array(sorted(set(np.unique(ep).tolist()) - dom_eps))
    rng.shuffle(rest)
    n_test, n_val = int(a.test_frac * len(rest)), int(a.val_frac * len(rest))
    test_eps = dom_eps | set(rest[:n_test].tolist())
    val_eps = set(rest[n_test:n_test + n_val].tolist())
    split = np.full(len(ep), 'train', dtype='U5')
    split[np.isin(ep, list(test_eps))] = 'test'
    split[np.isin(ep, list(val_eps))] = 'val'
    split[lab < 0] = 'skip'
    in_dom = np.isin(ep, list(dom_eps))
    return split, in_dom


def train_sampler(d, lab, hard, split, a, rng):
    idx = np.flatnonzero(split == 'train')
    groups = [idx[lab[idx] == 1], idx[hard[idx]], idx[(lab[idx] == 0) & ~hard[idx]]]
    w_nar = np.where(d['target'].astype(str) == 'narrowing', a.narrowing_weight, 1.0)

    def draw():
        g = groups[rng.integers(3)]
        if len(g) == 0:
            g = idx
        p = w_nar[g] / w_nar[g].sum()
        return int(rng.choice(g, p=p))
    return draw


def pick_eval(split, lab, hard, which, n, rng):
    """Up to n frames of a split, half positive, negatives half hard."""
    idx = np.flatnonzero(split == which)
    pos, hn, en = idx[lab[idx] == 1], idx[hard[idx]], idx[(lab[idx] == 0) & ~hard[idx]]
    take = lambda a_, m: rng.choice(a_, size=min(m, len(a_)), replace=False) if len(a_) else a_
    k = n // 2
    out = np.concatenate([take(pos, k), take(hn, k // 2), take(en, k - min(k // 2, len(hn)))]).astype(int)
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------- model

class Qwen:
    def __init__(self, model_id, upscale, lora=None):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map='cuda')
        self.proc = AutoProcessor.from_pretrained(model_id)
        tok = self.proc.tokenizer
        self.yes = [tok.encode(w, add_special_tokens=False)[0] for w in ('Yes', ' Yes', 'yes')]
        self.no = [tok.encode(w, add_special_tokens=False)[0] for w in ('No', ' No', 'no')]
        self.upscale = upscale
        if lora:
            from peft import LoraConfig, get_peft_model
            self.model.gradient_checkpointing_enable()
            self.model.enable_input_require_grads()
            cfg = LoraConfig(r=lora['r'], lora_alpha=2 * lora['r'], lora_dropout=0.05,
                             target_modules=LORA_TARGETS, task_type='CAUSAL_LM')
            self.model = get_peft_model(self.model, cfg)
            self.model.print_trainable_parameters()

    def _img(self, arr):
        from PIL import Image
        return Image.fromarray(arr).resize((self.upscale, self.upscale), Image.BICUBIC)

    def margin(self, turns):
        """logit(Yes) - logit(No) for the last turn; turns = [(image, text, answer or None)]."""
        msgs, images = [], []
        for img, text, ans in turns:
            images.append(self._img(img))
            msgs.append({'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]})
            if ans is not None:
                msgs.append({'role': 'assistant', 'content': [{'type': 'text', 'text': ans}]})
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.proc(text=[text], images=images, return_tensors='pt').to(self.model.device)
        logits = self.model(**inputs).logits[0, -1].float()
        return logits[self.yes].logsumexp(0) - logits[self.no].logsumexp(0)

    def score(self, turns):
        with self.torch.no_grad():
            return float(self.torch.sigmoid(self.margin(turns)))


def score_set(vlm, d, idx, cond, lab, train_pool, rng):
    out = []
    for n, i in enumerate(idx):
        turns = []
        if cond == 'calib':
            for j, y in calib_examples(d, lab, train_pool, str(d['target'][i]), rng):
                turns.append((d['images'][j], question(d, j, 'generic'), 'Yes' if y else 'No'))
        turns.append((d['images'][i], question(d, i, 'generic'), None))
        out.append(vlm.score(turns))
        if (n + 1) % 100 == 0:
            print(f'    {cond}: {n + 1}/{len(idx)}', flush=True)
    return np.array(out)


def report(name, s_val, y_val, s_test, d, lab, hard, test_idx, in_dom, rng, boot, cut=None):
    if cut is None:
        cut = best_cutoff(y_val, s_val)
    y, s = lab[test_idx], s_test
    pred = s > cut
    ep, h, t = d['episode'][test_idx], hard[test_idx], d['target'][test_idx].astype(str)
    res = {'cutoff': cut, 'all': with_ci(y, pred, s, h, ep, boot, rng)}
    dom = in_dom[test_idx]
    for key, m in (('held_out_domain', dom), ('in_domain', ~dom)):
        if m.any():
            res[key] = with_ci(y[m], pred[m], s[m], h[m], ep[m], boot, rng)
    for tt in np.unique(t):
        m = t == tt
        res[tt] = with_ci(y[m], pred[m], s[m], h[m], ep[m], boot, rng)
    b = res['all']['balanced_accuracy']
    print(f'{name:13s} bal_acc {b[0]:.2f} [{b[1]:.2f}, {b[2]:.2f}]  recall {res["all"]["recall"][0]:.2f}  '
          f'hardFP {res["all"]["hard_negative_fpr"][0]:.2f}  auroc {res["all"]["auroc"][0]:.2f}  | '
          + '  '.join(f'{tt} {res[tt]["balanced_accuracy"][0]:.2f}' for tt in np.unique(t)), flush=True)
    return res


# ---------------------------------------------------------------- main

def add_data_args(ap, out_default):
    ap.add_argument('--frames', nargs='+', default=['data/frames_lesion'], help='one or more frame folders')
    ap.add_argument('--out', default=out_default)
    ap.add_argument('--model', default='Qwen/Qwen2.5-VL-7B-Instruct')
    ap.add_argument('--upscale', type=int, default=224)
    ap.add_argument('--min-px', type=int, default=30)
    ap.add_argument('--holdout-kelvin', type=float, nargs=2, default=(4500.0, 5000.0))
    ap.add_argument('--holdout-wall-quantile', type=float, default=0.10,
                    help='hold out this top fraction of wall hues')
    ap.add_argument('--test-frac', type=float, default=0.15)
    ap.add_argument('--val-frac', type=float, default=0.10)
    ap.add_argument('--narrowing-weight', type=float, default=1.0,
                    help='draw narrowing frames this many times as often (frames_narrowing already adds plenty)')
    ap.add_argument('--n-val', type=int, default=300)
    ap.add_argument('--n-test', type=int, default=600)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)


def setup(a, verbose=True):
    """Frames, labels, split and the val/test frame picks. Same arguments and seed -> same frames,
    so vlm_lora, cnn_baseline and vlm_holdout are scored on identical test sets."""
    rng = np.random.default_rng(a.seed)
    parts = [load_frames(f) for f in a.frames]
    keys = set.intersection(*[set(p) for p in parts])
    d = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    lab, hard = label_frames(d, a.min_px)
    split, in_dom = make_split(d, lab, a, rng)
    t = d['target'].astype(str)
    for sp in ('train', 'val', 'test'):
        m = split == sp
        verbose and print(f'{sp:5s}: {m.sum():5d} frames, {len(np.unique(d["episode"][m])):4d} episodes, '
              f'{(m & (lab == 1)).sum():4d} positive ({(m & (lab == 1) & (t == "narrowing")).sum()} narrowing), '
              f'{(m & hard).sum():4d} hard negatives')
    verbose and print(f'test frames from held-out LED / wall colour: {(in_dom & (split == "test")).sum()}')
    val_idx = pick_eval(split, lab, hard, 'val', a.n_val, rng)
    test_idx = pick_eval(split, lab, hard, 'test', a.n_test, rng)
    return d, lab, hard, split, in_dom, val_idx, test_idx, rng


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(ap, 'runs/vlm_lora')
    ap.add_argument('--steps', type=int, default=3000, help='training frames seen')
    ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--skip-base', action='store_true', help='only train and test the LoRA model')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    d, lab, hard, split, in_dom, val_idx, test_idx, rng = setup(a)
    t = d['target'].astype(str)
    train_pool = np.flatnonzero(split == 'train')
    draw = train_sampler(d, lab, hard, split, a, rng)
    if a.dry_run:
        s = [draw() for _ in range(2000)]
        print('train draw: positive %.2f, hard negative %.2f, narrowing %.2f' % (
            (lab[s] == 1).mean(), hard[s].mean(), (t[s] == 'narrowing').mean()))
        print(f'val {len(val_idx)}, test {len(test_idx)} frames')
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    if not a.skip_base:
        base = Qwen(a.model, a.upscale)
        for cond in ('generic', 'calib'):
            print(f'base model, {cond}:')
            sv = score_set(base, d, val_idx, cond, lab, train_pool, rng)
            st = score_set(base, d, test_idx, cond, lab, train_pool, rng)
            results[f'base_{cond}'] = report(f'base_{cond}', sv, lab[val_idx], st, d, lab, hard,
                                             test_idx, in_dom, rng, a.boot)
        del base
        import torch
        torch.cuda.empty_cache()

    vlm = Qwen(a.model, a.upscale, lora={'r': a.rank})
    torch = vlm.torch
    opt = torch.optim.AdamW([p for p in vlm.model.parameters() if p.requires_grad], lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / 20) * max(0.05, 1 - k / max(1, a.steps // a.accum)))
    vlm.model.train()
    t0, run_loss = time.time(), []
    for step in range(a.steps):
        i = draw()
        y = torch.tensor(float(lab[i]), device=vlm.model.device)
        m = vlm.margin([(d['images'][i], question(d, i, 'generic'), None)])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m, y) / a.accum
        loss.backward()
        run_loss.append(float(loss) * a.accum)
        if (step + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_([p for p in vlm.model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        if (step + 1) % 200 == 0:
            print(f'  step {step + 1}/{a.steps}  loss {np.mean(run_loss[-200:]):.3f}  '
                  f'{(time.time() - t0) / 60:.1f} min', flush=True)
    vlm.model.eval()
    vlm.model.save_pretrained(out / 'adapter')
    print('LoRA model:')
    sv = score_set(vlm, d, val_idx, 'generic', lab, train_pool, rng)
    st = score_set(vlm, d, test_idx, 'generic', lab, train_pool, rng)
    results['lora'] = report('lora', sv, lab[val_idx], st, d, lab, hard, test_idx, in_dom, rng, a.boot)
    results['config'] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(a).items()}
    (out / 'summary.json').write_text(json.dumps(results, indent=2))
    print('wrote', out / 'summary.json', 'and', out / 'adapter')


if __name__ == '__main__':
    main()
