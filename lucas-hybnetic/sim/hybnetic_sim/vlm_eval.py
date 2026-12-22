"""Zero-shot VLM test on tip-camera frames: can an off-the-shelf VLM spot a wall-coloured lesion?

Reads frames from collect_frames (``--task lesion``) and asks the VLM one yes/no question per frame,
"is there a <bump | rough patch | narrowing> in view?", under five context conditions:

    none     the bare question
    generic  plus "this is a catheter tip camera inside a tube phantom"
    correct  plus a domain card: what the target looks like, that red paint marks are decoys, and the
             episode's real LED colour temperature, visibility and medium
    wrong    as 'correct' but the domain card describes the wrong lighting and medium (control: does
             the model use the card, or ignore it?)
    calib    'correct' plus 4 labelled example frames (2 yes, 2 no) from other episodes

and compares it with the colour filter the camera-only search uses (red pixels in view => yes).

Labels come from segmentation, not the image: a frame is positive when the target lesion covers at
least --min-px pixels, negative when it covers none, and frames in between are left out. Hard negatives
are negatives with a decoy or another lesion in view.

The score is P(Yes) from the next-token logits, so we get AUROC as well as accuracy at 0.5.

    pip install transformers accelerate pillow opencv-python-headless torchvision   # torch+torchvision for your CUDA
    python -m hybnetic_sim.vlm_eval --frames data/frames_lesion --n 400 --out runs/vlm_zero_shot

Use ``--backend dummy`` to check the pipeline without a model. Writes per-frame ``answers.csv`` and
``summary.json`` (accuracy, balanced accuracy, AUROC, hard-negative false-positive rate; per condition
and per target kind).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np


def colour_blobs(img_rgb):
    """Same red filter as search_demo.colour_blobs; copied so this script needs no MuJoCo."""
    import cv2
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    red = (s > 170) & (v > 70) & ((h <= 6) | (h >= 173))
    return red.mean(), None

TARGET_TEXT = {
    'bump': 'a bump',
    'rough': 'a rough patch',
    'narrowing': 'a narrowing',
}
TARGET_DEF = {
    'bump': 'a smooth raised dome sticking out of the tube wall, the same colour as the wall',
    'rough': 'a small patch of many tiny nodules on the tube wall, the same colour as the wall',
    'narrowing': 'a ring where the tube suddenly becomes narrower, the same colour as the wall',
}
CONDITIONS = ('none', 'generic', 'correct', 'wrong', 'calib')


# ---------------------------------------------------------------- data

def load_frames(folder):
    files = sorted(glob.glob(str(Path(folder) / 'frames_w*.npz')))
    if not files:
        raise SystemExit(f'no frames_w*.npz in {folder}')
    parts = [dict(np.load(f, allow_pickle=True)) for f in files]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def label_frames(d, min_px):
    """1 = target in view, 0 = not, -1 = ambiguous (a sliver of the target) or not a lesion frame."""
    px = d['px_target'].astype(int)
    lab = np.where(px >= min_px, 1, np.where(px == 0, 0, -1))
    lab[~np.isin(d['target'].astype(str), list(TARGET_TEXT))] = -1
    # A narrowing seen from inside or right at the band fills the view with flat wall and no ring
    # shape: the segmentation calls it positive but nothing in the image says "narrowing".
    t, ahead = d['target'].astype(str), d['bead_ahead_mm'].astype(float)
    close = (t == 'narrowing') & (lab == 1) & ((px > 1500) | (ahead < 4.0))
    lab[close] = -1
    hard = (lab == 0) & ((d['px_decoy'] > 0) | (d['px_other'] > 0))
    return lab, hard


def split(d, lab, hard, n, n_calib_eps, rng):
    """Eval set balanced over positives / hard negatives / easy negatives; calibration pool from
    held-out episodes."""
    eps = np.unique(d['episode'])
    calib_eps = set(rng.choice(eps, size=min(n_calib_eps, len(eps) // 4), replace=False).tolist())
    in_calib = np.isin(d['episode'], list(calib_eps))
    pos = np.flatnonzero((lab == 1) & ~in_calib)
    hneg = np.flatnonzero(hard & ~in_calib)
    eneg = np.flatnonzero((lab == 0) & ~hard & ~in_calib)
    k = n // 2
    pick = lambda a, m: rng.choice(a, size=min(m, len(a)), replace=False) if len(a) else a
    neg = np.concatenate([pick(hneg, k // 2), pick(eneg, k - min(k // 2, len(hneg)))])
    idx = np.concatenate([pick(pos, k), neg]).astype(int)
    rng.shuffle(idx)
    return idx, np.flatnonzero(in_calib & (lab >= 0))


# ---------------------------------------------------------------- prompts

def kelvin_words(k):
    return 'warm yellowish' if k < 3500 else ('neutral white' if k < 5000 else 'cool bluish-white')


def domain_card(d, i, wrong=False):
    k, fog, murky = float(d['led_kelvin'][i]), float(d['fog_end_mm'][i]), bool(d['murky'][i])
    if wrong:                                                   # deliberately mismatched description
        k = 6000.0 if k < 4500 else 3000.0
        murky, fog = (not murky), (25.0 if fog > 60 else 150.0)
    medium = 'murky, light falls off within a few centimetres' if murky else 'clear liquid'
    return (f'Lighting: {kelvin_words(k)} LED on the camera (about {k:.0f} K). '
            f'Medium: {medium}; you can see about {fog:.0f} mm ahead.')


def question(d, i, cond):
    t = str(d['target'][i])
    q = f'Is there {TARGET_TEXT[t]} visible in this image? Answer Yes or No.'
    if cond == 'none':
        return q
    ctx = ('This image is from a small camera at the tip of a catheter moving inside a tube phantom '
           'that mimics a blood vessel. ')
    if cond == 'generic':
        return ctx + q
    card = domain_card(d, i, wrong=(cond == 'wrong'))
    return (ctx + card + f' We are looking for {TARGET_TEXT[t]}: {TARGET_DEF[t]}. '
            'Flat red paint marks on the wall are decoys and do not count. ' + q)


def calib_examples(d, lab, pool, target, rng, n_each=2):
    same = pool[d['target'][pool].astype(str) == target]
    ex = []
    for y in (1, 0):
        c = same[lab[same] == y]
        ex += [(int(j), y) for j in rng.choice(c, size=min(n_each, len(c)), replace=False)]
    rng.shuffle(ex)
    return ex


# ---------------------------------------------------------------- models

class DummyVLM:
    """Random scores; checks the pipeline end to end without downloading a model."""
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def p_yes(self, turns):
        return float(self.rng.random())


class QwenVLM:
    """Qwen2.5-VL via transformers. P(Yes) = softmax over the 'Yes'/'No' next-token logits."""
    def __init__(self, model_id, upscale=224):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, dtype='auto', device_map='auto').eval()
        self.proc = AutoProcessor.from_pretrained(model_id)
        tok = self.proc.tokenizer
        self.yes = [tok.encode(w, add_special_tokens=False)[0] for w in ('Yes', ' Yes', 'yes')]
        self.no = [tok.encode(w, add_special_tokens=False)[0] for w in ('No', ' No', 'no')]
        self.upscale = upscale

    def _img(self, arr):
        from PIL import Image
        return Image.fromarray(arr).resize((self.upscale, self.upscale), Image.BICUBIC)

    def p_yes(self, turns):
        """turns: list of (image_array, text, answer_or_None); the last has answer None."""
        msgs, images = [], []
        for img, text, ans in turns:
            images.append(self._img(img))
            msgs.append({'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]})
            if ans is not None:
                msgs.append({'role': 'assistant', 'content': [{'type': 'text', 'text': ans}]})
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.proc(text=[text], images=images, return_tensors='pt').to(self.model.device)
        with self.torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float()
        y, n = logits[self.yes].logsumexp(0), logits[self.no].logsumexp(0)
        return float(self.torch.sigmoid(y - n))


# ---------------------------------------------------------------- metrics

def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    if y.min() == y.max():
        return float('nan')
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                                   # average ties
        m = s == v
        ranks[m] = ranks[m].mean()
    npos = y.sum()
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos)))


def metrics(rows):
    y = np.array([r['label'] for r in rows])
    s = np.array([r['p_yes'] for r in rows])
    hard = np.array([r['hard_negative'] for r in rows], bool)
    pred = s >= 0.5
    tpr = pred[y == 1].mean() if (y == 1).any() else float('nan')
    tnr = (~pred[y == 0]).mean() if (y == 0).any() else float('nan')
    return {'n': int(len(y)), 'accuracy': float((pred == y).mean()),
            'balanced_accuracy': float((tpr + tnr) / 2), 'recall': float(tpr),
            'false_positive_rate': float(1 - tnr),
            'hard_negative_fpr': float(pred[hard].mean()) if hard.any() else float('nan'),
            'auroc': auroc(y, s)}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', default='data/frames_lesion')
    ap.add_argument('--out', default='runs/vlm_zero_shot')
    ap.add_argument('--backend', choices=('qwen', 'dummy'), default='qwen')
    ap.add_argument('--model', default='Qwen/Qwen2.5-VL-7B-Instruct')
    ap.add_argument('--n', type=int, default=400, help='eval frames (half positive)')
    ap.add_argument('--min-px', type=int, default=30, help='target pixels (of 64x64) for a positive')
    ap.add_argument('--conditions', default=','.join(CONDITIONS))
    ap.add_argument('--calib-episodes', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    d = load_frames(a.frames)
    lab, hard = label_frames(d, a.min_px)
    idx, pool = split(d, lab, hard, a.n, a.calib_episodes, rng)
    print(f'{len(d["images"])} frames; eval {len(idx)} ({int((lab[idx] == 1).sum())} positive, '
          f'{int(hard[idx].sum())} hard negatives); calibration pool {len(pool)}')
    vlm = DummyVLM(a.seed) if a.backend == 'dummy' else QwenVLM(a.model)
    conds = [c for c in a.conditions.split(',') if c]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, i in enumerate(idx):
        base = {'frame': int(i), 'episode': int(d['episode'][i]), 'target': str(d['target'][i]),
                'label': int(lab[i]), 'hard_negative': int(hard[i]), 'px_target': int(d['px_target'][i]),
                'px_decoy': int(d['px_decoy'][i]), 'led_kelvin': int(d['led_kelvin'][i]),
                'fog_end_mm': float(d['fog_end_mm'][i]), 'murky': int(d['murky'][i])}
        red, _ = colour_blobs(d['images'][i])
        rows.append(dict(base, condition='colour_filter', p_yes=float(red >= 0.0025)))
        for c in conds:
            turns = []
            if c == 'calib':
                for j, y in calib_examples(d, lab, pool, base['target'], rng):
                    turns.append((d['images'][j], question(d, j, 'correct'), 'Yes' if y else 'No'))
            turns.append((d['images'][i], question(d, i, 'calib' if c == 'calib' else c), None))
            rows.append(dict(base, condition=c, p_yes=vlm.p_yes(turns)))
        if (n + 1) % 25 == 0:
            print(f'  {n + 1}/{len(idx)}')

    with open(out / 'answers.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for c in ['colour_filter'] + conds:
        rc = [r for r in rows if r['condition'] == c]
        summary[c] = {'all': metrics(rc)}
        for t in TARGET_TEXT:
            rt = [r for r in rc if r['target'] == t]
            if rt:
                summary[c][t] = metrics(rt)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'{"condition":14s} {"bal_acc":>8s} {"auroc":>6s} {"recall":>6s} {"hardFP":>6s}')
    for c, m in summary.items():
        m = m['all']
        print(f'{c:14s} {m["balanced_accuracy"]:8.2f} {m["auroc"]:6.2f} {m["recall"]:6.2f} '
              f'{m["hard_negative_fpr"]:6.2f}')
    print('wrote', out / 'summary.json')


if __name__ == '__main__':
    main()
