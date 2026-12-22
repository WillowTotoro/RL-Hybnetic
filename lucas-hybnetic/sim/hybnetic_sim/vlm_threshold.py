"""Re-score a finished vlm_eval run with a fitted yes/no cutoff instead of the fixed P(Yes) = 0.5.

With longer prompts Qwen's P(Yes) shifts down: it ranks frames well (high AUROC) but almost never
passes 0.5. This fits the cutoff per condition from the saved per-frame scores (answers.csv), with
no GPU and no new model calls.

No frame is scored with a cutoff fitted on its own episode: episodes are split into K folds, the
cutoff that maximises balanced accuracy is fitted on K-1 folds and applied to the held-out fold.
Confidence intervals (95 %) come from a bootstrap over episodes, since frames from one episode are
correlated.

    python -m hybnetic_sim.vlm_threshold --run runs/vlm_zero_shot

Writes <run>/summary_fitted.json and prints a table.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .vlm_eval import auroc


def best_cutoff(y, s):
    """Cutoff maximising balanced accuracy (ties -> middle of the best range)."""
    cands = np.unique(np.concatenate([s, [s.min() - 1e-9]]))
    best, arg = -1, []
    for c in cands:
        p = s > c
        tpr = p[y == 1].mean() if (y == 1).any() else 0.0
        tnr = (~p[y == 0]).mean() if (y == 0).any() else 0.0
        b = (tpr + tnr) / 2
        if b > best + 1e-12:
            best, arg = b, [c]
        elif abs(b - best) <= 1e-12:
            arg.append(c)
    return float(np.median(arg))


def cross_fit(y, s, ep, k, rng):
    """Out-of-fold predictions: each episode's frames use a cutoff fitted without that episode."""
    eps = np.unique(ep)
    rng.shuffle(eps)
    folds = np.array_split(eps, k)
    pred = np.zeros(len(y), bool)
    cuts = []
    for f in folds:
        test = np.isin(ep, f)
        c = best_cutoff(y[~test], s[~test])
        pred[test] = s[test] > c
        cuts.append(c)
    return pred, float(np.median(cuts))


def stats(y, pred, s, hard):
    tpr = pred[y == 1].mean() if (y == 1).any() else np.nan
    tnr = (~pred[y == 0]).mean() if (y == 0).any() else np.nan
    return {'balanced_accuracy': (tpr + tnr) / 2, 'recall': tpr, 'false_positive_rate': 1 - tnr,
            'hard_negative_fpr': pred[hard].mean() if hard.any() else np.nan, 'auroc': auroc(y, s)}


def with_ci(y, pred, s, hard, ep, n_boot, rng):
    point = stats(y, pred, s, hard)
    eps = np.unique(ep)
    idx_of = {e: np.flatnonzero(ep == e) for e in eps}
    boots = []
    for _ in range(n_boot):
        pick = np.concatenate([idx_of[e] for e in rng.choice(eps, len(eps))])
        boots.append(stats(y[pick], pred[pick], s[pick], hard[pick]))
    out = {}
    for key, v in point.items():
        b = np.array([x[key] for x in boots], float)
        b = b[~np.isnan(b)]
        lo, hi = (np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan))
        out[key] = [round(float(v), 3), round(float(lo), 3), round(float(hi), 3)]
    out['n'] = int(len(y))
    out['episodes'] = int(len(eps))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='runs/vlm_zero_shot')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(Path(a.run) / 'answers.csv')))
    summary = {}
    print(f'{"condition":14s} {"cutoff":>7s}  {"bal_acc [95% CI]":>20s} {"recall":>6s} {"hardFP":>6s} {"auroc":>6s}')
    for cond in dict.fromkeys(r['condition'] for r in rows):
        rc = [r for r in rows if r['condition'] == cond]
        y = np.array([int(r['label']) for r in rc])
        s = np.array([float(r['p_yes']) for r in rc])
        hard = np.array([int(r['hard_negative']) for r in rc], bool)
        ep = np.array([int(r['episode']) for r in rc])
        tgt = np.array([r['target'] for r in rc])
        rng = np.random.default_rng(a.seed)
        if cond == 'colour_filter':                     # already a yes/no rule; nothing to fit
            pred, cut = s >= 0.5, 0.5
        else:
            pred, cut = cross_fit(y, s, ep, a.folds, rng)
        summary[cond] = {'cutoff_median': cut, 'all': with_ci(y, pred, s, hard, ep, a.boot, rng)}
        for t in np.unique(tgt):
            m = tgt == t
            summary[cond][t] = with_ci(y[m], pred[m], s[m], hard[m], ep[m], a.boot, rng)
        m = summary[cond]['all']
        b = m['balanced_accuracy']
        print(f'{cond:14s} {cut:7.3f}  {b[0]:.2f} [{b[1]:.2f}, {b[2]:.2f}]   {m["recall"][0]:6.2f} '
              f'{m["hard_negative_fpr"][0]:6.2f} {m["auroc"][0]:6.2f}')
    print('\nper target, balanced accuracy:')
    for cond, d in summary.items():
        print(f'  {cond:14s} ' + '  '.join(f'{t}: {v["balanced_accuracy"][0]:.2f}'
                                          for t, v in d.items() if t not in ('all', 'cutoff_median')))
    (Path(a.run) / 'summary_fitted.json').write_text(json.dumps(summary, indent=2))
    print('wrote', Path(a.run) / 'summary_fitted.json')


if __name__ == '__main__':
    main()
