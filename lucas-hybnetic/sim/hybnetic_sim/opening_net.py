"""A small network that points at the way ahead, in any fluid. Same `find(image)` as opening.OpeningFinder.

The hand-written cues of opening.py fail when the fluid has nearly the colour of the wall. This one
learns from pictures of random colons (spotter.collect_shapes) where the simulator knows which part
is furthest away. It never learns a colon's shape, only what "further on" looks like.

    for w in 0 1 2 3; do python -m hybnetic_sim.spotter collect --shapes --frames 4500 --worker $w --out data/shape_frames & done; wait
    python -m hybnetic_sim.opening_net --frames data/shape_frames --out models/opening_net

The last file is only tested on.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from .opening import Opening, OpeningFinder
from .spotter import GRID, _prep, build

OPEN = 0.022                      # m, less far than this is a wall in front of the lens, not a way
CENTRE = (np.arange(GRID) + 0.5) / GRID


class LearnedFinder(OpeningFinder):
    def __init__(self, path=None, **kw):
        import torch
        super().__init__(**kw)
        path = Path(path or Path(__file__).resolve().parents[1] / 'models' / 'opening_net')
        torch.set_num_threads(1)
        self.torch, self.net = torch, build(torch, 1)
        self.net.load_state_dict(torch.load(path / 'model.pt', map_location='cpu', weights_only=True))
        self.net.eval()

    def find(self, image):
        with self.torch.no_grad():
            p = _odds(self.torch, self.net(_prep(self.torch, image[None]))).softmax(1)[0].numpy()
        o = decode(p[1:].reshape(GRID, GRID))
        o.exit = float(self._daylight(image).mean())
        return o


def _odds(torch, y):
    """Logits: no way in view, then one per cell."""
    return torch.cat([torch.zeros(len(y), 1), y.flatten(1)], 1)


def decode(p):
    """p: chance per cell that the way ahead is there. Confidence: what the best cell and its neighbours hold."""
    i, j = np.unravel_index(p.argmax(), p.shape)
    ii, jj = np.mgrid[max(i - 1, 0):min(i + 2, GRID), max(j - 1, 0):min(j + 2, GRID)]
    w = p[ii, jj]
    c = float(w.sum())
    return Opening(float((CENTRE[jj] * w).sum() / c), float((CENTRE[ii] * w).sum() / c), min(c, 1.0),
                   float((p > 0.1 * p.max()).mean()), cue='net')


def targets(way):
    """Chance per cell: a small spot round the furthest part, or 'none'."""
    out = np.zeros((len(way), 1 + GRID * GRID), np.float32)
    seen = way[:, 2] > OPEN
    out[~seen, 0] = 1.0
    x, y = (np.exp(-0.5 * ((CENTRE[None] - way[:, k:k + 1]) / 0.05) ** 2) for k in (0, 1))
    spot = (y[:, :, None] * x[:, None, :]).reshape(len(way), -1)
    out[seen, 1:] = (spot / spot.sum(1, keepdims=True))[seen]
    return out


def evaluate(probs, way, tan):
    """Against the furthest visible part: share seen, median error (deg), wrong by over 30 deg, false 'seen'."""
    ray = lambda u, v: np.array([(2 * u - 1) * tan, (1 - 2 * v) * tan, 1.0])                  # noqa: E731
    err, conf = [], []
    for p, (u, v, _) in zip(probs, way):
        o = decode(p[1:].reshape(GRID, GRID))
        a, b = ray(o.u, o.v), ray(u, v)
        err.append(math.degrees(math.acos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
        conf.append(o.confidence)
    err, seen, there = np.array(err), np.array(conf) >= 0.35, way[:, 2] > OPEN
    q = seen & there
    return dict(frames=len(way), way_in_view=round(float(there.mean()), 3), seen=round(float(seen[there].mean()), 3),
                error_deg_median=round(float(np.median(err[q])), 1), error_deg_p90=round(float(np.percentile(err[q], 90)), 1),
                wrong_by_30_deg=round(float((err[q] > 30).mean()), 4), false_seen=round(float(seen[~there].mean()), 3))


def train(files, out, epochs=10, batch=64, lr=2e-3, seed=0):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    files = sorted(files)
    data = [np.load(f) for f in files[:-1]]
    x, y = np.concatenate([d['images'] for d in data]), targets(np.concatenate([d['way'] for d in data]))
    net = build(torch, 1)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * (len(x) // batch))
    t0 = time.time()
    for ep in range(epochs):
        order, losses = rng.permutation(len(x)), []
        for k in range(len(x) // batch):
            i = np.sort(order[k * batch:(k + 1) * batch])
            xb, yb = _prep(torch, x[i]), torch.as_tensor(y[i])
            none, spot = yb[:, :1], yb[:, 1:].reshape(-1, GRID, GRID)
            r, f = int(rng.integers(4)), bool(rng.integers(2))      # the camera rolls freely
            xb, spot = (torch.rot90(q, r, (-2, -1)) for q in (xb, spot))
            if f:
                xb, spot = xb.flip(-1), spot.flip(-1)
            xb = xb * torch.empty(len(i), 1, 1, 1).uniform_(0.8, 1.2) + 0.05 * torch.randn_like(xb)
            loss = torch.nn.functional.cross_entropy(_odds(torch, net(xb)), torch.cat([none, spot.flatten(1)], 1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        print(f'epoch {ep + 1}/{epochs}  loss {np.mean(losses):.4f}  {time.time() - t0:.0f} s', flush=True)
    net.eval()
    t = np.load(files[-1])
    with torch.no_grad():
        probs = np.concatenate([_odds(torch, net(_prep(torch, t['images'][i:i + 256]))).softmax(1).numpy()
                                for i in range(0, len(t['images']), 256)])
    res = dict(test=evaluate(probs, t['way'], OpeningFinder().tan), train_frames=len(x), epochs=epochs)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out / 'model.pt')
    (out / 'summary.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', default='data/shape_frames')
    ap.add_argument('--out', default='models/opening_net')
    ap.add_argument('--epochs', type=int, default=10)
    a = ap.parse_args()
    train([str(p) for p in Path(a.frames).glob('*_w*.npz')], a.out, a.epochs)


if __name__ == '__main__':
    main()
