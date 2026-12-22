"""Ordinary image classifier on the same lesion frames, split and test set as vlm_lora.

A small CNN (or an ImageNet ResNet-18 with ``--arch resnet18``) sees the 64x64 frame plus a one-hot
of the lesion asked for, and outputs P(that lesion is in view). Trained with the same balanced
sampler (positives / hard negatives / easy negatives), the cutoff fitted on the same val frames, and
scored on the same 600 test frames with the same episode-bootstrap CIs, so its row lines up with
base_generic / base_calib / lora in runs/vlm_lora/summary.json.

If this also reaches ~0.97, accuracy alone does not justify a VLM: its case has to rest on what an
ordinary classifier cannot do (a new lesion from words and a few examples: see vlm_holdout).

    python -m hybnetic_sim.cnn_baseline --frames data/frames_lesion data/frames_narrowing --out runs/cnn_baseline
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .vlm_eval import TARGET_TEXT
from .vlm_lora import add_data_args, report, setup, train_sampler

KINDS = tuple(TARGET_TEXT)


def build(arch, n_kinds, torch):
    nn = torch.nn
    if arch == 'resnet18':
        import torchvision
        try:
            net = torchvision.models.resnet18(weights='IMAGENET1K_V1')
        except Exception as e:                        # no internet for the weights: train from scratch
            print('ImageNet weights unavailable, training resnet18 from scratch:', e)
            net = torchvision.models.resnet18(weights=None)
        net.fc = nn.Identity()
        feat = 512
    else:
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        net = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256),
                            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        feat = 256

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = net
            self.head = nn.Sequential(nn.Linear(feat + n_kinds, 128), nn.ReLU(), nn.Linear(128, 1))

        def features(self, x):
            return self.backbone(x)

        def forward(self, x, kind):
            return self.head(torch.cat([self.features(x), kind], 1)).squeeze(1)
    return Model()


class Trainer:
    """Wraps model, preprocessing and augmentation; shared with vlm_holdout."""

    def __init__(self, arch, device, kinds=KINDS):
        import torch
        self.torch, self.device, self.kinds = torch, device, kinds
        self.model = build(arch, len(kinds), torch).to(device)
        self.size = 128 if arch == 'resnet18' else 64
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def prep(self, imgs, augment=False):
        torch = self.torch
        x = torch.as_tensor(np.ascontiguousarray(imgs), device=self.device).permute(0, 3, 1, 2).float() / 255
        if augment:
            if np.random.rand() < 0.5:
                x = x.flip(3)
            x = x * (0.8 + 0.4 * torch.rand(len(x), 1, 1, 1, device=self.device))
            x = x + 0.03 * torch.randn_like(x)
        if self.size != x.shape[-1]:
            x = torch.nn.functional.interpolate(x, size=self.size, mode='bilinear', align_corners=False)
        return (x.clamp(0, 1) - self.mean) / self.std

    def onehot(self, targets):
        k = np.zeros((len(targets), len(self.kinds)), np.float32)
        for j, t in enumerate(targets):
            if t in self.kinds:
                k[j, self.kinds.index(t)] = 1
        return self.torch.as_tensor(k, device=self.device)

    def fit(self, d, lab, draw, steps, batch, lr, log_every=500):
        torch = self.torch
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
        self.model.train()
        t0, losses = time.time(), []
        for k in range(steps):
            idx = np.array([draw() for _ in range(batch)])
            x = self.prep(d['images'][idx], augment=True)
            y = torch.as_tensor(lab[idx].astype(np.float32), device=self.device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                self.model(x, self.onehot(d['target'][idx].astype(str))), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
            if (k + 1) % log_every == 0:
                print(f'  step {k + 1}/{steps}  loss {np.mean(losses[-log_every:]):.3f}  '
                      f'{(time.time() - t0) / 60:.1f} min', flush=True)
        self.model.eval()

    def score(self, d, idx, batch=256):
        torch = self.torch
        out = []
        with torch.no_grad():
            for s in range(0, len(idx), batch):
                j = idx[s:s + batch]
                x = self.prep(d['images'][j])
                out.append(torch.sigmoid(self.model(x, self.onehot(d['target'][j].astype(str)))).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def features(self, d, idx, batch=256):
        torch = self.torch
        out = []
        with torch.no_grad():
            for s in range(0, len(idx), batch):
                out.append(self.model.features(self.prep(d['images'][idx[s:s + batch]])).cpu().numpy())
        return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(ap, 'runs/cnn_baseline')
    ap.add_argument('--arch', choices=('small', 'resnet18'), default='small')
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    d, lab, hard, split, in_dom, val_idx, test_idx, rng = setup(a)
    draw = train_sampler(d, lab, hard, split, a, rng)
    tr = Trainer(a.arch, a.device)
    tr.fit(d, lab, draw, a.steps, a.batch, a.lr if a.arch == 'small' else 3e-4)
    res = {f'cnn_{a.arch}': report(f'cnn_{a.arch}', tr.score(d, val_idx), lab[val_idx], tr.score(d, test_idx),
                                   d, lab, hard, test_idx, in_dom, rng, a.boot)}
    lora = Path(a.out).parent / 'vlm_lora' / 'summary.json'
    if lora.exists():                                  # print the VLM rows on the same test frames
        print('\nsame test frames, from', lora)
        for k, v in json.loads(lora.read_text()).items():
            if isinstance(v, dict) and 'all' in v:
                b = v['all']['balanced_accuracy']
                print(f'  {k:13s} bal_acc {b[0]:.2f} [{b[1]:.2f}, {b[2]:.2f}]  auroc {v["all"]["auroc"][0]:.2f}  '
                      f'hardFP {v["all"]["hard_negative_fpr"][0]:.2f}')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res['config'] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(a).items()}
    (out / f'summary_{a.arch}.json').write_text(json.dumps(res, indent=2))
    tr.torch.save(tr.model.state_dict(), out / f'model_{a.arch}.pt')
    print('wrote', out / f'summary_{a.arch}.json')


if __name__ == '__main__':
    main()
