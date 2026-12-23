"""Spot lesions in the tip-camera image, and say where in the image they are.

A small fully convolutional network turns one 128 x 128 frame into a 16 x 16 grid; every cell gets
a probability for nothing / bump / rough / narrowing / decoy. The peak cell is the direction to
steer towards, which the yes/no classifiers trained on the old tube (cnn_baseline, vlm_lora) do
not give. Any object with the same `detect(image) -> [Detection]` can replace it in inspect_loop.

    # frames from random tip poses in the colon, labelled by the simulator (no physics, CPU is fine)
    for w in 0 1 2 3; do python -m hybnetic_sim.spotter collect --frames 2500 --worker $w --out data/colon_frames & done; wait
    python -m hybnetic_sim.spotter train --frames data/colon_frames --out models/colon_spotter

    # then again with frames from real drives, where the first network makes its mistakes
    for w in 0 1 2 3; do python -m hybnetic_sim.spotter collect --driven --name driven --frames 1100 --worker $w --out data/colon_frames & done; wait
    python -m hybnetic_sim.spotter train --frames data/colon_frames --start models/colon_spotter --lr 1e-3 --epochs 6

Workers 0, 1, ... draw different seeds; the last worker's file of each kind is only tested on.
"""
from __future__ import annotations

import argparse
import colorsys
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .colon_lesions import FINDINGS, HAZY, KINDS, Lesions
from .tip_camera import TipCamera, TipView, led_colour

SIZE, GRID = 128, 16
CELL = SIZE // GRID
LENS_RECESS = 0.001            # m behind the front of the tip
REACH = 0.20                   # m, further than the line of sight in the S-shaped tube
MIN_PIXELS = 12                # a lesion with fewer pixels in view is neither positive nor negative
MIN_CELL = 6                   # pixels of a lesion that make its cell positive


@dataclass
class Detection:
    kind: str
    score: float               # probability of its best cell
    u: float                   # image position, 0..1 from the top left
    v: float
    size: float                # fraction of the image it covers


MEDIA = ('clear', 'haze', 'fog')
CLEAR = 9.0                    # m, a fog end so far away that nothing changes


def sample_view(rng, murky=0.15, medium=None):
    """Random wall colour, LED, noise and fluid. medium: 'clear'; 'haze', nothing visible beyond
    80-200 mm; 'fog', beyond 30-60 mm; 'milky', beyond 25-60 mm and bright, because the fluid sends
    the light back; 'mix', one of the first three; None, fog with chance `murky`, else
    haze. The camera only draws it with TipCamera(fog=True). The fluid is grey, brown or red."""
    kelvin = rng.uniform(2700, 6500)
    r, u = rng.random(), rng.random()
    if medium is None:
        medium = 'fog' if r < murky else 'haze'
    elif medium == 'mix':
        medium = MEDIA[int(3 * r)]
    fog_end = {'clear': CLEAR, 'haze': 0.08 + 0.12 * u, 'fog': 0.03 + 0.03 * u,
               'milky': 0.025 + 0.035 * u}[medium]
    wall = colorsys.hsv_to_rgb(rng.uniform(0.97, 1.06) % 1.0, rng.uniform(0.25, 0.55), rng.uniform(0.55, 0.85))
    fogs = ((0.05, 0.05, 0.06), (0.10, 0.09, 0.08), (0.22, 0.08, 0.06))
    fog = fogs[rng.integers(len(fogs))]
    if medium == 'milky':
        fog = tuple(rng.uniform(0.25, 0.5) * np.array([1.0, 0.95, 0.88]))
    return TipView(wall_rgba=(*wall, 1.0), fog_rgb=fog, fog_start=0.2 * fog_end,
                   fog_end=fog_end, led_intensity=rng.uniform(0.7, 1.4), led_rgb=led_colour(kelvin),
                   noise_std=rng.uniform(1.0, 6.0), gamma=rng.uniform(1.6, 2.2), extra={'led_kelvin': kelvin})


def any_view(rng):
    """Half of the time what the robot was first trained on, else a fluid that sends the light back:
    any colour from white over yellow to blood red, sight 15 mm to 20 cm."""
    if rng.random() < 0.5:
        return sample_view(rng, medium='mix')
    view = sample_view(rng, medium='haze')
    sight = float(np.exp(rng.uniform(math.log(0.015), math.log(0.2))))
    green = rng.uniform(0.2, 1.0)
    view.fog_rgb = tuple(rng.uniform(0.08, 0.55) * np.array([1.0, green, green * rng.uniform(0.6, 1.0)]))
    view.fog_start, view.fog_end = 0.2 * sight, sight
    return view


def label(lesions, cam):
    """Label map of the current view. A lesion that has lost 3/4 of its contrast to the fog is HAZY."""
    v = cam.view
    sight = v.fog_start + 0.75 * (v.fog_end - v.fog_start) if cam.fog else None
    return lesions.label_map(cam.segmentation(), cam.sim.data.cam_xpos[cam.cam_id], sight)


# ------------------------------------------------------------------ frames
class PoseSampler:
    """Puts the tip camera at a random pose the catheter tip could have, without running physics."""

    def __init__(self, sim, cam):
        self.sim, self.cam, self.ph = sim, cam, sim.info['phantom']
        caps = self.ph.fold_capsules()
        self.a = np.array([c[0] for c in caps])
        self.b = np.array([c[1] for c in caps])
        self.r = caps[0][2]
        self.nose = 0.5 * sim.cfg['tip']['shell_length'] - LENS_RECESS
        self.max_off = self.ph.r_in - sim.cfg['tip']['shell_radius'] - 0.0005

    def _blocked(self, p):
        ab = self.b - self.a
        t = np.clip(((p - self.a) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
        return np.linalg.norm(self.a + t[:, None] * ab - p, axis=1).min() < self.r + 0.001

    def __call__(self, rng, s, spread=math.radians(14)):
        """spread: how far the nose usually is off the tube's direction."""
        up = np.array([0.0, 1.0, 0.0])
        while True:
            c, d, side, _ = self.ph._frame(self.ph.route_line('colon')[0], s)
            # The tip sinks, so most poses are low in the bore.
            r, th = self.max_off * math.sqrt(rng.random()), rng.normal(-math.pi / 2, 0.9)
            yaw, pitch = rng.normal(0, spread), rng.normal(math.radians(5), spread)
            axis = math.cos(pitch) * (math.cos(yaw) * d + math.sin(yaw) * side) + math.sin(pitch) * up
            p = c + r * (math.cos(th) * side + math.sin(th) * up) + self.nose * axis
            if self.ph.project('colon', p)[1] < self.ph.r_in - 0.002 and not self._blocked(p):
                break
        x = np.cross(axis, up)
        x /= np.linalg.norm(x)
        y = np.cross(x, axis)
        roll = rng.uniform(-math.pi, math.pi)
        xr = math.cos(roll) * x + math.sin(roll) * y
        rot = np.column_stack([xr, np.cross(-axis, xr), -axis])
        data = self.sim.data
        data.cam_xpos[self.cam.cam_id] = p
        data.cam_xmat[self.cam.cam_id] = rot.flatten()
        data.light_xpos[self.cam.led] = p
        data.light_xdir[self.cam.led] = axis
        return p, rot


def inspection_config(targets=4, **tip):
    """Colon with a camera tip on a soft string. The frames were made with this 6 x 16 mm tip."""
    from .colon_demo import tip_config
    cfg = tip_config(**{**dict(shell=(6.0, 16.0), magnet=(4.0, 10.0), cable=2.5, cable_modulus=2e7,
                               cable_density=1200.0), **tip})
    # The lens sits behind the rounded nose, so a wall the tip touches is still in front of it.
    cfg['tip_camera'].update(enabled=True, offset=-LENS_RECESS)
    cfg['targets'].update(count=targets, ring_parts=48)
    return cfg


def hide_robot(sim):
    m = sim.model
    for i in range(m.ngeom):
        if m.geom_bodyid[i] != 0:
            m.geom_rgba[i, 3] = 0.0


def collect(frames, seed, medium='mix', kinds=None):
    """images, label maps (uint8, 0 or 1 + kind), and scene id of each frame."""
    from .sim import YTubeSim
    rng = np.random.default_rng(seed)
    sim = YTubeSim(inspection_config())
    hide_robot(sim)
    cam = TipCamera(sim, SIZE, SIZE, fast=True, fog=True)
    cam.reach = REACH
    les, pose = Lesions(sim), PoseSampler(sim, cam)
    total = pose.ph.route_line('colon')[1][-1]
    imgs, maps, scene = [], [], []
    k = 0
    while len(imgs) < frames:
        cam.view = sample_view(rng, medium=medium)
        les.place(rng, cam.view.wall_rgba[:3], **({'kinds': kinds} if kinds else {}))
        for _ in range(12):
            if les.items and rng.random() < 0.7:          # from far to right next to a lesion
                s = les.items[rng.integers(len(les.items))]['s'] - rng.uniform(0.012, 0.055)
            else:
                s = rng.uniform(0.02, total - 0.03)
            pose(rng, float(np.clip(s, 0.02, total - 0.03)))
            try:
                lab = label(les, cam)
            except IndexError:                            # rare MuJoCo segmentation fault: no label
                continue
            imgs.append(cam.render(rng))
            maps.append(lab)
            scene.append(k)
        k += 1
    cam.close()
    sim.close()
    return np.stack(imgs[:frames]), np.stack(maps[:frames]), np.array(scene[:frames])


def collect_shapes(frames, seed, per_shape=60):
    """Like collect, but in a new random colon every `per_shape` frames, in any fluid. Also returns
    where the way ahead is in each picture (opening_net): u, v and how far one can see there, m."""
    from .colon_shapes import random_shape, use_shape
    from .sim import YTubeSim
    rng = np.random.default_rng([seed, 3])
    imgs, maps, scene, way = [], [], [], []
    grid, k = (np.arange(SIZE) + 0.5) / SIZE, 0
    while len(imgs) < frames:
        shape = random_shape(100_000 + 1000 * seed + k, winding=bool(k % 2))
        sim = YTubeSim(use_shape(inspection_config(), shape))
        hide_robot(sim)
        cam = TipCamera(sim, SIZE, SIZE, fast=True, fog=True)
        cam.reach = REACH
        deep = cam._small_renderer()
        deep.enable_depth_rendering()
        les, pose = Lesions(sim), PoseSampler(sim, cam)
        total = pose.ph.route_line('colon')[1][-1]
        for n in range(per_shape):
            if n % 6 == 0:
                cam.view = any_view(rng)
                les.place(rng, cam.view.wall_rgba[:3])
            s = rng.uniform(0.02, total - 0.03)
            if les.items and rng.random() < 0.6:
                s = les.items[rng.integers(len(les.items))]['s'] - rng.uniform(0.008, 0.055)
            pose(rng, float(np.clip(s, 0.02, total - 0.03)), math.radians(14 if rng.random() < 0.6 else 35))
            try:
                lab = label(les, cam)
            except IndexError:
                continue
            imgs.append(cam.render(rng))
            maps.append(lab)
            scene.append(k)
            cam._update(deep)
            z = np.minimum(deep.render(), REACH)
            v, u = np.nonzero(z >= np.percentile(z, 98))
            way.append((grid[u].mean(), grid[v].mean(), np.percentile(z, 98)))
        deep.close()
        cam.close()
        sim.close()
        k += 1
    return tuple(np.array(x[:frames]) for x in (imgs, maps, scene, way))


def collect_driven(frames, seed, spotter=None, medium='mix', shapes=False):
    """Like collect, but from full inspection runs: the views, mistakes included, that the robot
    really gets when it drives with the current network. Training on these removes most false alarms.
    shapes: another unknown colon every run, half of the runs in milky fluid."""
    from .colon_scene import ColonScene, World
    from .doctor import SimDoctor
    from .inspect_loop import InspectConfig, Inspector
    imgs, maps, scene = [], [], []
    k = 0
    while len(imgs) < frames:
        rng = np.random.default_rng([seed, k])
        if shapes:
            from .camera_scene import UnknownColonScene
            from .colon_shapes import random_shape
            sc = UnknownColonScene(World.sample(rng), rng, medium='milky' if k % 2 else medium,
                                   shape=random_shape(200_000 + 1000 * (seed % 1000) + k, winding=bool(k % 4 > 1)))
        else:
            sc = ColonScene(World.sample(rng), rng, medium=medium)
        last = [None]

        def keep(ins):
            p = sc.sim.tip_state()
            now = np.r_[1e3 * p.position, 50.0 * p.axis]
            if last[0] is not None and np.linalg.norm(now - last[0]) < 1.0:
                return                                    # hardly moved: the same picture again
            try:
                lab = label(sc.lesions, sc.camera)
            except IndexError:
                return
            last[0] = now
            imgs.append(ins.image)
            maps.append(lab)
            scene.append(k)
        ins = Inspector(sc, spotter or Spotter(), SimDoctor(rng, delay=0.5), InspectConfig(max_seconds=70.0), on_frame=keep)
        ins.run()
        sc.close()
        k += 1
        print(f'run {k}: {ins.outcome}, {len(imgs)} frames', flush=True)
    return np.stack(imgs), np.stack(maps), np.array(scene)


def cell_targets(maps):
    """(N, 16, 16) class per cell, and a mask that is 0 where the label is too thin
    or too hazy to judge."""
    n = len(maps)
    c = maps.reshape(n, GRID, CELL, GRID, CELL).transpose(0, 1, 3, 2, 4).reshape(n, GRID, GRID, -1)
    count = np.stack([(c == k + 1).sum(-1) for k in range(len(KINDS))], -1)
    best = count.argmax(-1)
    top = count.max(-1)
    whole = np.stack([(maps == k + 1).sum((1, 2)) for k in range(len(KINDS))], -1)
    enough = np.take_along_axis(whole[:, None, None, :].repeat(GRID, 1).repeat(GRID, 2), best[..., None], -1)[..., 0]
    y = np.where((top >= MIN_CELL) & (enough >= MIN_PIXELS), best + 1, 0)
    ok = (y > 0) | ((top == 0) & ~(c == HAZY).any(-1))
    return y.astype(np.int64), ok


# ------------------------------------------------------------------ network
def build(torch, outputs=1 + len(KINDS)):
    nn = torch.nn

    def conv(i, o, stride=1, dil=1):
        return nn.Sequential(nn.Conv2d(i, o, 3, stride, dil, dil, bias=False), nn.BatchNorm2d(o), nn.ReLU())
    return nn.Sequential(conv(3, 24, 2), conv(24, 32), conv(32, 64, 2), conv(64, 64), conv(64, 96, 2),
                         conv(96, 96), conv(96, 96, dil=2), conv(96, 96, dil=4), conv(96, 96),
                         nn.Conv2d(96, outputs, 1))


def _prep(torch, x):
    return (torch.as_tensor(x).permute(0, 3, 1, 2).float() / 255 - 0.45) / 0.25


class Spotter:
    def __init__(self, path=None):
        import torch
        path = Path(path or Path(__file__).resolve().parents[1] / 'models' / 'colon_spotter')
        torch.set_num_threads(1)
        self.torch, self.net = torch, build(torch)
        self.net.load_state_dict(torch.load(path / 'model.pt', map_location='cpu', weights_only=True))
        self.net.eval()

    def probabilities(self, image):
        with self.torch.no_grad():
            return self.net(_prep(self.torch, image[None])).softmax(1)[0].numpy()

    def detect(self, image, threshold=0.5):
        return decode(self.probabilities(image), threshold)


def decode(p, threshold=0.5):
    """Connected cells of the grid -> detections, best first. p: (1 + kinds, 16, 16)."""
    import cv2
    any_p = 1.0 - p[0]
    n, blob = cv2.connectedComponents((any_p >= threshold).astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        cells = blob == k
        kind = int((p[1:] * cells).sum((1, 2)).argmax())
        score = any_p * cells
        i, j = np.unravel_index(score.argmax(), score.shape)
        # Centre of the best cell and its neighbours, for finer aim than one cell.
        ii, jj = np.mgrid[max(i - 1, 0):min(i + 2, GRID), max(j - 1, 0):min(j + 2, GRID)]
        w = score[ii, jj] ** 2
        out.append(Detection(KINDS[kind], float(score.max()), float(((jj + 0.5) * w).sum() / w.sum() / GRID),
                             float(((ii + 0.5) * w).sum() / w.sum() / GRID), float(cells.mean())))
    return sorted(out, key=lambda d: -d.score)


# ------------------------------------------------------------------ training
def evaluate(probs, maps):
    """Per lesion kind in view: found at all (any detection on it), right name. Plus false alarms."""
    res = {k: [0, 0, 0] for k in KINDS}                   # in view, found, named right
    clean = alarms = 0
    for p, m in zip(probs, maps):
        dets = [d for d in decode(p)]
        used = set()
        for ki, k in enumerate(KINDS):
            mask = m == ki + 1
            if mask.sum() < MIN_PIXELS:
                continue
            res[k][0] += 1
            for i, d in enumerate(dets):
                y, x = int(d.v * SIZE), int(d.u * SIZE)
                if mask[max(0, y - 8):y + 9, max(0, x - 8):x + 9].any():
                    res[k][1] += 1
                    res[k][2] += d.kind == k
                    used.add(i)
                    break
        if not m.any():
            clean += 1
            alarms += any(d.kind in FINDINGS for d in dets)
    return {'per_kind': {k: dict(in_view=v[0], found=round(v[1] / max(v[0], 1), 3),
                                 named_right=round(v[2] / max(v[0], 1), 3)) for k, v in res.items()},
            'empty_frames': clean, 'false_alarm_rate': round(alarms / max(clean, 1), 3)}


def train(files, out, epochs=14, batch=64, lr=2e-3, seed=0, test_file=None, driven=(), start=None):
    """driven: frame files from `collect --driven`; the last one is only tested on. start: folder of
    a trained network to continue from."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    files = sorted(files)
    test_file = test_file or files[-1]
    driven = sorted(driven)
    data = [np.load(f) for f in [f for f in files if f != test_file] + driven[:-1]]
    x, m = np.concatenate([d['images'] for d in data]), np.concatenate([d['maps'] for d in data])
    y, ok = cell_targets(m)
    net = build(torch)
    if start:
        net.load_state_dict(torch.load(Path(start) / 'model.pt', map_location='cpu', weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    steps = epochs * (len(x) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    weight = torch.tensor([1.0, 3.0, 3.0, 3.0, 3.0])
    t0 = time.time()
    for ep in range(epochs):
        order, losses = rng.permutation(len(x)), []
        for k in range(len(x) // batch):
            i = np.sort(order[k * batch:(k + 1) * batch])
            xb, yb, mb = _prep(torch, x[i]), torch.as_tensor(y[i]), torch.as_tensor(ok[i])
            r, f = int(rng.integers(4)), bool(rng.integers(2))      # the camera rolls freely
            xb, yb, mb = (torch.rot90(q, r, (-2, -1)) for q in (xb, yb, mb))
            if f:
                xb, yb, mb = (q.flip(-1) for q in (xb, yb, mb))
            xb = xb * torch.empty(len(i), 1, 1, 1).uniform_(0.8, 1.2) + 0.05 * torch.randn_like(xb)
            loss = torch.nn.functional.cross_entropy(net(xb), yb, weight=weight, reduction='none')
            loss = (loss * mb).sum() / mb.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        print(f'epoch {ep + 1}/{epochs}  loss {np.mean(losses):.4f}  {time.time() - t0:.0f} s', flush=True)
    net.eval()

    def test(path):
        t = np.load(path)
        with torch.no_grad():
            probs = np.concatenate([net(_prep(torch, t['images'][i:i + 256])).softmax(1).numpy()
                                    for i in range(0, len(t['images']), 256)])
        return dict(evaluate(probs, t['maps']), test_frames=len(probs))
    res = dict(random_poses=test(test_file), train_frames=len(x), epochs=epochs)
    if driven:
        res['driven'] = test(driven[-1])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out / 'model.pt')
    (out / 'summary.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--frames', type=int, default=2500)
    c.add_argument('--worker', type=int, default=0)
    c.add_argument('--first-seed', type=int, default=0, help='added to the seed, for frames unlike an earlier batch')
    c.add_argument('--medium', default='mix', choices=(*MEDIA, 'mix'), help='what the fluid looks like')
    c.add_argument('--out', default='data/colon_frames')
    c.add_argument('--kinds', default=None,
                   help='comma list of lesion kinds to place (default KINDS); e.g. add the held-out '
                        'bleeding,mass for vlm_colon. Label values: 1 + colon_lesions.ALL_KINDS index')
    c.add_argument('--driven', action='store_true', help='take the frames from inspection runs with the current network')
    c.add_argument('--shapes', action='store_true', help='in random colon shapes and any fluid, for opening_net too')
    c.add_argument('--start', help='with --driven: folder of the network that drives')
    c.add_argument('--name', default='colon', help='file prefix: <name>_w<worker>.npz')
    t = sub.add_parser('train')
    t.add_argument('--frames', default='data/colon_frames')
    t.add_argument('--out', default='models/colon_spotter')
    t.add_argument('--start', help='folder of a trained network to continue from')
    t.add_argument('--lr', type=float, default=2e-3)
    t.add_argument('--epochs', type=int, default=14)
    a = ap.parse_args()
    if a.cmd == 'collect':
        kinds = tuple(a.kinds.split(',')) if a.kinds else None
        extra = {}
        if a.driven:
            x, m, s = collect_driven(a.frames, a.first_seed + 5000 + a.worker, Spotter(a.start), a.medium, a.shapes)
        elif a.shapes:
            x, m, s, extra['way'] = collect_shapes(a.frames, a.first_seed + a.worker)
        else:
            x, m, s = collect(a.frames, a.first_seed + 1000 + a.worker, a.medium, kinds)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(a.out) / f'{a.name}_w{a.worker}.npz', images=x, maps=m, scene=s, **extra)
        print(f'worker {a.worker}: {len(x)} frames, {np.mean([q.any() for q in m]):.0%} with a lesion in view')
    else:
        train([str(p) for p in Path(a.frames).glob('colon_w*.npz')], a.out, a.epochs, lr=a.lr,
              driven=[str(p) for p in Path(a.frames).glob('driven_w*.npz')], start=a.start)


if __name__ == '__main__':
    main()
