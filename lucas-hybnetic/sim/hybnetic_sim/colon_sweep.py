"""Which tip, magnet and cable sizes get through the colon phantom?

    python -m hybnetic_sim.colon_sweep --out runs/colon_sweep.csv --workers 4

Every design is run three times with friction and magnet strength shifted (nominal; friction
+25 % and moment -10 %; friction -25 % and moment +10 %), because a single run is sensitive to small changes.
"""
from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

VARIANTS = ((1.0, 1.0), (1.25, 0.9), (0.75, 1.1))

BASE = dict(shell=(10, 20), magnet=(6, 10), cable=1.0, friction=0.2, head='follow',
            half1_up=False, cable_modulus=2e8, wet=True, pieces=1)


def designs():
    """(group, label, changes to BASE)."""
    out = [('base', 'base', {})]
    for s in ((8, 18), (10, 30), (12, 20), (12, 30), (12, 40), (14, 24), (14, 32), (16, 24), (18, 24)):
        out.append(('tip', f'{s[0]}x{s[1]}', dict(shell=s)))
    for m in ((3, 3), (3, 6), (4, 6), (4, 10), (5, 10), (6, 6), (8, 10)):
        out.append(('magnet', f'{m[0]}x{m[1]}', dict(magnet=m)))
    for c in (0.7, 1.5, 2.0, 3.0):
        out.append(('cable', f'{c} mm', dict(cable=c)))
    for e in (5e7, 1e9):
        out.append(('cable stiffness', f'{e:.0e} Pa', dict(cable_modulus=e)))
    out.append(('cable stiffness', '3 mm at 2e+07 Pa', dict(cable=3.0, cable_modulus=2e7)))
    for f in (0.4, 0.6):
        for m in ((4, 10), (5, 10), (6, 10)):
            out.append(('friction', f'{f} with {m[0]}x{m[1]}', dict(friction=f, magnet=m)))
    out += [('setup', 'half 1 on top', dict(half1_up=True)),
            ('setup', 'no water', dict(wet=False)),
            ('setup', 'bare 3x3 magnet', dict(shell=None, magnet=(3, 3), cable=0.6))]
    for m in ((4, 10), (5, 10), (6, 10)):
        out.append(('head fixed', f'{m[0]}x{m[1]}', dict(head='fixed', magnet=m)))
    # Combinations to buy against, at twice the nominal friction, and through two pieces.
    for shell, cable in (((10, 20), 1.0), ((10, 20), 1.5), ((10, 25), 1.5), ((10, 30), 2.0)):
        out.append(('combined', f'{shell[0]}x{shell[1]}, {cable} mm cable, friction 0.4',
                    dict(shell=shell, cable=cable, friction=0.4)))
    for cable in (1.0, 1.5):
        out.append(('two pieces', f'10x20, {cable} mm cable', dict(cable=cable, pieces=2)))
    return out


def _one(job):
    group, label, change, k = job
    from .colon_demo import run, tip_config
    kw = {**BASE, **change}
    head = kw.pop('head')
    fr, mo = VARIANTS[k]
    kw['friction'] *= fr
    cfg = tip_config(moment_scale=mo, **kw)
    try:
        res, _ = run(cfg, head, seconds=40.0)
    except RuntimeError:                              # unstable: once more at half the time step
        cfg['sim']['timestep'] /= 2
        try:
            res, _ = run(cfg, head, seconds=40.0)
        except RuntimeError:
            print(group, label, k, 'unstable, left out', flush=True)
            return None
    return dict(group=group, label=label, variant=k, **res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='runs/colon_sweep.csv')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--groups', nargs='*', help='only these groups')
    a = ap.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    jobs = [(*d, k) for k in range(len(VARIANTS)) for d in designs() if not a.groups or d[0] in a.groups]
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool, open(a.out, 'w', newline='') as f:
        w = None
        for fut in as_completed([pool.submit(_one, j) for j in jobs]):
            r = fut.result()
            if r is None:
                continue
            if w is None:
                w = csv.DictWriter(f, r)
                w.writeheader()
            w.writerow(r)
            f.flush()
            print(r['group'], r['label'], r['variant'], 'passed' if r['passed'] else 'stuck',
                  f"{r['reached_mm']:.0f}/{r['tube_mm']:.0f} mm in {r['time_s']} s", flush=True)


if __name__ == '__main__':
    main()
