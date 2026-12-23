"""Run the inspection loop many times with everything varied, and count what it found.

    MUJOCO_GL=egl python -m hybnetic_sim.inspect_sweep --runs 40 --workers 4 --out runs/inspect_sweep

Friction, body thickness and stiffness, fluid, magnet strength, drive speed and delay, lighting,
and the lesions themselves are drawn anew for each seed (colon_scene.World.sample).
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .tracking import tracking_error


def _one(job):
    seed, out, medium, network, once, drive_by, driver, shape, tracking = job
    from .inspect_loop import InspectConfig, run_one
    from .spotter import Spotter
    cfg = InspectConfig(glance_frames=0 if drive_by else InspectConfig.glance_frames)
    if once:
        cfg = InspectConfig(glance_frames=cfg.glance_frames, standoffs=(0.015, 0.008, 0.024), turns=(),
                            memory_frames=10 ** 9, place_seconds=1e9)
    try:
        return run_one(seed, str(Path(out) / f'run_{seed:03d}'), medium=medium, spotter=network and Spotter(network), cfg=cfg,
                       driver=driver, shape=shape, tracking=tracking)
    except Exception as e:                                # one broken run must not lose the others
        return dict(seed=seed, error=repr(e))


def summarise(rows):
    good = [r for r in rows if 'error' not in r]
    faults = [r for r in good if r['outcome'].startswith('simulation')]
    n = sum(r['lesions'] for r in good)
    hit = sum(r['reported'] for r in good)
    flat = lambda key: [v for r in good for v in r[key]]                      # noqa: E731
    pos = flat('position_error_mm')
    return dict(runs=len(rows), crashed=len(rows) - len(good), simulation_faults=len(faults),
                reached_end=sum(r['finished'] for r in good), lesions=n, reported=hit,
                reported_share=round(hit / max(n, 1), 3),
                named_right_by_robot=sum(r['named_right_by_robot'] for r in good),
                passed_unreported=sum(r['passed_unreported'] for r in good),
                never_reached=n - hit - sum(r['passed_unreported'] for r in good),
                questions=sum(r['asked'] for r in good),
                needless_questions=sum(r['needless_questions'] for r in good),
                duplicates=sum(r['duplicates'] for r in good), dismissed=sum(r['dismissed'] for r in good),
                position_error_mm_median=round(float(np.median(pos)), 1) if pos else None,
                position_error_mm_p90=round(float(np.percentile(pos, 90)), 1) if pos else None,
                spotted_from_mm_median=round(float(np.median(flat('spotted_from_mm'))), 1) if pos else None,
                closest_mm_median=round(float(np.median(flat('closest_mm'))), 1) if pos else None,
                seconds_median=round(float(np.median([r['seconds'] for r in good])), 1) if good else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', type=int, default=40)
    ap.add_argument('--first-seed', type=int, default=0)
    ap.add_argument('--seeds', type=int, nargs='*', help='these seeds instead')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--out', default='runs/inspect_sweep')
    ap.add_argument('--medium', default='clear', choices=('clear', 'haze', 'fog', 'milky', 'mix'), help='what the fluid looks like')
    ap.add_argument('--driver', default='map', choices=('map', 'camera'), help='camera: does not know the tube')
    ap.add_argument('--shape', choices=('random', 'winding'), help='another colon for every seed, not the phantom')
    ap.add_argument('--track-error', type=float, nargs=2, metavar=('MM', 'DEG'),
                    help='error of the tip position and direction the robot goes by (camera driver only)')
    ap.add_argument('--spotter', help='folder of another spotter network')
    ap.add_argument('--no-return', action='store_true',
                    help='for comparison: do not go back to the best view, turn, or ask from memory')
    ap.add_argument('--no-stop', action='store_true', help='for comparison: do not stop when something is first seen')
    a = ap.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(_one, (s, a.out, a.medium, a.spotter, a.no_return, a.no_stop, a.driver, a.shape,
                                    tracking_error(a.track_error)))
                for s in a.seeds or range(a.first_seed, a.first_seed + a.runs)]
        for fut in as_completed(jobs):
            r = fut.result()
            rows.append(r)
            print(r['seed'], r.get('error') or f"{r['outcome']}: {r['reported']}/{r['lesions']} lesions, "
                  f"{r['needless_questions']} needless questions, {r['seconds']} s", flush=True)
            rows.sort(key=lambda q: q['seed'])
            (out / 'runs.json').write_text(json.dumps(rows, indent=1))
            (out / 'summary.json').write_text(json.dumps(summarise(rows), indent=1))
    print(json.dumps(summarise(rows), indent=1))


if __name__ == '__main__':
    main()
