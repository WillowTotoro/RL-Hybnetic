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


def _one(job):
    seed, out, murky = job
    from .inspect_loop import run_one
    try:
        return run_one(seed, str(Path(out) / f'run_{seed:03d}'), murky=murky)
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
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--murky', type=float, default=0.0, help='chance of a cloudy fluid per run')
    ap.add_argument('--out', default='runs/inspect_sweep')
    a = ap.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(_one, (s, a.out, a.murky)) for s in range(a.first_seed, a.first_seed + a.runs)]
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
