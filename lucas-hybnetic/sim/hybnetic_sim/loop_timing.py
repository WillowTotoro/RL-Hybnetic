"""Computing time of the inspection loop itself, without the physics and the rendered camera.

    MUJOCO_GL=egl python -m hybnetic_sim.loop_timing --seeds 1 2 3

Times, during real runs of the loop, one control step (InspectSteering.drive: the magnet angles for
the wanted heading and pull) and one look (Spotter.detect on a 128 x 128 picture). On the robot the
camera, the tracker and the magnet drives add their own delays. Run it on an otherwise idle machine.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from .colon_scene import ColonScene, World
from .doctor import SimDoctor
from .inspect_loop import InspectConfig, Inspector
from .spotter import Spotter


def timed(f, times):
    def run(*a, **kw):
        t0 = time.perf_counter()
        out = f(*a, **kw)
        times.append(1e3 * (time.perf_counter() - t0))
        return out
    return run


def cpu():
    try:
        return next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name'))
    except (OSError, StopIteration):
        return platform.processor()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    ap.add_argument('--seconds', type=float, default=30.0, help='simulated seconds per seed')
    a = ap.parse_args()
    steps, looks = [], []
    spotter = Spotter()
    spotter.detect = timed(spotter.detect, looks)
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        scene = ColonScene(World.sample(rng), rng, medium='fog')
        scene.steer.drive = timed(scene.steer.drive, steps)
        Inspector(scene, spotter, SimDoctor(rng), InspectConfig(max_seconds=a.seconds)).run()
        scene.close()

    def row(ms, limit):
        ms = np.array(ms[1:])                             # the first call also warms up caches
        return dict(calls=len(ms), median_ms=round(float(np.median(ms)), 2), slowest_5_percent_ms=round(float(np.percentile(ms, 95)), 2),
                    max_ms=round(float(ms.max()), 2), limit_ms=limit, over_limit=round(float(np.mean(ms > limit)), 4))
    print(json.dumps(dict(cpu=cpu(), control_step=row(steps, 1e3 / ColonScene.CONTROL_HZ),
                          spotter=row(looks, 1e3 / InspectConfig().look_hz)), indent=1))


if __name__ == '__main__':
    main()
