"""Run one language-commanded navigation episode and optionally record a video.

    MUJOCO_GL=egl python -m hybnetic_sim.demo --command "go left" --out left.mp4
    python -m hybnetic_sim.demo --command "right then left" --pose truth
    python -m hybnetic_sim.demo --preset wet --set phantom.inner_radius=0.003

--pose camera (default) closes the loop on the tip position found in the rendered
camera frame: background subtraction for a bare magnet, or the repository's own
tip tracker when the tip carries a dark sleeve and red marker (preset marked_tip).
--pose truth uses the simulator's ground truth instead.

Language-guided tracking: --cue gives the sentence that tells the tracker what
to look for; a colour search finds the tip, then background subtraction tracks it.

    python -m hybnetic_sim.demo --preset green_led --cue "the robot shines with a green LED" \
        --occlude 4:6 --recue "6.5:the green light, it's in the trunk" --wait-for-operator
"""
from __future__ import annotations

import argparse
import ast
import math
import time

import cv2
import mujoco
import numpy as np

from .controller import RouteSteering
from .sim import YTubeSim, load_config


def apply_overrides(cfg, preset=None, sets=()):
    if preset:
        for section, values in cfg['presets'][preset].items():
            cfg[section].update(values)
    for item in sets:
        key, value = item.split('=', 1)
        section, name = key.split('.', 1)
        try:
            cfg[section][name] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            cfg[section][name] = value
    return cfg


def _overlay(frame, sim, steer, pose, command, cal, tracker=None):
    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    s = cal['px_per_mm'] * 1000.0

    def px(x, z):
        return (int(round(cal['origin_u'] - z * s)), int(round(cal['origin_v'] + x * s)))

    if pose is not None:
        x, z, a = pose
        tip = px(x, z)
        L = 0.012
        cv2.circle(img, tip, 7, (40, 200, 40), 2)
        if a is not None:
            cv2.arrowedLine(img, tip, px(x + L * math.sin(a), z + L * math.cos(a)),
                            (40, 200, 40), 2, tipLength=0.3)
        if steer.route is not None:
            _, h = steer.phantom.point_at(steer.route, steer.s + steer.gains.lookahead)
            cv2.arrowedLine(img, tip, px(x + L * h[0], z + L * h[2]), (230, 200, 0), 2,
                            tipLength=0.3)
    st = sim.tip_state()
    b_mt = np.linalg.norm(st.field) * 1e3
    tube = steer.phantom.nearest_tube(st.position)
    lines = [f'command: "{command}"  ->  route: {steer.route}',
             f't = {sim.time:5.1f} s   |B| = {b_mt:4.1f} mT   magnet now in tube: {tube}',
             'green: tracked magnet   cyan: desired heading' if pose is not None else 'TIP LOST']
    cue = getattr(tracker, 'cue', None)
    if cue is not None:
        lines += [f'cue: "{cue.text}"',
                  f'  -> colour={cue.colour} region={cue.region} ({cue.source})   '
                  f'tracker: {tracker.state.upper()}']
    for i, t in enumerate(lines):
        cv2.putText(img, t, (12, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    # Inset: dials for the 4 REGO magnet angles, laid out as the magnets sit in the
    # image (rows = X, columns = -Z). The pointer shows each servo's angle.
    h, w = img.shape[:2]
    x0, y0, bw, bh = w - 200, h - 150, 190, 140
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (250, 250, 250), -1)
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (120, 120, 120), 1)
    cv2.putText(img, 'REGO magnet angles', (x0 + 6, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (30, 30, 30), 1, cv2.LINE_AA)
    from .scene import MAGNET_POSITIONS
    for i, (p, a) in enumerate(zip(MAGNET_POSITIONS, sim.magnet_angles)):
        cu = x0 + bw // 2 + int(-np.sign(p[2]) * 45)
        cv = y0 + 78 + int(np.sign(p[0]) * 32)
        cv2.circle(img, (cu, cv), 22, (170, 170, 170), 2)
        tip = (int(cu + 20 * math.cos(a)), int(cv - 20 * math.sin(a)))
        cv2.line(img, (cu, cv), tip, (30, 30, 200), 3)
        cv2.putText(img, str(i + 1), (cu - 32, cv + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (60, 60, 60), 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _set_tip_visible(sim, visible):
    """Occlusion stand-in: hide the magnet (and its sleeve) from the camera."""
    m = sim.model
    for name in ('tip_magnet', 'tip_body'):
        try:
            g = m.geom(name).id
        except KeyError:
            continue
        m.geom_rgba[g, 3] = 1.0 if visible else 0.0


def run(command='go left', pose_source='camera', seconds=20.0, out=None, cfg=None,
        control_hz=25.0, video_every=2, verbose=True, linger=2.0, side_view=True,
        follow_zoom=0.8, cue=None, occlude=None, recues=(), wait_for_operator=False,
        use_llm='auto'):
    """Run one episode; stops `linger` seconds after the tip is 15 mm into the target outlet tube.

    cue: operator sentence for language-guided tracking (camera pose only).
    occlude: (t0, t1) seconds during which the magnet is hidden from the camera.
    recues: [(t, sentence)] later operator sentences.
    wait_for_operator: after a loss, wait for the next sentence instead of
        searching again with the current cue.
    """
    sim = YTubeSim(cfg)
    steer = RouteSteering(sim)
    steer.reset_sim()
    target = steer.command(command)
    tracker = None
    recues = sorted(recues)
    if pose_source == 'camera' and cue is not None:
        from .vision import LanguageGuidedTracker
        tracker = LanguageGuidedTracker.for_sim(sim, use_llm=use_llm,
                                                auto_reacquire=not wait_for_operator)
        tracker.set_cue(cue, sim.time)
    elif pose_source == 'camera':
        if sim.cfg['tip']['marker'] and sim.cfg['tip']['body_length'] > 0:
            from .vision import SimTipTracker
            tracker = SimTipTracker(sim, detector_params={'threshold': 110})
        else:
            from .vision import MagnetBlobTracker
            tracker = MagnetBlobTracker.for_sim(sim)
    cal = sim.camera_calibration()
    frames, result, lost, stop_at = [], None, 0, 0
    dt = 1.0 / control_hz
    t0 = time.time()
    last_pose = None
    err_mm = []
    for k in range(int(seconds * control_hz)):
        frame = None
        if occlude is not None:
            _set_tip_visible(sim, not occlude[0] <= sim.time < occlude[1])
        while recues and sim.time >= recues[0][0]:
            tracker.set_cue(recues.pop(0)[1], sim.time)
        if tracker is not None:
            frame = sim.render()
            pose = tracker.track(frame, sim.time)
            lost += pose is None
            if pose is not None:
                st = sim.tip_state()
                err_mm.append(1e3 * math.hypot(pose[0] - st.position[0], pose[1] - st.position[2]))
        else:
            st = sim.tip_state()
            pose = (st.position[0], st.position[2], st.angle)
        if pose is not None:
            last_pose = pose
            sim.set_magnet_targets(steer.act(pose, sim.magnet_angles, sim.moment))
        # Tip lost: hold the last magnet command (as the hardware tip controller does).
        if out and k % video_every == 0:
            top = _overlay(frame if frame is not None else sim.render(), sim, steer, pose, command, cal,
                           tracker)
            if side_view:
                # Oblique camera that drifts with the magnet (halfway between the phantom
                # centre and the magnet) so the 3D tube and the magnet both stay in view.
                cid = sim.model.camera('side').id
                look = 0.5 * sim.info["side_target"] + 0.5 * sim.tip_state().position
                sim.model.cam_pos[cid] = look + follow_zoom * sim.info['side_offset']
                mujoco.mj_camlight(sim.model, sim.data)
                side = sim.render('side', top.shape[1], top.shape[0])
                cv2.putText(side, '3D view', (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1,
                            cv2.LINE_AA)
                top = np.hstack([side, top])
            frames.append(top)
        sim.step(dt)
        st = sim.tip_state()
        if result is None and steer.outlet_reached(st.position):
            result = target
            stop_at = k + int(linger * control_hz)
        if result is not None and k >= stop_at:
            break
    st = sim.tip_state()
    summary = {
        'command': command, 'target': target, 'reached': result,
        'success': result is not None and result == target,
        'sim_time_to_branch': None if result is None else round((stop_at - linger * control_hz) * dt, 2),
        'sim_time': round(sim.time, 2), 'wall_time': round(time.time() - t0, 1),
        'frames_tip_lost': int(lost),
        'final_tip_mm': np.round(st.position * 1e3, 1).tolist(),
        'final_tracked': None if last_pose is None else
        [round(last_pose[0] * 1e3, 1), round(last_pose[1] * 1e3, 1)],
        'route_progress_mm': round(steer.s * 1e3, 1),
    }
    if err_mm:
        summary['track_error_mm'] = {'median': round(float(np.median(err_mm)), 2),
                                     'p95': round(float(np.percentile(err_mm, 95)), 2)}
    if getattr(tracker, 'events', None):
        summary['tracker_events'] = [
            (round(t, 2), e, d if e != 'cue' else f'{d.colour}/{d.region} ({d.source})')
            for t, e, d in tracker.events]
    if out:
        import imageio
        imageio.mimwrite(out, frames, fps=control_hz / video_every, macro_block_size=1)
    sim.close()
    if verbose:
        print(summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--command', default='go left')
    ap.add_argument('--pose', choices=('camera', 'truth'), default='camera')
    ap.add_argument('--seconds', type=float, default=25.0)
    ap.add_argument('--out', default=None, help='mp4 path for the tracker-camera video')
    ap.add_argument('--config', default=None)
    ap.add_argument('--preset', default=None, help='name of a [presets.*] table in the config')
    ap.add_argument('--set', action='append', default=[], metavar='SECTION.KEY=VALUE')
    ap.add_argument('--linger', type=float, default=2.0,
                    help='seconds to keep running after the outlet is reached')
    ap.add_argument('--no-side-view', action='store_true', help='video shows only the camera view')
    ap.add_argument('--cue', default=None,
                    help='sentence telling the tracker what the tip looks like, e.g. '
                         '"the robot shines with a green LED"')
    ap.add_argument('--recue', action='append', default=[], metavar='T:SENTENCE',
                    help='a later operator sentence at T seconds')
    ap.add_argument('--occlude', default=None, metavar='T0:T1',
                    help='hide the magnet from the camera between T0 and T1 seconds')
    ap.add_argument('--wait-for-operator', action='store_true',
                    help='after losing the tip, wait for the next --recue sentence')
    ap.add_argument('--no-llm', action='store_true',
                    help='parse cues with the keyword rules instead of Claude')
    a = ap.parse_args()
    cfg = apply_overrides(load_config(a.config), a.preset, a.set)
    occ = None if a.occlude is None else tuple(float(v) for v in a.occlude.split(':'))
    recues = [(float(r.split(':', 1)[0]), r.split(':', 1)[1]) for r in a.recue]
    run(a.command, a.pose, a.seconds, a.out, cfg, linger=a.linger,
        side_view=not a.no_side_view, cue=a.cue, occlude=occ, recues=recues,
        wait_for_operator=a.wait_for_operator, use_llm=False if a.no_llm else 'auto')


if __name__ == '__main__':
    main()
