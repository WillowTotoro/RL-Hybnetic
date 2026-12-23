"""The doctor's screen: a web page to give the task, watch the robot, and answer its questions.

    MUJOCO_GL=egl python -m hybnetic_sim.doctor_screen          # then open http://localhost:8765
    python -m hybnetic_sim.doctor_screen --medium fog --seed 7

One page shows the tracking video from above, the tip camera with the detected lesions marked, the
four magnet angles, and the conversation with the robot. The loop itself is inspect_loop, unchanged.

Three parts, so that the bench can replace the first one:
* SimRobot makes a scene for inspect_loop and says what the page shows of it (`view`).
* Session runs one task after another, and carries the doctor's commands to the loop.
* serve() is the web server. It needs nothing beyond the Python standard library.

What a bench robot has to provide is listed in README.md, "The doctor's screen".
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from .colon_lesions import FINDINGS, NAMES
from .doctor import KIND_WORDS, parse_instruction, parse_reply
from .inspect_loop import InspectConfig, Inspector, Stop, score, write_log, write_report

PAGE = Path(__file__).with_name('doctor_screen.html')
PHASES = {'explore': 'Exploring', 'glance': 'Stopping to look', 'approach': 'Moving closer',
          'second look': 'Taking a second look', 'ask doctor': 'Waiting for you'}
UNDERSTOOD = {'reject': 'Not a finding. Carrying on.', 'closer': 'Moving closer for another look.',
              'further': 'Moving back for another look.', 'stop': 'Stopping.',
              'unclear': 'I did not understand that. Please answer yes, no, closer, further back or stop.'}
FOV_LENGTH = 0.030               # m, how far the camera's view is drawn on the tracking video
STOPPED = 'stopped by the doctor'


def understand(text):
    """How the robot reads a task, so that the page can show it before the start."""
    kinds = parse_instruction(text)
    named = any(re.search(rf'\b(?:{w})\b', text.lower()) for w in KIND_WORDS.values())
    return dict(kinds=[NAMES[k] for k in kinds], named=named)


def jpeg(image, quality=82):
    return cv2.imencode('.jpg', image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def marks(dets, kinds):
    return [dict(name=NAMES[d.kind], score=round(d.score, 2), u=round(d.u, 3), v=round(d.v, 3), size=round(d.size, 4))
            for d in dets if d.kind in kinds]


# ------------------------------------------------------------------ the simulated robot
class TopView:
    """The phantom from above, as the tracking camera sees it. Lesions are left out: they are what
    the doctor and the robot are looking for.

    Nothing but the robot moves, so the rest is drawn once and the robot is laid over it. That is
    several times faster than drawing the thousands of wall pieces for every picture."""

    W, H = 860, 540

    def __init__(self, scene):
        import mujoco
        self.scene, sim = scene, scene.sim
        m = sim.model
        self.renderer = mujoco.Renderer(m, self.H, self.W)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[2] = 0                      # the magnet head would block the view
        self.options.geomgroup[5] = 0
        line = sim.info['phantom'].route_line('colon')[0]
        lo, hi = line.min(0), line.max(0)
        self.centre = np.array([0.5 * (lo[0] + hi[0]), 0.0, 0.5 * (lo[2] + hi[2])])
        self.distance = 0.92 * (hi[2] - lo[2] + 0.03)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:], self.camera.distance = self.centre, self.distance
        self.robot = m.geom_bodyid != 0
        saved = m.geom_rgba.copy()
        try:
            wall = (m.geom_type == mujoco.mjtGeom.mjGEOM_BOX) & (m.geom_contype == 1)
            fold = (m.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE) & (m.geom_contype == 1)
            m.geom_rgba[wall, 3] = np.minimum(m.geom_rgba[wall, 3], 0.045)      # they overlap several deep
            m.geom_rgba[fold, 3] = 0.45
            m.geom_rgba[[g for slot in scene.lesions.slots for gs in slot.values() for g in gs], 3] = 0.0
            m.geom('backdrop').rgba[3] = 0.0               # the light sky behind it is easier on the eye
            self.back = self._draw(~self.robot)
        finally:
            m.geom_rgba[:] = saved
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = False      # from here on: robot on black

    def _draw(self, which):
        m = self.scene.sim.model
        group = m.geom_group.copy()
        m.geom_group[~which] = 5
        try:
            self.renderer.update_scene(self.scene.sim.data, camera=self.camera, scene_option=self.options)
        finally:
            m.geom_group[:] = group
        for c in self.renderer.scene.camera:               # looking down, +X up in the picture, +Z right
            c.pos[:] = self.centre + [0.0, self.distance, 0.0]
            c.forward[:], c.up[:] = (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)
        return self.renderer.render().copy()

    def picture(self):
        m = self.scene.sim.model
        shell = m.geom('tip_shell').rgba.copy()
        m.geom('tip_shell').rgba = [0.10, 0.35, 0.80, 1.0]
        try:
            robot = self._draw(self.robot)
        finally:
            m.geom('tip_shell').rgba = shell
        out = self.back.copy()
        cv2.copyTo(robot, cv2.inRange(robot, (0, 0, 0), (0, 0, 0)) ^ 255, out)
        return out

    def spot(self, p):
        """World point -> place in the picture, 0..1 from the top left."""
        c, r = self.renderer.scene.camera[0], np.asarray(p, float) - self.centre
        f = 0.5 * c.frustum_near / c.frustum_top / (self.distance - r[1])
        return [round(float(0.5 + f * r[2] * self.H / self.W), 4), round(float(0.5 - f * r[0]), 4)]

    def close(self):
        self.renderer.close()


class SimRobot:
    """The simulated colon and robot, a new one for every task."""

    simulated = True

    def __init__(self, seed=0, medium='clear', vary=True):
        from .spotter import Spotter
        self.seed, self.medium, self.vary = seed, medium, vary
        self.spotter = Spotter()
        self.scene = self.top = None

    def open(self):
        from .colon_scene import ColonScene, World
        rng = np.random.default_rng(self.seed)
        self.scene = ColonScene(World.sample(rng) if self.vary else World(), rng, medium=self.medium)
        self.top = TopView(self.scene)
        self.half_fov = math.radians(0.5 * self.scene.sim.cfg['tip_camera'].get('fovy', 100.0))
        self.seed += 1
        return self.scene

    def view(self):
        """What the page shows besides the loop's own state. Everything here is a measurement on the
        bench: the top camera's picture with the tip on it, and the magnet drives."""
        sc, sim = self.scene, self.scene.sim
        st = sim.tip_state()
        eye = sim.data.cam_xpos[sc.camera.cam_id]
        side = np.array([st.axis[2], 0.0, -st.axis[0]])
        fan = [math.cos(a) * st.axis + math.sin(a) * side for a in np.linspace(-self.half_fov, self.half_fov, 9)]
        return dict(top=self.top.picture(), tip=self.top.spot(st.position), tip_mm=(1e3 * st.position).round(1).tolist(),
                    fov=[self.top.spot(p) for p in (eye, *(eye + FOV_LENGTH * d for d in fan))],
                    magnets=np.degrees(sim.magnet_angles).tolist(), magnet_targets=np.degrees(sim.magnet_targets).tolist(),
                    depth_mm=1e3 * sc.progress(), length_mm=1e3 * sc.total, cue=sc.cue())

    def mark(self, place):
        """Where a finding is in the top picture."""
        from .colon_lesions import wall_point
        ph = self.scene.phantom
        return self.top.spot(ph.point_at('colon', place.s)[0] if place.ring else wall_point(ph, place.s, place.angle)[0])

    def close(self):
        if self.top:
            self.top.close()
        if self.scene:
            self.scene.close()
        self.scene = self.top = None


# ------------------------------------------------------------------ the link to the real magnets
class NoLink:
    """Stands in for the connection to the computer that runs the Hybnetic motor drivers. It sends
    nothing. The real one, HybneticLink in hybnetic_link.py, has the same members:

    state       'off', 'connecting', 'on' or 'failed'
    text        one sentence for the doctor
    connect(), disconnect()     return at once. Connecting shows the measured angles and moves nothing.
    in_control  True while the robot may turn the magnets. Only take_control() sets it. A stop, a lost
                link or a touch on the lab panel clears it, and nothing sets it again by itself.
    take_control(), release()
    stop()      returns at once and works in every state: send no more angles, hold the magnets
    angles()    (four measured angles in deg, magnets 1 to 4; their age in s), or None
    notify      set by Session; to be called after every change of state, text or in_control

    The page never sends angles. That is for the loop, and the loop here only drives the simulation."""

    in_control = False

    def __init__(self):
        self.state, self.text, self.notify = 'off', 'Nothing is sent to the magnets.', lambda: None

    def connect(self):
        self.state = 'failed'
        self.text = 'The link to the Hybnetic computer is not set up yet. Nothing was sent.'
        self.notify()

    def disconnect(self):
        self.state, self.text = 'off', 'Nothing is sent to the magnets.'
        self.notify()

    def take_control(self): pass
    def release(self): pass
    def stop(self): pass
    def angles(self): return None


# ------------------------------------------------------------------ the session
class Session:
    """One robot, one doctor. The loop runs in `work`; the web server's threads call the rest.

    delay and answer(...) make this the `doctor` that inspect_loop asks. While it waits for an answer,
    or is paused, the loop is not stepped, so the simulation stands still."""

    delay = 0.0

    def __init__(self, robot, out='runs/doctor', cfg=None, unwatched_after=5.0, link=None):
        self.robot, self.out, self.link = robot, Path(out), link or NoLink()
        self.link.notify = self._link_changed
        # A person may well ask for more than three looks.
        self.cfg = cfg or InspectConfig(max_questions=20)
        self.unwatched_after = unwatched_after     # s without an open page before the robot waits; None = never
        self.changed = threading.Condition()
        self.version, self.message = 0, ''
        self.task, self.reply = None, None         # waiting for the loop to take them
        self.stopping = self.paused = self.closing = False
        self.watchers, self.last_watched = 0, time.monotonic()
        self.pictures, self.picture_count = {}, 0
        self.state = dict(running=False, paused=False, unwatched=False, simulated=robot.simulated, status='Ready',
                          log=[], findings=[], question=None, saved=None, frame=None, link=self._link())

    # ---------------------------------------------------- called by the web server
    def start(self, text):
        with self.changed:
            if self.state['running'] or self.task is not None:
                return False
            self.task, self.stopping, self.paused = text.strip(), False, False
            self.changed.notify_all()
            return True

    def answer_question(self, text, number):
        """number: which question this answers, so that a late click cannot answer the next one."""
        with self.changed:
            q = self.state['question']
            if not q or q['number'] != number or self.reply is not None or not text.strip():
                return False
            self.reply = text.strip()
            self.changed.notify_all()
            return True

    def pause(self, on):
        with self.changed:
            if not self.state['running']:
                return False
            self.paused = bool(on)
            self._publish(paused=self.paused)
            return True

    def stop(self):
        self.link.stop()                           # the real magnets first, whatever else is going on
        with self.changed:
            if not self.state['running'] and self.task is None:
                return self.link.state == 'on'
            self.stopping, self.task = True, None
            self.changed.notify_all()
            return True

    def connect(self, on):
        if on == (self.link.state in ('on', 'connecting')):
            return False
        self.link.connect() if on else self.link.disconnect()
        return True

    def steer(self, on):
        """Let the robot turn the real magnets, or take that back."""
        if self.link.state != 'on':
            return False
        self.link.take_control() if on else self.link.release()
        return True

    def _link(self):
        angles = self.link.angles()
        return dict(state=self.link.state, text=self.link.text, in_control=self.link.in_control,
                    angles=angles and list(angles[0]), age=angles and angles[1])

    def _link_changed(self):
        self._publish(link=self._link())

    def watch(self, on):
        with self.changed:
            self.watchers += 1 if on else -1
            self.last_watched = time.monotonic()
            self.changed.notify_all()

    # ---------------------------------------------------- called by the loop
    def _publish(self, **changes):
        with self.changed:
            self.state.update(changes)
            self.message = json.dumps(self.state)
            self.version += 1
            self.changed.notify_all()

    def _say(self, who, text, picture=None):
        self._publish(log=self.state['log'] + [dict(who=who, text=text, picture=picture)])

    def _keep_picture(self, image):
        self.picture_count += 1                            # never reused, as browsers keep pictures by name
        name = f'{self.picture_count}.png'
        self.pictures[name] = cv2.imencode('.png', image[..., ::-1])[1].tobytes()
        return name

    def _unwatched(self):
        return (self.unwatched_after is not None and self.watchers == 0 and
                time.monotonic() - self.last_watched > self.unwatched_after)

    def _checkpoint(self):
        """Wait here while paused, or while nobody has the page open."""
        t0 = time.monotonic()
        with self.changed:
            while (self.paused or self._unwatched()) and not self.stopping:
                self._publish(unwatched=self._unwatched())
                self.changed.wait(0.5)
            if self.state['unwatched']:
                self._publish(unwatched=False)
            if self.stopping:
                raise Stop(STOPPED)
        self.waited += time.monotonic() - t0

    def answer(self, question, image, robot_kind, truth, attempt):
        # `truth` is the simulator's; the page never gets it.
        name = self._keep_picture(image)
        seen = marks(self.robot.spotter.detect(image, self.cfg.spot_score), FINDINGS)
        t0 = time.monotonic()
        with self.changed:
            self.asked += 1
            self.reply = None
            self._say('robot', question, name)
            self._publish(question=dict(number=self.asked, text=question, picture=name, seen=seen),
                          status=PHASES['ask doctor'])
            while self.reply is None and not self.stopping:
                self.changed.wait(0.5)
            text, self.reply = self.reply, None
            self._publish(question=None)
            if self.stopping:
                raise Stop(STOPPED)
        self.waited += time.monotonic() - t0
        r = parse_reply(text)
        self._say('doctor', text)
        self._say('robot', f'Recorded: {NAMES[r.kind or robot_kind]}.' if r.action == 'confirm' else UNDERSTOOD[r.action])
        return text

    def _frame(self, ins):
        """Called by the loop after every camera picture."""
        self._checkpoint()
        now, v = time.monotonic(), self.robot.view()
        if self.last is not None and ins.scene.time > self.last[1]:
            busy = max(now - self.last[0] - self.waited, 1e-3)
            pace = (ins.scene.time - self.last[1]) / busy
            self.pace = pace if self.pace is None else 0.9 * self.pace + 0.1 * pace
        self.last, self.waited = (now, ins.scene.time), 0.0
        if not self.trail or math.dist(self.trail[-1], v['tip']) > 0.015:
            self.trail = (self.trail + [v['tip']])[-400:]
        if ins.phase == 'approach' and ins.caption != self.said:       # it may go to one place several times
            self.said = ins.caption
            self._say('robot', ins.caption)
        frame = {k: x for k, x in v.items() if k != 'top'}
        frame.update(top=base64.b64encode(jpeg(v['top'])).decode(), trail=self.trail,
                     eye=base64.b64encode(jpeg(ins.image, 92)).decode(),
                     seen=marks(ins.dets, ins.kinds),
                     time=round(ins.scene.time, 1), pace=self.pace and round(self.pace, 2))
        self._publish(frame=frame, status=PHASES.get(ins.phase, ins.phase), findings=self._findings(ins))

    def _findings(self, ins):
        shown = [f for f in ins.findings if f.dialogue]
        for f in shown:
            if id(f) not in self.shown:
                self.shown[id(f)] = self._keep_picture(f.picture)
        return [dict(number=i, name=NAMES[f.kind or f.robot_kind], where=f.place.describe(), status=f.status,
                     picture=self.shown[id(f)], mark=self.robot.mark(f.place)) for i, f in enumerate(shown, 1)]

    def _run(self, task):
        self.asked, self.waited, self.pace, self.last = 0, 0.0, None, None
        self.trail, self.said, self.shown, self.pictures = [], '', {}, {}
        self._publish(running=True, paused=False, status='Getting ready', findings=[], question=None, saved=None, frame=None,
                      log=[dict(who='doctor', text=task or 'Look for everything.', picture=None)])
        status = 'Ended early'
        try:
            looking = ', '.join(understand(task)['kinds'])
            ins = Inspector(self.robot.open(), self.robot.spotter, self, self.cfg, task, self._frame)
            self._say('robot', f'I will look for: {looking}.')
            ins.run()
            out = self.out / time.strftime('%Y-%m-%d_%H%M%S')
            if ins.log:
                write_report(ins, out, score(ins))
                write_log(ins, out)
            findings = self._findings(ins)
            n = sum(f['status'] == 'confirmed' for f in findings)
            self._say('robot', f'{ins.outcome[0].upper()}{ins.outcome[1:]}. {n or "No"} finding{"" if n == 1 else "s"} confirmed.')
            status = {'reached the end': 'Finished', STOPPED: 'Stopped'}.get(ins.outcome, status)
            self._publish(findings=findings, saved=str(out) if ins.log else None)
        except Exception as e:                             # tell the doctor, then the terminal
            self._say('robot', f'The run ended with an error: {e}')
            raise
        finally:
            self.robot.close()
            self._publish(running=False, paused=False, unwatched=False, question=None, status=status)

    def work(self, once=False):
        """Run the tasks as they come. Call it from the main thread, where every system can draw."""
        import traceback
        self._publish()
        while not self.closing:
            with self.changed:
                while self.task is None and not self.closing:
                    self.changed.wait(0.5)
                if self.closing:
                    return
                task, self.task = self.task, None
                self.state['running'] = True
            try:
                self._run(task)
            except Exception:
                traceback.print_exc()
            if once:
                return


# ------------------------------------------------------------------ the web server
def serve(session, host='127.0.0.1', port=8765):
    """Start serving in the background. Returns the server; its port is server.server_port."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, kind='application/json', code=200):
            body = body if isinstance(body, bytes) else body.encode()
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/':
                self._send(PAGE.read_bytes(), 'text/html; charset=utf-8')
            elif self.path == '/live':
                self._live()
            elif self.path.split('?')[0].startswith('/picture/'):
                body = session.pictures.get(self.path.split('?')[0].rsplit('/', 1)[1])
                self._send(body or b'', 'image/png', 200 if body else 404)
            else:
                self._send('{}', code=404)

        def _live(self):
            """Every change as a server-sent event. A slow page skips to the newest."""
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            session.watch(True)
            seen = -1
            try:
                while not session.closing:
                    with session.changed:
                        if session.version == seen:
                            session.changed.wait(0.2 if session.link.state == 'on' else 2.0)
                        new, seen = session.version != seen, session.version
                        message = session.message
                    # The empty line shows whether the page is still there.
                    self.wfile.write(f'data: {message}\n\n'.encode() if new else b':\n\n')
                    if session.link.state == 'on':         # the measured angles keep changing, and ageing
                        self.wfile.write(f'event: link\ndata: {json.dumps(session._link())}\n\n'.encode())
                    self.wfile.flush()
            except OSError:
                pass
            finally:
                session.watch(False)
            self.close_connection = True

        def do_POST(self):
            # Browsers only send this type across sites after asking, and nobody answers that request.
            # So another web page cannot command the robot.
            if self.headers.get('Content-Type') != 'application/json':
                return self._send('{}', code=415)
            try:
                body = json.loads(self.rfile.read(min(int(self.headers.get('Content-Length', 0)), 10_000)) or '{}')
                text = str(body.get('text', ''))
                do = {'/task': lambda: session.start(text), '/understand': lambda: understand(text),
                      '/answer': lambda: session.answer_question(text, body.get('number')),
                      '/pause': lambda: session.pause(body.get('on')), '/stop': session.stop,
                      '/steer': lambda: session.steer(bool(body.get('on'))),
                      '/connect': lambda: session.connect(bool(body.get('on')))}[self.path]
            except KeyError:
                return self._send('{}', code=404)
            except (ValueError, AttributeError):
                return self._send('{}', code=400)
            done = do()
            self._send(json.dumps(done if isinstance(done, dict) else dict(ok=done)), code=200 if done else 409)

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--host', default='127.0.0.1',
                    help='0.0.0.0 lets a tablet on the same network open the page; anyone there can then command the robot')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--out', default='runs/doctor', help='reports go here, one folder per task')
    ap.add_argument('--seed', type=int, default=0, help='the first simulated case; each task takes the next one')
    ap.add_argument('--medium', default='clear', choices=('clear', 'haze', 'fog', 'mix'), help='what the fluid looks like')
    ap.add_argument('--nominal', action='store_true', help='nominal friction, string and fluid, no variation')
    ap.add_argument('--hybnetic', action='store_true',
                    help='"Connect to Hybnetic" opens the real link (hybnetic_link.py, needs ROS 2)')
    a = ap.parse_args()
    link = None
    if a.hybnetic:
        from .hybnetic_link import HybneticLink
        link = HybneticLink()
    session = Session(SimRobot(a.seed, a.medium, not a.nominal), a.out, link=link)
    server = serve(session, a.host, a.port)
    print(f'Open http://localhost:{server.server_port} in a browser. Ctrl+C ends it.', flush=True)
    try:
        session.work()
    except KeyboardInterrupt:
        session.closing = True
        if session.link.state == 'on':
            session.link.disconnect()              # it stops the magnets first, and needs a moment for that
            time.sleep(1.0)
        server.shutdown()


if __name__ == '__main__':
    main()
