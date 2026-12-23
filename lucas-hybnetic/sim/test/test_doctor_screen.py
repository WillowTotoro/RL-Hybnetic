"""The doctor's screen without a simulator: a toy scene, the real loop, and real web requests."""
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hybnetic_sim.doctor import parse_reply  # noqa: E402
from hybnetic_sim.doctor_screen import PAGE, NoLink, Session, serve, understand  # noqa: E402
from hybnetic_sim.inspect_loop import InspectConfig  # noqa: E402
from test_inspect import ToyScene  # noqa: E402


class Scene(ToyScene):
    total = 0.25

    def __init__(self, items):
        super().__init__(items)
        for o in self.lesions.items:
            o.update(angle=0.0, size=0.003)                # the log wants them

    def settings(self): return {}


class ToyRobot:
    simulated = True

    def __init__(self, items, slow=0.0):
        self.items, self.slow, self.closed = items, slow, 0

    def open(self):
        self.scene = self.spotter = Scene(self.items)
        return self.scene

    def view(self):
        time.sleep(self.slow)
        return dict(top=np.zeros((8, 8, 3), np.uint8), tip=[self.scene.s, 0.5], depth_mm=1e3 * self.scene.s)

    def mark(self, place): return [place.s, 0.5]
    def close(self): self.closed += 1


class Page:
    """What the browser does: listens to /live and posts commands."""

    def __init__(self, session, listen=True):
        self.session, self.server = session, serve(session, port=0)
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.loop = threading.Thread(target=session.work, daemon=True)
        self.loop.start()
        self.state, self.stream = {}, None
        if listen:
            self.stream = urllib.request.urlopen(self.url + '/live', timeout=20)
            threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        try:
            for line in self.stream:
                new = json.loads(line[6:]) if line.startswith(b'data: {') else {}
                if 'status' in new:                        # not the small updates of the link
                    self.state = new
        except (OSError, ValueError, AttributeError):
            pass

    def post(self, path, kind='application/json', **body):
        r = urllib.request.Request(self.url + path, json.dumps(body).encode(), {'Content-Type': kind})
        try:
            return urllib.request.urlopen(r, timeout=5).status
        except urllib.error.HTTPError as e:
            return e.code

    def until(self, test, seconds=15):
        end = time.time() + seconds
        while time.time() < end:
            if self.state and test(self.state):
                return self.state
            time.sleep(0.005)
        raise AssertionError(f'never happened; last status {self.state.get("status")}')

    def close(self):
        self.session.stop()
        self.session.closing = True
        self.loop.join(5)
        self.server.shutdown()


@pytest.fixture
def page(tmp_path):
    pages = []

    def make(items, slow=0.0, listen=True, **kw):
        pages.append(Page(Session(ToyRobot(items, slow), tmp_path, **kw), listen))
        return pages[-1]
    yield make
    for p in pages:
        p.close()


def ask(s): return s['question']


def test_whole_run(page):
    p = page([('bump', 0.06), ('rough', 0.15)])
    assert p.post('/task', text='look for polyps and ulcers') == 200
    q = p.until(ask)['question']
    assert 'raised bump' in q['text']
    picture = urllib.request.urlopen(f"{p.url}/picture/{q['picture']}").read()
    assert picture.startswith(b'\x89PNG')
    assert p.post('/answer', text='Yes, record it.', number=q['number']) == 200
    q = p.until(lambda s: ask(s) and ask(s)['number'] == 2)['question']
    assert p.post('/answer', text='No, carry on.', number=q['number']) == 200
    s = p.until(lambda s: s['saved'] and not s['running'])
    assert [f['status'] for f in s['findings']] == ['confirmed', 'rejected']
    assert s['status'] == 'Finished' and 'Recorded: raised bump.' in [m['text'] for m in s['log']]
    assert 'raised bump' in (Path(s['saved']) / 'report.md').read_text()
    assert p.session.robot.closed == 1
    assert p.post('/task', text='') == 200                 # and again
    p.until(lambda s: s['running'] and ask(s))


def test_the_page_never_gets_the_truth(page):
    p = page([('bump', 0.06)])
    p.post('/task')
    assert 'truth' not in json.dumps(p.until(ask))


def test_stop_while_driving_and_while_asking(page):
    p = page([('bump', 0.10)], slow=0.01)
    p.post('/task')
    p.until(lambda s: s['frame'])
    assert p.post('/stop') == 200
    assert p.until(lambda s: not s['running'] and s['saved'])['status'] == 'Stopped'
    assert p.session.robot.scene.s < 0.10
    p.session.robot.slow = 0.0
    p.post('/task')
    p.until(ask)
    p.post('/stop')
    s = p.until(lambda s: not s['running'] and s['saved'])
    assert s['status'] == 'Stopped' and s['question'] is None


def test_pause_holds_the_robot(page):
    p = page([], slow=0.01)
    p.post('/task')
    p.until(lambda s: s['frame'])
    p.post('/pause', on=True)
    time.sleep(0.1)
    at = p.session.robot.scene.s
    time.sleep(0.3)
    assert p.session.robot.scene.s == at and p.state['paused']
    p.post('/pause', on=False)
    p.until(lambda s: s['frame']['depth_mm'] > 1e3 * at)


def test_waits_when_nobody_is_watching(page):
    p = page([], slow=0.01, listen=False, unwatched_after=0.2)
    p.post('/task')
    time.sleep(0.6)
    at = p.session.robot.scene.s
    time.sleep(0.3)
    assert p.session.robot.scene.s == at < 0.25
    p.post('/stop')


def test_late_answer_and_foreign_pages_are_refused(page):
    p = page([('bump', 0.06)])
    assert p.post('/answer', text='yes', number=1) == 409 and p.post('/stop') == 409
    assert p.post('/task', kind='text/plain') == 415
    p.post('/task')
    n = p.until(ask)['question']['number']
    assert p.post('/task') == 409
    assert p.post('/answer', text='yes', number=n - 1) == 409
    assert p.post('/answer', text='hmm', number=n) == 200   # not understood: it asks again
    p.until(lambda s: ask(s) and ask(s)['number'] == n + 1)


def test_connect_button_without_a_link(page):
    p = page([])
    assert p.until(lambda s: 'link' in s)['link']['state'] == 'off'
    assert p.post('/connect', on=False) == 409             # nothing to disconnect
    assert p.post('/steer', on=True) == 409
    assert p.post('/connect', on=True) == 200
    assert 'not set up yet' in p.until(lambda s: s['link']['state'] == 'failed')['link']['text']


def test_a_link_reports_its_state(page):
    class Link(NoLink):
        def connect(self):
            self.state, self.text = 'on', 'Motors off.'
            self.notify()

        def take_control(self):
            self.in_control = True
            self.notify()

        def stop(self):
            self.in_control = False
            self.notify()

        def angles(self): return [1.0, 2.0, 3.0, 4.0], 0.7
    p = page([], link=Link())
    p.post('/connect', on=True)
    s = p.until(lambda s: s['link']['state'] == 'on')
    assert s['link'] == dict(state='on', text='Motors off.', in_control=False, angles=[1.0, 2.0, 3.0, 4.0], age=0.7)
    assert p.post('/steer', on=True) == 200
    p.until(lambda s: s['link']['in_control'])
    assert p.post('/stop') == 200                          # also when no task is running
    p.until(lambda s: not s['link']['in_control'])
    p.post('/connect', on=False)
    p.until(lambda s: s['link']['state'] == 'off')


def test_task_preview():
    assert understand('look for polyps') == dict(kinds=['raised bump'], named=True)
    assert understand('check for bleeding') == dict(kinds=['raised bump', 'rough patch', 'narrowing'], named=False)


def test_buttons_mean_what_they_say():
    import re
    said = re.findall(r'data-say="([^"]+)"', PAGE.read_text())
    assert [parse_reply(t).action for t in said] == ['confirm', 'reject', 'closer', 'further']
    for name, kind in (('raised bump', 'bump'), ('rough patch', 'rough'), ('narrowing', 'narrowing')):
        r = parse_reply(f'It is a {name}.')
        assert (r.action, r.kind) == ('confirm', kind)
