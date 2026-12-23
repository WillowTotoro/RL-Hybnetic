"""The Hybnetic computer without the hardware: its real motor program and bridge, on pretend drives.

    source /opt/ros/jazzy/setup.bash; pip install python-can
    python test/pretend_hybnetic.py [--off] [--mode rotating]

Only the CAN bus is replaced, by four drives that answer the few messages el6_canopen_node sends. So this
shows what the real program does with a command, a lost command, a halt or an emergency stop, but not
how the real drives, gears and magnets behave. --off is the motors-off case (hardware:=false): the
command topic of the simulated drives, which follow at once.
"""
import argparse
import os
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / 'src'


class Drives:
    """A CAN bus with four EL6 drives in velocity mode: they ramp to the speed they are told."""

    PPR = 640_000                                          # pulses per motor turn

    def __init__(self, *_, **__):
        import can
        self.can, self.lock, self.closed = can, threading.Lock(), False
        self.out = queue.Queue(1000)
        self.d = {n: {0x608F: self.PPR, 0x6092: self.PPR, 0x60FF: 0, 'cw': 0, 'v': 0.0, 'x': 0.0} for n in (2, 3, 4, 5)}
        threading.Thread(target=self._turn, daemon=True).start()

    def _put(self, cob, data):
        try:
            self.out.put_nowait(self.can.Message(arbitration_id=cob, data=data, is_extended_id=False))
        except queue.Full:
            pass

    @staticmethod
    def _on(d):
        return d['cw'] & 0x0F == 0x0F

    def _turn(self):
        last, dt = time.monotonic(), 0.01
        while not self.closed:
            time.sleep(dt)
            now = time.monotonic()
            with self.lock:
                for n, d in self.d.items():
                    want = d[0x60FF] if self._on(d) else 0
                    most = d.get(0x6083, 0) * (now - last)
                    d['v'] += max(-most, min(most, want - d['v']))
                    d['x'] += d['v'] * (now - last)
                    status = (0x0027 if self._on(d) else 0x0040).to_bytes(2, 'little')
                    self._put(0x280 + n, status + int(d['v']).to_bytes(4, 'little', signed=True) + b'\0\0')
                    self._put(0x380 + n, int(d['x']).to_bytes(4, 'little', signed=True))
            last = now

    def send(self, m, timeout=None):
        n, b = m.arbitration_id - 0x600, bytes(m.data)
        if n not in self.d:
            return
        index = b[1] | b[2] << 8
        with self.lock:
            d = self.d[n]
            if b[0] == 0x40:
                value = {0x6041: 0x27 if self._on(d) else 0x40, 0x6064: int(d['x'])}.get(index, d.get(index, 0))
                self._put(0x580 + n, bytes([0x43]) + b[1:4] + int(value).to_bytes(4, 'little', signed=True))
            else:
                value = int.from_bytes(b[4:8], 'little', signed=index == 0x60FF)
                d['cw' if index == 0x6040 else index] = value

    def recv(self, timeout=None):
        try:
            return self.out.get(timeout=timeout)
        except queue.Empty:
            return None

    def shutdown(self):
        self.closed = True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--off', action='store_true', help='simulated drives, no motor program')
    ap.add_argument('--mode', default='off', help='what the controller on that computer is doing')
    a = ap.parse_args()
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray
    if a.off:
        rclpy.init(args=[])
        node = Node('controller_manager')
        names = [f'joint_{i}' for i in range(1, 7)] + [f'magnet_{i}_joint' for i in range(1, 5)]
        at = [0.0] * 10
        pub = node.create_publisher(JointState, '/joint_states', 10)

        def command(msg):
            at[:] = msg.data[:10]
        node.create_subscription(Float64MultiArray, '/arm_controller/commands', command, 10)
        node.create_timer(0.01, lambda: pub.publish(JointState(name=names, position=list(at))))
        nodes = [node]
    else:
        # The program keeps its zeros and gains in the home folder. Use the repository's copy, not this user's.
        prefs = Path(tempfile.mkdtemp()) / '.config/hybnetic/el6_prefs.json'
        prefs.parent.mkdir(parents=True)
        prefs.write_text((SRC / 'hardware_control/config/el6_prefs.json').read_text())
        os.environ['HOME'] = str(prefs.parents[2])
        sys.path.insert(0, str(SRC / 'hardware_control'))
        from hardware_control import can_runtime
        from hardware_control.el6_canopen_node import EL6CanopenNode
        from hardware_control.hardware_bridge import HardwareBridge
        can_runtime.can.interface.Bus = Drives
        # As bringup.launch.py starts it: name, dir_signs, ensure_pdo_mapping
        rclpy.init(args=['--ros-args', '-r', 'el6_canopen_node:__node:=el6_canopen',
                         '-p', 'el6_canopen:dir_signs:=[1, 1, -1, -1]', '-p', 'el6_canopen:ensure_pdo_mapping:=false'])
        controller = Node('control_mode')
        controller.declare_parameter('mode', a.mode)
        nodes = [EL6CanopenNode(), HardwareBridge(), controller]
    ex = SingleThreadedExecutor()
    for n in nodes:
        ex.add_node(n)
    print('READY', flush=True)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
