#!/usr/bin/env python3
"""
coil_canopen_node — ROS2 node for the AMC DigiFlex coil driver (CANopen node 6).

Topics
  Subscribe:  /hybnetic/magnetic_inputs       (MagneticInputs)  commanded coil_current field
  Publish:    /hybnetic/actual_coil_current   (Float64, 20 Hz)  measured current in amperes

Services
  ~/enable    (std_srvs/Trigger)  perform CiA 402 enable sequence → Operation Enabled at 0 A
  ~/disable   (std_srvs/Trigger)  write 0 A then go to Switch On Disabled

Parameters
  channel     string  default "can0"    socketcan interface name
  node_id     int     default 6         CANopen node ID of the drive
  rated_amps  double  default 60.0      drive peak current KP in amperes
  max_amps    double  default 5.0       software safety cap (hardware limit set in DriveWare)

The drive starts in Switch On Disabled (0 A output).
Call ~/enable before sending current commands.
Faults are detected automatically and disable the drive.
"""

import threading
import time

import can
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from std_srvs.srv import Trigger

from hybnetic_interfaces.msg import MagneticInputs


# ── CiA 402 controlword constants ─────────────────────────────────────────────
CW_DISABLE     = 0x0000  # → Switch On Disabled (safe idle)
CW_FAULT_RESET = 0x0080  # rising edge clears fault
CW_SHUTDOWN    = 0x0006  # → Ready to Switch On
CW_SWITCH_ON   = 0x0007  # → Switched On
CW_ENABLE_OP   = 0x000F  # → Operation Enabled
MODE_CURRENT   = 4       # Profile Current Mode


class CoilCanopenNode(Node):

    def __init__(self):
        super().__init__('coil_canopen')

        # ── Parameters ────────────────────────────────────────────────────────
        self.declare_parameter('channel',    'can0')
        self.declare_parameter('node_id',    6)
        self.declare_parameter('rated_amps', 60.0)
        self.declare_parameter('max_amps',   10.0)

        self._channel    = self.get_parameter('channel').value
        self._node_id    = self.get_parameter('node_id').value
        self._rated_amps = self.get_parameter('rated_amps').value
        self._max_amps   = self.get_parameter('max_amps').value

        # ── State (read/written by both ROS thread and CAN thread) ────────────
        # Python's GIL makes single-assignment operations atomic enough for these.
        # _bus_lock guards all CAN bus I/O so threads don't interleave frames.
        self._enabled    = False
        self._target_dc2 = 0          # current command in DC2 units (sent to 0x6071)
        self._bus_lock   = threading.Lock()

        # ── Open CAN bus ──────────────────────────────────────────────────────
        try:
            self._bus = can.interface.Bus(
                channel=self._channel, bustype='socketcan', bitrate=500000)
            self.get_logger().info(
                f'Opened {self._channel}  node_id={self._node_id}  '
                f'rated={self._rated_amps:.0f} A  max={self._max_amps:.1f} A')
        except Exception as exc:
            self.get_logger().fatal(f'Cannot open CAN bus: {exc}')
            raise

        # ── ROS subscriptions / publishers / services ─────────────────────────
        self._sub_cmd = self.create_subscription(
            MagneticInputs, '/hybnetic/magnetic_inputs',
            self._on_magnetic_inputs, 10)

        self._pub_actual = self.create_publisher(
            Float64, '/hybnetic/actual_coil_current', 10)

        self._srv_enable = self.create_service(
            Trigger, '~/enable', self._on_enable_service)
        self._srv_disable = self.create_service(
            Trigger, '~/disable', self._on_disable_service)

        # ── Background CAN thread ─────────────────────────────────────────────
        # The thread writes the target current and reads the actual current at
        # 20 Hz so SDO traffic doesn't block the ROS executor.
        self._running = True
        self._can_thread = threading.Thread(
            target=self._can_loop, daemon=True, name='coil_can')
        self._can_thread.start()

        self.get_logger().info('Coil driver ready — call ~/enable to start')

    # ── Current unit conversions ──────────────────────────────────────────────

    def _amps_to_dc2(self, amps: float) -> int:
        """Amperes → DC2 integer for writing to 0x6071 (Target Current).
        DC2 scale: 32768 = rated_amps (2^15 = KP)."""
        return round(amps * 32768 / self._rated_amps)

    def _dc1_to_amps(self, dc1: int) -> float:
        """DC1 integer from 0x6077 (Actual Current) → amperes.
        DC1 scale: 8192 = rated_amps (2^13 = KP).
        Reinterpret as signed int16: drive sometimes sends 4-byte response
        with zero-padded MSBs which makes the value appear unsigned."""
        dc1 = dc1 & 0xFFFF
        if dc1 >= 0x8000:
            dc1 -= 0x10000
        return dc1 * self._rated_amps / 8192

    # ── Low-level SDO helpers (must be called with _bus_lock held) ───────────

    def _sdo_read(self, idx: int, sub: int, signed: bool = False,
                  timeout: float = 1.0) -> int:
        nid = self._node_id
        self._bus.send(can.Message(
            arbitration_id=0x600 + nid,
            data=bytes([0x40, idx & 0xFF, (idx >> 8) & 0xFF, sub, 0, 0, 0, 0]),
            is_extended_id=False,
        ))
        deadline = time.time() + timeout
        while time.time() < deadline:
            msg = self._bus.recv(timeout=deadline - time.time())
            if msg is None:
                break
            if msg.arbitration_id != 0x580 + nid or len(msg.data) < 8:
                continue
            if (msg.data[1] != (idx & 0xFF) or
                    msg.data[2] != ((idx >> 8) & 0xFF) or
                    msg.data[3] != sub):
                continue
            if msg.data[0] == 0x80:
                abort = int.from_bytes(msg.data[4:8], 'little')
                raise RuntimeError(
                    f'SDO abort 0x{abort:08X} reading 0x{idx:04X}:{sub:02X}')
            # Decode actual data size from response command byte (CiA 301)
            n = (msg.data[0] >> 2) & 0x03
            sz = 4 - n
            return int.from_bytes(msg.data[4:4 + sz], 'little', signed=signed)
        raise TimeoutError(f'SDO timeout reading 0x{idx:04X}:{sub:02X}')

    def _sdo_write(self, idx: int, sub: int, value: int,
                   size_bytes: int, signed: bool = False,
                   timeout: float = 1.0):
        nid = self._node_id
        cs  = {1: 0x2F, 2: 0x2B, 4: 0x23}[size_bytes]
        data = int(value).to_bytes(size_bytes, 'little', signed=signed)
        self._bus.send(can.Message(
            arbitration_id=0x600 + nid,
            data=bytes([cs, idx & 0xFF, (idx >> 8) & 0xFF, sub])
                 + data + b'\x00' * (4 - size_bytes),
            is_extended_id=False,
        ))
        deadline = time.time() + timeout
        while time.time() < deadline:
            rsp = self._bus.recv(timeout=deadline - time.time())
            if rsp is None:
                break
            if rsp.arbitration_id != 0x580 + nid or len(rsp.data) < 8:
                continue
            if (rsp.data[1] != (idx & 0xFF) or
                    rsp.data[2] != ((idx >> 8) & 0xFF) or
                    rsp.data[3] != sub):
                continue
            if rsp.data[0] == 0x80:
                abort = int.from_bytes(rsp.data[4:8], 'little')
                raise RuntimeError(
                    f'SDO abort 0x{abort:08X} writing 0x{idx:04X}:{sub:02X}')
            return
        raise TimeoutError(f'SDO timeout writing 0x{idx:04X}:{sub:02X}')

    # ── CiA 402 state machine helpers (must be called with _bus_lock held) ───

    def _wait_state(self, mask: int, expected: int, name: str,
                    timeout: float = 3.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            sw = self._sdo_read(0x6041, 0)
            if (sw & mask) == expected:
                return sw
            time.sleep(0.05)
        raise TimeoutError(f'Timeout waiting for CiA 402 state: {name}')

    def _enable_sequence(self):
        """Full CiA 402 enable sequence. Must be called with _bus_lock held."""
        sw = self._sdo_read(0x6041, 0)

        # Clear fault if present
        if sw & 0x0008:
            self._sdo_write(0x6040, 0, CW_FAULT_RESET, 2)
            time.sleep(0.1)
            self._sdo_write(0x6040, 0, CW_DISABLE, 2)
            time.sleep(0.1)
            sw = self._sdo_read(0x6041, 0)

        # From any non-disabled state, go back to Switch On Disabled first.
        # Route via CW_SHUTDOWN to keep Quick Stop bit HIGH; jumping straight
        # to CW_DISABLE would trigger Quick Stop and a current transient.
        if (sw & 0x004F) != 0x0040:
            self._sdo_write(0x6040, 0, CW_SHUTDOWN, 2)
            self._wait_state(0x006F, 0x0021, 'Ready to Switch On')
            self._sdo_write(0x6040, 0, CW_DISABLE, 2)
            self._wait_state(0x004F, 0x0040, 'Switch On Disabled')

        # Set current mode and 0 A target before enabling
        # (0x6060 can only be written in Switch On Disabled)
        self._sdo_write(0x6060, 0, MODE_CURRENT, 1)
        self._sdo_write(0x6071, 0, 0, 2, signed=True)
        time.sleep(0.05)

        # Three-step enable sequence
        self._sdo_write(0x6040, 0, CW_SHUTDOWN,  2)
        self._wait_state(0x006F, 0x0021, 'Ready to Switch On')

        self._sdo_write(0x6040, 0, CW_SWITCH_ON, 2)
        self._wait_state(0x006F, 0x0023, 'Switched On')

        self._sdo_write(0x6040, 0, CW_ENABLE_OP, 2)
        self._wait_state(0x006F, 0x0027, 'Operation Enabled')

    def _safe_disable(self):
        """Write 0 A then disable gracefully. Must be called with _bus_lock held.

        Routes through CW_SHUTDOWN (Quick Stop bit stays HIGH) before writing
        CW_DISABLE so the drive never triggers Quick Stop action.  Jumping
        directly to CW_DISABLE from Operation Enabled sets the Quick Stop bit
        to 0, which causes a sudden current cut, L·dI/dt voltage transient,
        and CAN bus errors.
        """
        try:
            self._sdo_write(0x6071, 0, 0, 2, signed=True)
        except Exception:
            pass
        try:
            sw = self._sdo_read(0x6041, 0)
            if (sw & 0x004F) == 0x0040:
                return  # already Switch On Disabled — nothing to do
            # From any active state go to Ready to Switch On first.
            # CW_SHUTDOWN keeps Quick Stop = 1, so no transient is generated.
            self._sdo_write(0x6040, 0, CW_SHUTDOWN, 2)
            self._wait_state(0x006F, 0x0021, 'Ready to Switch On', timeout=2.0)
            # Now safe to disable: drive is not driving current
            self._sdo_write(0x6040, 0, CW_DISABLE, 2)
        except Exception:
            pass

    # ── Service callbacks ─────────────────────────────────────────────────────

    def _on_enable_service(self, _request, response):
        try:
            with self._bus_lock:
                self._enable_sequence()
            self._enabled = True
            self.get_logger().info('Coil enabled — following /hybnetic/magnetic_inputs')
            response.success = True
            response.message = 'Coil enabled at 0 A'
        except Exception as exc:
            self.get_logger().error(f'Enable failed: {exc}')
            response.success = False
            response.message = str(exc)
        return response

    def _on_disable_service(self, _request, response):
        self._enabled = False
        self._target_dc2 = 0
        with self._bus_lock:
            self._safe_disable()
        self.get_logger().info('Coil disabled')
        response.success = True
        response.message = 'Coil disabled, output 0 A'
        return response

    # ── Subscription callback ─────────────────────────────────────────────────

    def _on_magnetic_inputs(self, msg: MagneticInputs):
        """Store the commanded coil current (converted to DC2)."""
        if not self._enabled:
            return
        amps = float(msg.coil_current)
        # Software safety cap — hardware limit is set in DriveWare
        amps = max(-self._max_amps, min(self._max_amps, amps))
        self._target_dc2 = self._amps_to_dc2(amps)

    # ── Background CAN loop ───────────────────────────────────────────────────

    def _can_loop(self):
        """20 Hz: write target current, read actual, detect faults."""
        cycle = 0
        while self._running:
            try:
                if self._enabled:
                    with self._bus_lock:
                        # Write commanded current to drive
                        self._sdo_write(0x6071, 0, self._target_dc2, 2, signed=True)

                        # Read actual current and publish
                        actual_dc1  = self._sdo_read(0x6077, 0, signed=True)
                        actual_amps = self._dc1_to_amps(actual_dc1)
                        out = Float64()
                        out.data = actual_amps
                        self._pub_actual.publish(out)

                        # Monitor for faults — every 5th cycle (4 Hz) is enough;
                        # polling every cycle trebles SDO traffic without benefit.
                        if cycle % 5 == 0:
                            sw = self._sdo_read(0x6041, 0)
                            if sw & 0x0008:
                                self.get_logger().error(
                                    'Coil drive fault detected — disabling automatically')
                                self._enabled    = False
                                self._target_dc2 = 0
                                self._safe_disable()

            except Exception as exc:
                self.get_logger().warn(f'CAN loop error: {exc}', throttle_duration_sec=2.0)

            cycle += 1
            time.sleep(0.05)   # 20 Hz

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def destroy_node(self):
        self._running = False
        self._enabled = False
        self._target_dc2 = 0

        # Join the CAN thread so it can't try to use the bus after we close it.
        if hasattr(self, '_can_thread'):
            self._can_thread.join(timeout=1.0)

        with self._bus_lock:
            # NMT Pre-Operational broadcast first — single frame, no SDO handshake,
            # can't be interrupted mid-protocol.  Stops all PDO traffic immediately
            # and puts the drive in a known safe state before the SDO disable.
            try:
                self._bus.send(can.Message(
                    arbitration_id=0x000,
                    data=bytes([0x80, 0x00]),
                    is_extended_id=False,
                ))
                time.sleep(0.05)
            except Exception:
                pass
            self._safe_disable()

        try:
            self._bus.shutdown()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CoilCanopenNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass   # bringup Shutdown() may have already called this


if __name__ == '__main__':
    main()
