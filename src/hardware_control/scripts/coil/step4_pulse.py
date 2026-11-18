#!/usr/bin/env python3
"""
Step 4 — First controlled current pulse on the coil driver.

Background — how CAN SDO communication works:
  Every command we send is an SDO (Service Data Object) message.
  We send a request on CAN ID 0x606 (= 0x600 + node_id 6).
  The drive answers on CAN ID 0x586 (= 0x580 + node_id 6).
  Each request asks to read or write a specific "object" in the drive's
  internal object dictionary.  Objects are identified by a 16-bit index
  and an 8-bit sub-index, e.g. 0x6040:00 is the Controlword.

Background — CiA 402 state machine:
  The drive follows a standard state machine defined by CiA 402.
  You move between states by writing specific values to the Controlword (0x6040).
  You read the current state from the Statusword (0x6041).

  States we care about:
    Switch On Disabled  → safe idle, no power to output stage
    Ready to Switch On  → power stage armed
    Switched On         → waiting for enable command
    Operation Enabled   → actively outputting current

  Transition sequence (the "enable sequence"):
    write Controlword 0x0006  →  Switch On Disabled → Ready to Switch On
    write Controlword 0x0007  →  Ready to Switch On  → Switched On
    write Controlword 0x000F  →  Switched On         → Operation Enabled

  To go back to safe idle from any state:
    write Controlword 0x0000  →  → Switch On Disabled (disable voltage)

Background — current units:
  The drive uses "permille of rated peak current" for all current values.
  This drive (C060A400) has a rated peak current of 40 A.
  So: 1000 permille = 100% = 40 A
       500 permille =  50% = 20 A
        25 permille =   2.5% =  1 A

Usage:
  python3 step4_pulse.py [current_permille]   (default: 25 = 1 A)
"""

import can
import sys
import signal
import time


# ─────────────────────────────────────────────────────────────────────────────
# Configuration — edit these if needed
# ─────────────────────────────────────────────────────────────────────────────

CHANNEL          = "can0"       # Linux socketcan interface name
BITRATE          = 500000       # CAN bus speed in bit/s (must match all nodes on the bus)
NODE_ID          = 6            # CANopen node ID of the coil driver
RATED_AMPS       = 60.0         # Drive peak current rating in amperes
HOLD_SECONDS     = 10.0          # How long to hold the commanded current

# Software-only safety cap in real amperes.
# The script will refuse to command more than this.
# Hardware limits are set separately in DriveWare — we don't touch those here.
MAX_AMPS         = 2.0          # maximum current this script will command


# ─────────────────────────────────────────────────────────────────────────────
# CiA 402 object addresses (index, sub-index)
# ─────────────────────────────────────────────────────────────────────────────

OBJ_CONTROLWORD    = (0x6040, 0)  # write: commands state transitions
OBJ_STATUSWORD     = (0x6041, 0)  # read:  current drive state
OBJ_MODE_SET       = (0x6060, 0)  # write: desired operating mode
OBJ_TARGET_CURRENT = (0x6071, 0)  # write: commanded current in DC2 units (Integer16)
OBJ_ACTUAL_CURRENT = (0x6077, 0)  # read:  measured current in DC2 units (Integer16)

# CiA 402 Controlword values for state transitions
CW_DISABLE        = 0x0000  # → Switch On Disabled (safe idle)
CW_FAULT_RESET    = 0x0080  # clears a fault (then write CW_DISABLE to complete)
CW_SHUTDOWN       = 0x0006  # → Ready to Switch On
CW_SWITCH_ON      = 0x0007  # → Switched On
CW_ENABLE         = 0x000F  # → Operation Enabled

# CiA 402 operating modes
MODE_CURRENT      = 4       # Profile Current Mode (controls coil current directly)


# ─────────────────────────────────────────────────────────────────────────────
# Current unit conversions
#
# The drive uses TWO different fixed-point scales for current:
#
#   DC2 — used by 0x6071 (Target Current, what we command):
#     +32767 (= 2^15 - 1) represents +RATED_AMPS
#     formula: dc2_value = amperes × 2^15 / RATED_AMPS
#
#   DC1 — used by 0x6077 (Actual Current, what we read back):
#     +8191  (= 2^13 - 1) represents +RATED_AMPS
#     formula: dc1_value = amperes × 2^13 / RATED_AMPS
#
# They are different! DC2 has 4× finer resolution than DC1.
# ─────────────────────────────────────────────────────────────────────────────

def amps_to_dc2(amperes):
    """Convert amperes to DC2 integer (for writing 0x6071, Target Current)."""
    return round(amperes * 32768 / RATED_AMPS)

def dc1_to_amps(dc1_value):
    """Convert DC1 integer to amperes (for reading 0x6077, Actual Current)."""
    return dc1_value * RATED_AMPS / 8192


# ─────────────────────────────────────────────────────────────────────────────
# Emergency stop — called by signal handler AND finally block
# Uses raw CAN frames so it works even if the higher-level helpers fail
# ─────────────────────────────────────────────────────────────────────────────

_bus = None   # filled in main(), used by signal handler

def emergency_stop():
    if _bus is None:
        return
    try:
        # SDO write: 0x6071 (target current) = 0
        # Frame format: [command_byte, idx_low, idx_high, sub, data_low, data_high, 0, 0]
        # 0x2B = write 2 bytes (signed int16)
        _bus.send(can.Message(
            arbitration_id=0x600 + NODE_ID,
            data=bytes([0x2B, 0x71, 0x60, 0x00,  0x00, 0x00,  0x00, 0x00]),
            is_extended_id=False,
        ))
        time.sleep(0.05)

        # SDO write: 0x6040 (controlword) = 0x0000 (disable)
        _bus.send(can.Message(
            arbitration_id=0x600 + NODE_ID,
            data=bytes([0x2B, 0x40, 0x60, 0x00,  0x00, 0x00,  0x00, 0x00]),
            is_extended_id=False,
        ))
        time.sleep(0.05)
    except Exception:
        pass


def signal_handler(*_):
    print("\n\n*** Ctrl+C — writing 0 A and disabling drive ***")
    emergency_stop()
    try:
        _bus.shutdown()
    except Exception:
        pass
    sys.exit(1)


signal.signal(signal.SIGINT,  signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


# ─────────────────────────────────────────────────────────────────────────────
# SDO read/write helpers
# ─────────────────────────────────────────────────────────────────────────────

def sdo_read(bus, index, sub, signed=False, timeout=1.0):
    """Send an SDO read request and wait for the drive's response."""
    # Build the 8-byte SDO request frame
    # 0x40 = "initiate upload request" (CiA 301 SDO command specifier)
    request = can.Message(
        arbitration_id=0x600 + NODE_ID,
        data=bytes([
            0x40,                   # SDO command: read request
            index & 0xFF,           # index low byte
            (index >> 8) & 0xFF,    # index high byte
            sub,                    # sub-index
            0, 0, 0, 0              # unused for read requests
        ]),
        is_extended_id=False,
    )
    bus.send(request)

    # Wait for the drive's response on CAN ID 0x580 + node_id
    deadline = time.time() + timeout
    while time.time() < deadline:
        msg = bus.recv(timeout=deadline - time.time())
        if msg is None:
            break
        if msg.arbitration_id != 0x580 + NODE_ID:
            continue  # not for us
        if len(msg.data) < 8:
            continue
        # Check the response is for the right object
        if msg.data[1] != (index & 0xFF) or msg.data[2] != ((index >> 8) & 0xFF) or msg.data[3] != sub:
            continue
        if msg.data[0] == 0x80:
            # Drive sent an SDO abort — decode the abort code
            abort_code = int.from_bytes(msg.data[4:8], "little")
            raise RuntimeError(f"SDO abort 0x{abort_code:08X} reading 0x{index:04X}:{sub:02X}")

        # The response command byte encodes how many data bytes were sent.
        # CiA 301: bits[3:2] = n = number of bytes that do NOT contain data.
        # data_size = 4 - n, so: 0x4F=1 byte, 0x4B=2 bytes, 0x47=3, 0x43=4 bytes.
        cs = msg.data[0]
        n = (cs >> 2) & 0x03
        data_size = 4 - n

        return int.from_bytes(msg.data[4 : 4 + data_size], "little", signed=signed)

    raise TimeoutError(f"No response reading 0x{index:04X}:{sub:02X}")


def sdo_write(bus, index, sub, value, size_bytes, signed=False, timeout=1.0):
    """Send an SDO write request and wait for the drive's acknowledgement."""
    # Command byte depends on how many bytes we're writing:
    #   0x2F = 1 byte,  0x2B = 2 bytes,  0x23 = 4 bytes
    command = {1: 0x2F, 2: 0x2B, 4: 0x23}[size_bytes]
    data = value.to_bytes(size_bytes, "little", signed=signed)

    request = can.Message(
        arbitration_id=0x600 + NODE_ID,
        data=bytes([command, index & 0xFF, (index >> 8) & 0xFF, sub])
             + data
             + bytes(4 - size_bytes),   # padding to 8 bytes
        is_extended_id=False,
    )
    bus.send(request)

    # Wait for acknowledgement
    deadline = time.time() + timeout
    while time.time() < deadline:
        msg = bus.recv(timeout=deadline - time.time())
        if msg is None:
            break
        if msg.arbitration_id != 0x580 + NODE_ID:
            continue
        if len(msg.data) < 8:
            continue
        if msg.data[1] != (index & 0xFF) or msg.data[2] != ((index >> 8) & 0xFF) or msg.data[3] != sub:
            continue
        if msg.data[0] == 0x80:
            abort_code = int.from_bytes(msg.data[4:8], "little")
            raise RuntimeError(f"SDO abort 0x{abort_code:08X} writing 0x{index:04X}:{sub:02X}")
        return  # 0x60 = write confirmed

    raise TimeoutError(f"No response writing 0x{index:04X}:{sub:02X}")


# ─────────────────────────────────────────────────────────────────────────────
# CiA 402 state machine helpers
# ─────────────────────────────────────────────────────────────────────────────

def read_statusword(bus):
    return sdo_read(bus, *OBJ_STATUSWORD)


def decode_state(statusword):
    """Decode a CiA 402 statusword into a human-readable state name."""
    # Each entry: (mask, expected_value, state_name)
    # We mask out the bits that vary between drives and check the rest
    states = [
        (0x004F, 0x0000, "Not Ready to Switch On"),
        (0x004F, 0x0040, "Switch On Disabled"),
        (0x006F, 0x0021, "Ready to Switch On"),
        (0x006F, 0x0023, "Switched On"),
        (0x006F, 0x0027, "Operation Enabled"),
        (0x006F, 0x0007, "Quick Stop Active"),
        (0x004F, 0x000F, "Fault Reaction Active"),
        (0x004F, 0x0008, "Fault"),
    ]
    for mask, expected, name in states:
        if (statusword & mask) == expected:
            return name
    return f"Unknown (0x{statusword:04X})"


def is_fault(statusword):
    return bool(statusword & 0x0008)


def write_controlword(bus, value):
    sdo_write(bus, *OBJ_CONTROLWORD, value=value, size_bytes=2)


def wait_for_state(bus, target_mask, target_value, state_name, timeout=3.0):
    """Poll the statusword until the drive reaches the expected state."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            sw = read_statusword(bus)
            if (sw & target_mask) == target_value:
                print(f"  ✓ {state_name}  (statusword = 0x{sw:04X})")
                return sw
        except TimeoutError:
            pass
        time.sleep(0.05)

    sw = read_statusword(bus)
    print(f"  ✗ Timed out waiting for '{state_name}'  "
          f"(statusword = 0x{sw:04X} → {decode_state(sw)})")
    return sw


# ─────────────────────────────────────────────────────────────────────────────
# Main script
# ─────────────────────────────────────────────────────────────────────────────

def main():
    global _bus

    # Parse optional command-line argument (in real amperes)
    target_amps = 1.0
    if len(sys.argv) > 1:
        try:
            target_amps = float(sys.argv[1])
        except ValueError:
            print("Usage: python3 step4_pulse.py [current_in_amps]")
            return

    if target_amps > MAX_AMPS:
        print(f"ERROR: {target_amps:.2f} A exceeds software cap ({MAX_AMPS:.1f} A).")
        print(f"       Raise MAX_AMPS at the top of this file to proceed.")
        return

    # Convert amps → DC2 integer that we actually send to the drive
    target_dc2 = amps_to_dc2(target_amps)
    print(f"Commanding : {target_amps:.2f} A  →  {target_dc2} in DC2 units  "
          f"(scale: 32767 = {RATED_AMPS:.0f} A)")
    print(f"SW cap     : {MAX_AMPS:.1f} A  (software only, DriveWare controls hardware limit)\n")

    # Open the CAN bus
    print(f"Opening {CHANNEL} at {BITRATE} bit/s ...")
    _bus = can.interface.Bus(channel=CHANNEL, bustype="socketcan", bitrate=BITRATE)

    try:
        # ── Step 1: Read current state ──────────────────────────────────────────
        print("\n── Step 1: Check drive state ───────────────────────────────────")
        sw = read_statusword(_bus)
        print(f"  Statusword = 0x{sw:04X}  →  {decode_state(sw)}")

        # ── Step 2: Clear fault if one is active ────────────────────────────────
        if is_fault(sw):
            print("\n── Step 2: Clearing fault ──────────────────────────────────────")
            # Fault reset: rising edge on bit 7 of controlword clears the fault
            write_controlword(_bus, CW_FAULT_RESET)
            time.sleep(0.1)
            write_controlword(_bus, CW_DISABLE)
            time.sleep(0.1)
            sw = read_statusword(_bus)
            print(f"  After reset: {decode_state(sw)}")
        else:
            print("  No fault active.")

        # ── Step 3: Go to Switch On Disabled ───────────────────────────────────
        # We need to be in Switch On Disabled before we can change the operating mode.
        # Writing CW_DISABLE (0x0000) is valid from Ready to Switch On, Switched On,
        # or Operation Enabled — it brings the drive back to Switch On Disabled.
        # But if we're already there, sending CW_DISABLE is rejected (invalid transition).
        print("\n── Step 3: Ensure Switch On Disabled ───────────────────────────")
        if decode_state(sw) == "Switch On Disabled":
            print("  Already in Switch On Disabled — no action needed.")
        else:
            write_controlword(_bus, CW_DISABLE)
            sw = wait_for_state(_bus, 0x004F, 0x0040, "Switch On Disabled", timeout=2.0)

        # ── Step 4: Set operating mode ──────────────────────────────────────────
        # Mode must be set while in Switch On Disabled (cannot change it while enabled).
        print("\n── Step 4: Set current mode (mode 4) ───────────────────────────")
        sdo_write(_bus, *OBJ_MODE_SET, value=MODE_CURRENT, size_bytes=1)
        print("  Mode set to 4 (Profile Current Mode)")

        # ── Step 5: Pre-set target current to 0 A before enabling ──────────────
        # Safety: the drive will output this current the moment it enables.
        # Setting 0 first means the output starts at zero even if something goes wrong.
        print("\n── Step 5: Set target current to 0 A (before enabling) ────────")
        sdo_write(_bus, *OBJ_TARGET_CURRENT, value=0, size_bytes=2, signed=True)
        print("  Target current = 0 permille")

        # ── Step 6: Enable sequence ─────────────────────────────────────────────
        # This follows the CiA 402 state machine:
        #   Shutdown command → Ready to Switch On
        #   Switch On command → Switched On
        #   Enable Operation command → Operation Enabled
        print("\n── Step 6: Enable sequence ─────────────────────────────────────")

        write_controlword(_bus, CW_SHUTDOWN)
        sw = wait_for_state(_bus, 0x006F, 0x0021, "Ready to Switch On")

        write_controlword(_bus, CW_SWITCH_ON)
        sw = wait_for_state(_bus, 0x006F, 0x0023, "Switched On")

        write_controlword(_bus, CW_ENABLE)
        sw = wait_for_state(_bus, 0x006F, 0x0027, "Operation Enabled")

        if (sw & 0x006F) != 0x0027:
            print("  Could not reach Operation Enabled — aborting safely.")
            return

        # ── Step 7: Read baseline current (should be ~0 A) ─────────────────────
        print("\n── Step 7: Baseline reading at 0 A ─────────────────────────────")
        actual_dc2 = sdo_read(_bus, *OBJ_ACTUAL_CURRENT, signed=True)
        print(f"  Actual current = {actual_dc2} DC2  ≈  {dc1_to_amps(actual_dc2):.3f} A")

        # ── Step 8: User must confirm before any non-zero current ───────────────
        print(f"\n  Ready to command {target_amps:.2f} A ({target_dc2} DC2) for {HOLD_SECONDS:.1f} s.")
        print("  Ctrl+C works at any point — immediately writes 0 A and disables drive.")
        input("  Press Enter to start the pulse → ")

        # ── Step 9: Command the current and read back every 100 ms ─────────────
        print(f"\n── Step 9: Current pulse ───────────────────────────────────────")
        sdo_write(_bus, *OBJ_TARGET_CURRENT, value=target_dc2, size_bytes=2, signed=True)

        t_start = time.time()
        while time.time() - t_start < HOLD_SECONDS:
            actual_dc2 = sdo_read(_bus, *OBJ_ACTUAL_CURRENT, signed=True)
            sw         = read_statusword(_bus)
            elapsed    = time.time() - t_start
            print(f"  t = {elapsed:.2f} s   "
                  f"commanded = {target_dc2:+6d} DC2 ({target_amps:+.2f} A)   "
                  f"actual = {actual_dc2:+6d} DC2 ({dc1_to_amps(actual_dc2):+.3f} A)   "
                  f"[{decode_state(sw)}]")
            if is_fault(sw):
                print("  *** Drive entered fault during pulse — stopping ***")
                break
            time.sleep(0.1)

        # ── Step 10: Return to 0 A ──────────────────────────────────────────────
        print("\n── Step 10: Return to 0 A ──────────────────────────────────────")
        sdo_write(_bus, *OBJ_TARGET_CURRENT, value=0, size_bytes=2, signed=True)
        time.sleep(0.2)
        actual_dc2 = sdo_read(_bus, *OBJ_ACTUAL_CURRENT, signed=True)
        print(f"  Actual current = {actual_dc2} DC2  ≈  {dc1_to_amps(actual_dc2):.3f} A")
        print("  Pulse complete ✓")

    except Exception as e:
        print(f"\nERROR: {e}")

    finally:
        # This block always runs — normal exit, exception, or Ctrl+C
        print("\n── Safe exit ───────────────────────────────────────────────────")
        print("  Writing 0 A and disabling drive ...")
        emergency_stop()
        try:
            _bus.shutdown()
        except Exception:
            pass
        print("  Done.")


if __name__ == "__main__":
    main()
