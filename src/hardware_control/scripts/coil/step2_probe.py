#!/usr/bin/env python3
"""
Step 2 — Read-only SDO probe of the AMC DigiFlex coil driver (node 6).

Run with: python3 step2_probe.py

What this does:
  - Sends SDO READ requests only — no commands, no state changes
  - Reads: device type, vendor ID, error register, statusword, actual mode,
    supported drive modes, actual current (torque actual value)
  - Prints a plain-English summary of the drive's current state

Expected on success:
  - Device type 0x00020192 (AMC DigiFlex)
  - Vendor ID 0x000000BD (AMC)
  - Statusword decoded (should be in "Switch On Disabled" or "Ready to Switch On")
  - Supported modes bitmask showing bit 3 (Current/Torque mode) is available

If you see SDO timeout errors, the drive is not responding to SDO — check
that step 1 showed CAN traffic from node 6 first.
"""

import can
import sys
import time
import struct

CHANNEL = sys.argv[1] if len(sys.argv) > 1 else "can0"
BITRATE = 500000
NODE_ID = 6


# ── SDO helpers (read-only) ────────────────────────────────────────────────

def sdo_read_raw(bus, nid, idx, sub, timeout=1.0) -> bytes:
    req = can.Message(
        arbitration_id=0x600 + nid,
        data=bytes([0x40, idx & 0xFF, (idx >> 8) & 0xFF, sub, 0, 0, 0, 0]),
        is_extended_id=False,
    )
    bus.send(req)
    deadline = time.time() + timeout
    while time.time() < deadline:
        msg = bus.recv(timeout=deadline - time.time())
        if msg is None:
            break
        if msg.arbitration_id != 0x580 + nid:
            continue
        if len(msg.data) < 8:
            continue
        # Check index/sub match
        if msg.data[1] != (idx & 0xFF) or msg.data[2] != ((idx >> 8) & 0xFF) or msg.data[3] != sub:
            continue
        cs = msg.data[0]
        if cs == 0x80:
            abort = int.from_bytes(msg.data[4:8], "little")
            raise RuntimeError(f"SDO abort 0x{abort:08X} reading 0x{idx:04X}:{sub:02X}")
        return bytes(msg.data[4:8])
    raise TimeoutError(f"SDO timeout reading 0x{idx:04X}:{sub:02X}")


def read_u8(bus, nid, idx, sub):  return int.from_bytes(sdo_read_raw(bus, nid, idx, sub)[:1], "little")
def read_u16(bus, nid, idx, sub): return int.from_bytes(sdo_read_raw(bus, nid, idx, sub)[:2], "little")
def read_u32(bus, nid, idx, sub): return int.from_bytes(sdo_read_raw(bus, nid, idx, sub)[:4], "little")
def read_i16(bus, nid, idx, sub): return int.from_bytes(sdo_read_raw(bus, nid, idx, sub)[:2], "little", signed=True)


# ── CiA 402 statusword decoder ─────────────────────────────────────────────

def decode_statusword(sw: int) -> str:
    # CiA 402 state machine
    states = [
        (0x004F, 0x0000, "Not Ready to Switch On"),
        (0x006F, 0x0040, "Switch On Disabled"),
        (0x006F, 0x0021, "Ready to Switch On"),
        (0x006F, 0x0023, "Switched On"),
        (0x006F, 0x0027, "Operation Enabled"),
        (0x006F, 0x0007, "Quick Stop Active"),
        (0x004F, 0x000F, "Fault Reaction Active"),
        (0x004F, 0x0008, "Fault"),
    ]
    for mask, expected, name in states:
        if (sw & mask) == expected:
            return name
    return "Unknown"


def decode_supported_modes(val: int) -> list:
    bits = {
        0: "Profile Position (1)",
        1: "Velocity (2)",
        2: "Profile Velocity (3)",
        3: "Torque/Current (4)",
        5: "Homing (6)",
        6: "Interpolated Position (7)",
        7: "Cyclic Sync Position (8)",
        8: "Cyclic Sync Velocity (9)",
        9: "Cyclic Sync Torque (10)",
    }
    return [name for bit, name in bits.items() if val & (1 << bit)]


# ── Main probe ─────────────────────────────────────────────────────────────

def main():
    print(f"Opening {CHANNEL} ...")
    try:
        bus = can.interface.Bus(channel=CHANNEL, bustype="socketcan", bitrate=BITRATE)
    except Exception as e:
        print(f"ERROR: Could not open {CHANNEL}: {e}")
        return

    nid = NODE_ID
    print(f"Probing node 0x{nid:02X} ({nid}) via SDO — READ ONLY, no commands sent.\n")

    def try_read(label, fn, *args):
        try:
            val = fn(bus, nid, *args)
            return val
        except Exception as e:
            print(f"  {label}: ERROR — {e}")
            return None

    # ── Identity ──
    print("── Identity ────────────────────────────────────────────────────")
    dev_type = try_read("Device type   (0x1000)", read_u32, 0x1000, 0x00)
    if dev_type is not None:
        print(f"  Device type   (0x1000): 0x{dev_type:08X}", end="")
        if dev_type == 0x00020192:
            print("  ✓ AMC DigiFlex confirmed")
        else:
            print(f"  (unexpected, expected 0x00020192)")

    err_reg = try_read("Error register (0x1001)", read_u8, 0x1001, 0x00)
    if err_reg is not None:
        print(f"  Error register (0x1001): 0x{err_reg:02X}", end="")
        if err_reg == 0:
            print("  ✓ no errors")
        else:
            flags = []
            if err_reg & 0x01: flags.append("Generic")
            if err_reg & 0x02: flags.append("Current")
            if err_reg & 0x04: flags.append("Voltage")
            if err_reg & 0x08: flags.append("Temperature")
            if err_reg & 0x10: flags.append("Communication")
            if err_reg & 0x20: flags.append("Device profile")
            if err_reg & 0x80: flags.append("Manufacturer")
            print(f"  *** ERRORS: {', '.join(flags)}")

    vendor_id = try_read("Vendor ID     (0x1018:1)", read_u32, 0x1018, 0x01)
    if vendor_id is not None:
        print(f"  Vendor ID     (0x1018:1): 0x{vendor_id:08X}", end="")
        print("  ✓ AMC" if vendor_id == 0x000000BD else "  (unexpected)")

    # ── CiA 402 state ──
    print("\n── Drive State (CiA 402) ───────────────────────────────────────")
    sw = try_read("Statusword     (0x6041)", read_u16, 0x6041, 0x00)
    if sw is not None:
        state = decode_statusword(sw)
        fault = " *** FAULT ***" if (sw & 0x0008) else ""
        print(f"  Statusword     (0x6041): 0x{sw:04X}  →  {state}{fault}")
        if sw & 0x0080:
            print("  WARNING bit 7 set: drive warning active")

    mode_disp = try_read("Mode display   (0x6061)", read_u8, 0x6061, 0x00)
    if mode_disp is not None:
        mode_names = {0: "No mode", 1: "Profile Position", 2: "Velocity",
                      3: "Profile Velocity", 4: "Torque/Current",
                      6: "Homing", 7: "Interpolated Position"}
        mode_str = mode_names.get(mode_disp, f"Unknown ({mode_disp})")
        print(f"  Mode display   (0x6061): {mode_disp}  →  {mode_str}")

    # ── Supported modes ──
    print("\n── Supported Drive Modes (0x6502) ──────────────────────────────")
    sup = try_read("Supported modes (0x6502)", read_u32, 0x6502, 0x00)
    if sup is not None:
        modes = decode_supported_modes(sup)
        print(f"  Raw value: 0x{sup:08X}")
        for m in modes:
            marker = "  *** THIS IS WHAT WE NEED" if "Torque" in m else ""
            print(f"    • {m}{marker}")
        if not (sup & 0x08):
            print("  WARNING: Torque/Current mode (bit 3) not listed as supported!")

    # ── Actual current ──
    print("\n── Electrical (live readings) ──────────────────────────────────")
    tq_act = try_read("Torque actual  (0x6077)", read_i16, 0x6077, 0x00)
    if tq_act is not None:
        # Units: 1/10 % of rated (permille / 10). For 40A rated: 1000 = 100% = 40A
        amps_est = tq_act / 1000.0 * 40.0
        print(f"  Torque actual  (0x6077): {tq_act} permille  ≈ {amps_est:.2f} A (if rated=40A)")

    print("\n── Done ─────────────────────────────────────────────────────────")
    bus.shutdown()


if __name__ == "__main__":
    main()
