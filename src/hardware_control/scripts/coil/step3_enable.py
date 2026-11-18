#!/usr/bin/env python3
"""
Step 3 — CiA 402 enable sequence for AMC DigiFlex coil driver (node 6).

Run with: python3 step3_enable.py

What this does:
  - Reads any stored fault codes from 0x1003
  - Clears the fault via controlword reset (0x80)
  - Sets Profile Current mode (mode 4, object 0x6060)
  - Commands 0A target current (0x6071 = 0) — safe baseline
  - Performs enable sequence: Shutdown → Switch On → Enable Operation
  - Reads back live statusword and actual current
  - Disables the drive cleanly on exit

Requirements:
  - can0 must be up at 500 kbps
  - DIP switches: 2+3+7 ON  (node ID=6, 500 kbps)
  - Main power (AC/DC bus) must be connected to reach Operation Enabled.
    Without main power the drive will reach Switch On Disabled but not further.
"""

import can
import time
import struct

CHANNEL = "can0"
BITRATE = 500000
NODE_ID = 6
RATED_CURRENT_A = 40.0   # C060A400 peak — adjust if drive is different


# ── SDO helpers ───────────────────────────────────────────────────────────────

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
        if msg.data[1] != (idx & 0xFF) or msg.data[2] != ((idx >> 8) & 0xFF) or msg.data[3] != sub:
            continue
        cs = msg.data[0]
        if cs == 0x80:
            abort = int.from_bytes(msg.data[4:8], "little")
            raise RuntimeError(f"SDO abort 0x{abort:08X} reading 0x{idx:04X}:{sub:02X}")
        return bytes(msg.data[4:8])
    raise TimeoutError(f"SDO timeout reading 0x{idx:04X}:{sub:02X}")


def sdo_write(bus, nid, idx, sub, data: bytes, timeout=1.0):
    sz = len(data)
    if sz not in (1, 2, 4):
        raise ValueError("expedited SDO only supports 1/2/4 bytes")
    cs = {1: 0x2F, 2: 0x2B, 4: 0x23}[sz]
    msg = can.Message(
        arbitration_id=0x600 + nid,
        data=bytes([cs, idx & 0xFF, (idx >> 8) & 0xFF, sub]) + data + b'\x00' * (4 - sz),
        is_extended_id=False,
    )
    bus.send(msg)
    deadline = time.time() + timeout
    while time.time() < deadline:
        rsp = bus.recv(timeout=deadline - time.time())
        if rsp is None:
            break
        if rsp.arbitration_id != 0x580 + nid:
            continue
        if len(rsp.data) < 8:
            continue
        if rsp.data[1] != (idx & 0xFF) or rsp.data[2] != ((idx >> 8) & 0xFF) or rsp.data[3] != sub:
            continue
        if rsp.data[0] == 0x80:
            abort = int.from_bytes(rsp.data[4:8], "little")
            raise RuntimeError(f"SDO abort 0x{abort:08X} writing 0x{idx:04X}:{sub:02X}")
        return  # success
    raise TimeoutError(f"SDO write timeout 0x{idx:04X}:{sub:02X}")


def read_u8(bus, nid, idx, sub):
    return int.from_bytes(sdo_read_raw(bus, nid, idx, sub)[:1], "little")

def read_u16(bus, nid, idx, sub):
    return int.from_bytes(sdo_read_raw(bus, nid, idx, sub)[:2], "little")

def read_i16(bus, nid, idx, sub):
    return int.from_bytes(sdo_read_raw(bus, nid, idx, sub)[:2], "little", signed=True)

def read_u32(bus, nid, idx, sub):
    return int.from_bytes(sdo_read_raw(bus, nid, idx, sub)[:4], "little")

def write_u8(bus, nid, idx, sub, val):
    sdo_write(bus, nid, idx, sub, int(val).to_bytes(1, "little"))

def write_u16(bus, nid, idx, sub, val):
    sdo_write(bus, nid, idx, sub, int(val).to_bytes(2, "little"))

def write_i16(bus, nid, idx, sub, val):
    sdo_write(bus, nid, idx, sub, int(val).to_bytes(2, "little", signed=True))


# ── CiA 402 helpers ───────────────────────────────────────────────────────────

def decode_statusword(sw: int) -> str:
    states = [
        (0x004F, 0x0000, "Not Ready to Switch On"),
        (0x004F, 0x0040, "Switch On Disabled"),   # bit5 don't-care (AMC sets it 1)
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
    return f"Unknown (0x{sw:04X})"


def wait_for_state(bus, nid, target_mask, target_val, name, timeout=3.0) -> int:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            sw = read_u16(bus, nid, 0x6041, 0x00)
            if (sw & target_mask) == target_val:
                print(f"  ✓ Reached: {name}  (SW=0x{sw:04X})")
                return sw
            time.sleep(0.05)
        except TimeoutError:
            time.sleep(0.05)
    sw = read_u16(bus, nid, 0x6041, 0x00)
    print(f"  ✗ Timeout waiting for {name}  (SW=0x{sw:04X} → {decode_statusword(sw)})")
    return sw


def controlword(bus, nid, val):
    write_u16(bus, nid, 0x6040, 0x00, val)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Opening {CHANNEL} ...")
    try:
        bus = can.interface.Bus(channel=CHANNEL, bustype="socketcan", bitrate=BITRATE)
    except Exception as e:
        print(f"ERROR: Could not open {CHANNEL}: {e}")
        return

    nid = NODE_ID
    print(f"Node 0x{nid:02X} ({nid})\n")

    try:
        # ── 1. Read fault history ──────────────────────────────────────────────
        print("── Fault history (0x1003) ──────────────────────────────────────")
        try:
            n_errors = read_u8(bus, nid, 0x1003, 0x00)
            if n_errors == 0:
                print("  No stored faults.")
            else:
                for i in range(1, min(n_errors + 1, 6)):
                    code = read_u32(bus, nid, 0x1003, i)
                    print(f"  Fault [{i}]: 0x{code:08X}")
        except Exception as e:
            print(f"  Could not read fault history: {e}")

        # ── 2. Read current state ──────────────────────────────────────────────
        print("\n── Current drive state ─────────────────────────────────────────")
        sw = read_u16(bus, nid, 0x6041, 0x00)
        state = decode_statusword(sw)
        fault_bit = bool(sw & 0x0008)
        voltage_enabled = bool(sw & 0x0010)
        print(f"  Statusword: 0x{sw:04X}  →  {state}")
        print(f"  Voltage enabled (main power): {'YES' if voltage_enabled else 'NO — main power not connected'}")
        if not voltage_enabled:
            print("  WARNING: Without main power the drive cannot reach Operation Enabled.")
            print("           The script will continue but will stop at Switch On Disabled.\n")

        # ── 3. Clear fault if needed ───────────────────────────────────────────
        if fault_bit:
            print("\n── Clearing fault ──────────────────────────────────────────────")
            print("  Writing controlword 0x80 (Fault Reset) ...")
            controlword(bus, nid, 0x0080)
            time.sleep(0.1)
            controlword(bus, nid, 0x0000)
            time.sleep(0.1)
            sw = wait_for_state(bus, nid, 0x004F, 0x0040, "Switch On Disabled", timeout=2.0)
            if (sw & 0x006F) != 0x0040:
                print("  Fault did not clear. Check drive LEDs and main power.")
                print("  Stopping here — it is not safe to proceed in fault state.")
                return
        else:
            print("\n  Drive not in fault — no reset needed.")

        # ── 4. Set current mode and 0A target before enabling ─────────────────
        print("\n── Configuring current mode ────────────────────────────────────")
        print("  Setting mode → 4 (Profile Current / Torque) ...")
        write_u8(bus, nid, 0x6060, 0x00, 4)
        time.sleep(0.05)

        print("  Setting target current → 0 A (safe) ...")
        write_i16(bus, nid, 0x6071, 0x00, 0)
        time.sleep(0.05)

        # ── 5. Enable sequence ─────────────────────────────────────────────────
        print("\n── Enable sequence ─────────────────────────────────────────────")

        print("  Step 1: Shutdown (0x06) → Ready to Switch On ...")
        controlword(bus, nid, 0x0006)
        sw = wait_for_state(bus, nid, 0x006F, 0x0021, "Ready to Switch On")

        print("  Step 2: Switch On (0x07) → Switched On ...")
        controlword(bus, nid, 0x0007)
        sw = wait_for_state(bus, nid, 0x006F, 0x0023, "Switched On")

        print("  Step 3: Enable Operation (0x0F) → Operation Enabled ...")
        controlword(bus, nid, 0x000F)
        sw = wait_for_state(bus, nid, 0x006F, 0x0027, "Operation Enabled")

        if (sw & 0x006F) == 0x0027:
            print("\n  ✓ Drive is ENABLED in current mode at 0 A")

            # ── 6. Confirm live readings ───────────────────────────────────
            print("\n── Live readings (drive enabled, 0 A commanded) ────────────")
            for _ in range(3):
                time.sleep(0.1)
                tq = read_i16(bus, nid, 0x6077, 0x00)
                amps = tq / 1000.0 * RATED_CURRENT_A
                mode_disp = read_u8(bus, nid, 0x6061, 0x00)
                sw2 = read_u16(bus, nid, 0x6041, 0x00)
                print(f"  SW=0x{sw2:04X} ({decode_statusword(sw2)})  "
                      f"mode={mode_disp}  actual={tq} permille ≈ {amps:.3f} A")
        else:
            print("\n  Could not reach Operation Enabled.")
            print("  Check fault codes, STO wiring, and motor connection.")

    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        print(f"\nERROR: {e}")
    finally:
        # Always disable on exit
        print("\n── Disabling drive (safe exit) ─────────────────────────────────")
        try:
            controlword(bus, nid, 0x0000)
            print("  Controlword → 0x0000 (disabled)")
        except Exception:
            pass
        bus.shutdown()
        print("  Bus closed.")


if __name__ == "__main__":
    main()
