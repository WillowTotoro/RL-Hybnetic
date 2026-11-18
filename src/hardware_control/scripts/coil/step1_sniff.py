#!/usr/bin/env python3
"""
Step 1 — Passive CAN sniff for the AMC DigiFlex coil driver (node 6).

Run with: python3 step1_sniff.py

What this does:
  - Opens can0 at 500 kbit/s (read-only observation, no commands sent)
  - Listens for 10 seconds and prints ALL frames it sees
  - Specifically calls out the CANopen bootup message from node 6 (COB-ID 0x706)
  - Also flags any error frames or unexpected traffic

Expected on success:
  - You should see "BOOTUP from node 6" if the drive just powered up
  - You should see periodic PDO/heartbeat frames once the drive is operational
  - If the bus is totally silent, the baudrate may still be wrong or the drive is off

If the bus shows only motor drive traffic (COB-IDs like 0x282-0x285, 0x382-0x385)
but nothing from 0x706 / 0x186 / 0x206 etc., the coil drive is not communicating.
"""

import can
import sys
import time

CHANNEL = sys.argv[1] if len(sys.argv) > 1 else "can0"
BITRATE = 500000
NODE_ID = 6
LISTEN_SECONDS = 30

BOOTUP_COBID = 0x700 + NODE_ID   # 0x706
HEARTBEAT_COBID = 0x700 + NODE_ID

# Known COB-ID ranges and what they mean
def decode_cobid(arb_id):
    func = arb_id & 0x780
    nid  = arb_id & 0x07F
    names = {
        0x000: "NMT",
        0x080: "SYNC/EMCY",
        0x100: "TIME",
        0x180: "TPDO1",
        0x200: "TPDO2 / RPDO1",
        0x280: "TPDO2",
        0x300: "TPDO3 / RPDO2",
        0x380: "TPDO3",
        0x400: "TPDO4 / RPDO3",
        0x480: "TPDO4",
        0x500: "RPDO4 / SDO-tx",
        0x580: "SDO-tx (response)",
        0x600: "SDO-rx (request)",
        0x680: "SDO-rx",
        0x700: "NMT/Heartbeat/Bootup",
    }
    label = names.get(func, f"0x{func:03X}")
    return f"{label} node={nid}"


def main():
    print(f"Opening {CHANNEL} at {BITRATE} bit/s ...")
    try:
        bus = can.interface.Bus(channel=CHANNEL, bustype="socketcan", bitrate=BITRATE)
    except Exception as e:
        print(f"ERROR: Could not open {CHANNEL}: {e}")
        print("Is the CAN interface up? Try: sudo ip link set can0 up type can bitrate 500000")
        return

    print(f"Listening for {LISTEN_SECONDS}s — power-cycle the coil drive NOW if you want to catch the bootup message.")
    print(f"Looking for node 6 bootup on COB-ID 0x{BOOTUP_COBID:03X}\n")
    print(f"{'Time':>8}  {'COB-ID':>8}  {'DLC':>3}  {'Data':<24}  Description")
    print("-" * 75)

    deadline = time.time() + LISTEN_SECONDS
    seen_node6 = False

    try:
        while time.time() < deadline:
            msg = bus.recv(timeout=0.1)
            if msg is None:
                continue

            arb  = msg.arbitration_id
            data = msg.data.hex(" ").upper()
            ts   = msg.timestamp % 1000  # relative seconds (mod 1000 to keep short)
            desc = decode_cobid(arb)

            # Highlight node 6 traffic
            highlight = ""
            if arb == BOOTUP_COBID and len(msg.data) == 1 and msg.data[0] == 0x00:
                highlight = "  <-- *** BOOTUP from node 6! ***"
                seen_node6 = True
            elif (arb & 0x07F) == NODE_ID:
                highlight = "  <-- node 6"
                seen_node6 = True

            print(f"{ts:8.3f}  0x{arb:03X}       {msg.dlc:3}  {data:<24}  {desc}{highlight}")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        bus.shutdown()

    print("\n" + "=" * 75)
    if seen_node6:
        print("RESULT: Node 6 traffic observed — coil drive is on the bus.")
        print("Next: run step2_probe.py to read device info via SDO.")
    else:
        print("RESULT: No traffic from node 6 seen.")
        print("Possible causes:")
        print("  1. Baudrate still mismatched (check DriveWare shows 500 kbit/s)")
        print("  2. Drive not powered / not connected to can0")
        print("  3. Drive in a fault state that silences CAN (check status LED)")
        print("  4. Node ID not 6 (check DriveWare)")


if __name__ == "__main__":
    main()
