#!/usr/bin/env python3
"""
encoder_setup.py — One-time Leadshine EL6-CAN absolute encoder configuration.

Run this STANDALONE (no ROS bringup, no other process on can0).

What it does
------------
1. Reads current 0x6064 so you can see how close the counter is to overflow.
2. Sets Pr6.63=14 (object 0x2663) so the multi-turn counter wraps every
   15 motor turns = 1 full output shaft revolution.
   With Pr0.15=2 (rotation mode) this keeps pos always in [0, ppr_out),
   preventing INT32 overflow permanently.
3. Optionally clears the multi-turn counter (Pr0.15=9, object 0x2015)
   which is needed the first time to exit the currently overflowed state.
   The drive MUST be power-cycled after the clear.

Usage
-----
  python3 scripts/encoder_setup.py                      # all nodes, show status only
  python3 scripts/encoder_setup.py --set-pr663          # set Pr6.63=14 on all nodes
  python3 scripts/encoder_setup.py --clear-counter 0x03 # clear counter on node 3
  python3 scripts/encoder_setup.py --channel can1       # use a different CAN interface

After --clear-counter:  power-cycle that drive, then run set_zero_here.
"""

import argparse
import sys
import time

import can

CHANNEL  = 'can1'
BITRATE  = 500_000
TIMEOUT  = 0.5      # s per SDO response
PPR_OUT  = 9_600_000   # encoder counts per output shaft revolution


# ── Minimal CANopen SDO ───────────────────────────────────────────────────────

def _sdo_write(bus, nid: int, idx: int, sub: int, data: bytes) -> None:
    size = len(data)
    cmd = {1: 0x2F, 2: 0x2B, 4: 0x23}[size]
    payload = bytes([cmd, idx & 0xFF, (idx >> 8) & 0xFF, sub]) + data.ljust(4, b'\x00')
    bus.send(can.Message(arbitration_id=0x600 + nid, data=payload, is_extended_id=False))
    deadline = time.time() + TIMEOUT
    while time.time() < deadline:
        msg = bus.recv(timeout=0.05)
        if msg and msg.arbitration_id == 0x580 + nid:
            if msg.data[0] == 0x60:   # success
                return
            if msg.data[0] == 0x80:   # abort
                code = int.from_bytes(msg.data[4:8], 'little')
                raise RuntimeError(f'SDO abort 0x{code:08X} writing 0x{idx:04X}:{sub}')
    raise TimeoutError(f'SDO write timeout 0x{idx:04X}:{sub} nid=0x{nid:02X}')


def _sdo_read(bus, nid: int, idx: int, sub: int) -> bytes:
    payload = bytes([0x40, idx & 0xFF, (idx >> 8) & 0xFF, sub, 0, 0, 0, 0])
    bus.send(can.Message(arbitration_id=0x600 + nid, data=payload, is_extended_id=False))
    deadline = time.time() + TIMEOUT
    while time.time() < deadline:
        msg = bus.recv(timeout=0.05)
        if msg and msg.arbitration_id == 0x580 + nid:
            if msg.data[0] in (0x4B, 0x4F, 0x43, 0x42):
                return bytes(msg.data[4:8])
            if msg.data[0] == 0x80:
                code = int.from_bytes(msg.data[4:8], 'little')
                raise RuntimeError(f'SDO abort 0x{code:08X} reading 0x{idx:04X}:{sub}')
    raise TimeoutError(f'SDO read timeout 0x{idx:04X}:{sub} nid=0x{nid:02X}')


def _nmt(bus, cmd: int, nid: int = 0) -> None:
    bus.send(can.Message(arbitration_id=0x000, data=[cmd, nid], is_extended_id=False))


def _wait_operational(bus, nid: int, timeout: float = 5.0) -> bool:
    """Wait until TPDO traffic is seen from nid (proof it's Operational)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        msg = bus.recv(timeout=0.1)
        if msg:
            base = msg.arbitration_id & 0xF80
            if base in (0x280, 0x380) and (msg.arbitration_id & 0x7F) == nid:
                return True
    return False


# ── High-level operations ─────────────────────────────────────────────────────

def show_status(bus, nids):
    print(f"\n{'Node':<8} {'pos (0x6064)':>15} {'headroom':>12} {'Pr6.63':>8}")
    print('-' * 50)
    for nid in nids:
        try:
            raw = _sdo_read(bus, nid, 0x6064, 0x00)
            pos = int.from_bytes(raw, 'little', signed=True)
            pr663_raw = _sdo_read(bus, nid, 0x2663, 0x00)
            pr663 = int.from_bytes(pr663_raw[:2], 'little', signed=False)
            headroom = min(2_147_483_647 - pos, pos - (-2_147_483_648))
            headroom_deg = headroom / PPR_OUT * 360.0
            warn = '  *** NEAR OVERFLOW ***' if headroom_deg < 720 else ''
            print(f'0x{nid:02X}     {pos:>15}  {headroom_deg:>9.1f}°   {pr663:>6}{warn}')
        except Exception as exc:
            print(f'0x{nid:02X}     ERROR: {exc}')


def set_pr663(bus, nid: int) -> None:
    print(f'\n[nid=0x{nid:02X}] Setting Pr6.63=14 (0x2663) …')
    _sdo_write(bus, nid, 0x2663, 0x00, (14).to_bytes(2, 'little', signed=False))
    time.sleep(0.1)
    raw = _sdo_read(bus, nid, 0x2663, 0x00)
    val = int.from_bytes(raw[:2], 'little', signed=False)
    if val == 14:
        print(f'[nid=0x{nid:02X}] Pr6.63={val} ✓  (counter wraps every output revolution)')
    else:
        print(f'[nid=0x{nid:02X}] Pr6.63={val}  — write did not stick (drive may need '
              f'Pr0.15=9 + power-cycle first)')


def clear_counter(bus, nid: int) -> None:
    print(f'\n[nid=0x{nid:02X}] Clearing multi-turn counter (Pr0.15=9) …')

    # Drive to Switch-On-Disabled so drive accepts the vendor parameter
    _sdo_write(bus, nid, 0x6040, 0x00, (0x0000).to_bytes(2, 'little', signed=False))
    time.sleep(0.2)

    # Write Pr0.15=9
    _sdo_write(bus, nid, 0x2015, 0x00, (9).to_bytes(2, 'little', signed=False))
    print(f'[nid=0x{nid:02X}] Pr0.15=9 sent.  Waiting up to 3 s for drive to process …')

    # Drive becomes ready when Pr0.15 reads back as 1 — but 0x2015 is write-only,
    # so we just wait the documented time instead of polling.
    time.sleep(2.0)

    print(f'[nid=0x{nid:02X}] Done.  *** POWER-CYCLE this drive now ***')
    print(f'         After restart, run set_zero_here for this joint.')


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description='Leadshine EL6-CAN encoder setup utility')
    p.add_argument('--channel',       default=CHANNEL, help='CAN interface (default: can0)')
    p.add_argument('--nodes',         default='0x02,0x03,0x04,0x05',
                   help='Comma-separated node IDs for status display')
    p.add_argument('--set-pr663',     action='store_true',
                   help='Set Pr6.63=14 on all nodes (wrap counter every output revolution)')
    p.add_argument('--clear-counter', metavar='NODE_ID',
                   help='Clear multi-turn counter on one node (e.g. 0x03). '
                        'Drive must be power-cycled after.')
    args = p.parse_args()

    nids = [int(x.strip(), 0) for x in args.nodes.split(',')]

    print(f'Opening {args.channel} …')
    with can.interface.Bus(args.channel, interface='socketcan') as bus:

        # Bring all requested nodes to Operational so SDO works
        print('Sending NMT 0x01 (Operational) to all nodes …')
        for nid in nids:
            _nmt(bus, 0x01, nid)
        time.sleep(0.2)

        # Status read
        show_status(bus, nids)

        if args.set_pr663:
            for nid in nids:
                try:
                    set_pr663(bus, nid)
                except Exception as exc:
                    print(f'[nid=0x{nid:02X}] set_pr663 FAILED: {exc}')

        if args.clear_counter:
            nid = int(args.clear_counter, 0)
            try:
                clear_counter(bus, nid)
            except Exception as exc:
                print(f'[nid=0x{nid:02X}] clear_counter FAILED: {exc}')

        if not args.set_pr663 and not args.clear_counter:
            print('\n(no action requested — use --set-pr663 or --clear-counter NODE_ID)')


if __name__ == '__main__':
    main()
