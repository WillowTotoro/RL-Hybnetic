#!/usr/bin/env python3
import can, time

# ---------- SDO ----------
def sdo_write(bus, nid, idx, sub, data: bytes):
    sz = len(data)
    if sz not in (1,2,4): raise ValueError("expedited SDO only supports 1/2/4 bytes")
    cs = {1:0x2F, 2:0x2B, 4:0x23}[sz]
    msg = can.Message(arbitration_id=0x600+nid,
                      data=bytes([cs, idx & 0xFF, (idx>>8)&0xFF, sub]) + data + b'\x00'*(8-4-sz),
                      is_extended_id=False)
    bus.send(msg); time.sleep(0.003)

def _sdo_read(bus, nid, idx, sub, timeout=0.5):
    req = can.Message(arbitration_id=0x600+nid,
                      data=bytes([0x40, idx & 0xFF, (idx>>8)&0xFF, sub, 0,0,0,0]),
                      is_extended_id=False)
    bus.send(req)
    deadline = time.time() + timeout
    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            break
        msg = bus.recv(timeout=remaining)
        if msg and msg.arbitration_id == 0x580+nid and len(msg.data) >= 8:
            if msg.data[1]==(idx & 0xFF) and msg.data[2]==((idx>>8)&0xFF) and msg.data[3]==sub:
                return msg.data[4:8]
    raise TimeoutError(f"SDO read timeout 0x{idx:04X}:{sub}")

def sdo_read_u16(bus, nid, idx, sub): return int.from_bytes(_sdo_read(bus,nid,idx,sub)[:2],'little',signed=False)
def sdo_read_u32(bus, nid, idx, sub): return int.from_bytes(_sdo_read(bus,nid,idx,sub),'little',signed=False)
def sdo_read_i32(bus, nid, idx, sub): return int.from_bytes(_sdo_read(bus,nid,idx,sub),'little',signed=True)

# ---------- NMT / Controlword ----------
def nmt(bus, cmd, nid):  # 0x01 start, 0x80 pre-op, 0x81 reset node
    bus.send(can.Message(arbitration_id=0x000, data=bytes([cmd, nid]), is_extended_id=False))
    time.sleep(0.02)

def cw(bus, nid, val_u16): sdo_write(bus, nid, 0x6040, 0x00, int(val_u16).to_bytes(2,'little'))
def statusword(bus, nid):  return sdo_read_u16(bus, nid, 0x6041, 0x00)

# ---------- Scaling (EL6 rule) ----------
def pulses_per_output_rev(bus, nid, gear_ratio):
    enc = sdo_read_u32(bus,nid,0x608F,0x01)   # counts/motor_rev
    feed= sdo_read_u32(bus,nid,0x6092,0x01)   # pulses/motor_rev (command units)
    if feed != enc:
        ppm_motor = feed
    else:
        num = sdo_read_u32(bus,nid,0x6091,0x01) or 1
        den = sdo_read_u32(bus,nid,0x6091,0x02) or 1
        ppm_motor = int(round(enc * (den / max(1, num))))
    return ppm_motor * gear_ratio

# ---------- PDO map (only if needed) ----------
def read_tpdo_map(bus, nid, map_idx):
    n = sdo_read_u16(bus, nid, map_idx, 0x00) & 0xFF
    return [sdo_read_u32(bus, nid, map_idx, i) for i in range(1, n+1)]

def mapping_is_ok(bus, nid):
    try:
        tpdo2 = read_tpdo_map(bus, nid, 0x1A01)  # TPDO2 map
        tpdo3 = read_tpdo_map(bus, nid, 0x1A02)  # TPDO3 map
    except Exception:
        return False
    ok_tpdo2 = (tpdo2 == [0x60410010, 0x606C0020, 0x60770010])
    # accept TPDO3 as position-only OR status+position
    ok_tpdo3 = (tpdo3 == [0x60640020]) or (tpdo3 == [0x60410010, 0x60640020])
    return ok_tpdo2 and ok_tpdo3



def remap_tpdo2(bus, nid, event_ms=20):
    comm, mapi, cobid = 0x1801, 0x1A01, 0x280+nid
    sdo_write(bus, nid, comm, 1, (0x80000000|cobid).to_bytes(4,'little'))  # disable
    sdo_write(bus, nid, mapi, 0, (0).to_bytes(1,'little'))
    sdo_write(bus, nid, mapi, 1, (0x60410010).to_bytes(4,'little'))       # status 16b
    sdo_write(bus, nid, mapi, 2, (0x606C0020).to_bytes(4,'little'))       # velocity 32b (pulses/s)
    sdo_write(bus, nid, mapi, 3, (0x60770010).to_bytes(4,'little'))       # torque 16b
    sdo_write(bus, nid, mapi, 0, (3).to_bytes(1,'little'))
    sdo_write(bus, nid, comm, 2, (255).to_bytes(1,'little'))
    sdo_write(bus, nid, comm, 5, int(event_ms).to_bytes(2,'little'))
    sdo_write(bus, nid, comm, 1, cobid.to_bytes(4,'little'))

def remap_tpdo3(bus, nid, event_ms=20):
    comm, mapi, cobid = 0x1802, 0x1A02, 0x380+nid
    sdo_write(bus, nid, comm, 1, (0x80000000|cobid).to_bytes(4,'little'))  # disable
    sdo_write(bus, nid, mapi, 0, (0).to_bytes(1,'little'))                 # clear map
    sdo_write(bus, nid, mapi, 1, (0x60640020).to_bytes(4,'little'))        # position 32b
    sdo_write(bus, nid, mapi, 0, (1).to_bytes(1,'little'))                 # 1 entry
    sdo_write(bus, nid, comm, 2, (255).to_bytes(1,'little'))               # async
    sdo_write(bus, nid, comm, 5, int(event_ms).to_bytes(2,'little'))       # event timer
    sdo_write(bus, nid, comm, 1, cobid.to_bytes(4,'little')) 

# def ensure_mapping(bus, nid, allow_remap=False):
#     if mapping_is_ok(bus, nid): return True
#     if not allow_remap: return False
#     nmt(bus, 0x80, nid)   # Pre-Op
#     remap_tpdo2(bus, nid, 20)
#     remap_tpdo3(bus, nid, 20)
#     nmt(bus, 0x01, nid)   # Op
#     time.sleep(0.05)
#     return mapping_is_ok(bus, nid)

def ensure_mapping(bus, nid, allow_remap=False, retries=2):
    if mapping_is_ok(bus, nid):
        return True
    if not allow_remap:
        return False

    for attempt in range(retries + 1):
        # Go Pre-Op for remapping
        nmt(bus, 0x80, nid)
        time.sleep(0.05)

        remap_tpdo2(bus, nid, 20)
        remap_tpdo3(bus, nid, 20)

        # Back to Operational
        nmt(bus, 0x01, nid)
        time.sleep(0.25)

        if mapping_is_ok(bus, nid):
            return True

        # Many drives require a reset to apply PDO changes
        nmt_reset_node(bus, nid)
        time.sleep(0.6)

    return mapping_is_ok(bus, nid)


# ---------- Enable / modes ----------
def enable_ppm(bus, nid):
    cw(bus, nid, 0x0080); time.sleep(0.02)
    sdo_write(bus, nid, 0x6060, 0x00, (1).to_bytes(1,'little'))  # PPM
    for val in (0x0006,0x0007,0x000F):
        cw(bus, nid, val); time.sleep(0.02)
    cw(bus, nid, 0x000F); time.sleep(0.02)

def enable_pvm(bus, nid):
    cw(bus, nid, 0x0080); time.sleep(0.02)
    sdo_write(bus, nid, 0x6060, 0x00, (3).to_bytes(1,'little'))  # PVM
    for val in (0x0006,0x0007,0x000F):
        cw(bus, nid, val); time.sleep(0.02)
    cw(bus, nid, 0x000F); time.sleep(0.02)

def wait_op_enabled(bus, nid, timeout=1.5):
    t0 = time.time()
    last_sw = 0
    while time.time() - t0 < timeout:
        try:
            sw = statusword(bus, nid)
            last_sw = sw
            # CiA-402: bit2 Operation Enabled; bit5 Quick stop (inactive when 0)
            if (sw & 0x0004) and (sw & 0x0020):
                return True, sw
        except TimeoutError:
            # ignore brief SDO blackout after reset/enable
            pass
        time.sleep(0.05)
    return False, last_sw

# ---------- PPM / PVM profiles & commands ----------
def set_ppm_profiles(bus, nid, ppr_out, rev_per_s, rev_per_s2):
    v = max(1, int(round(ppr_out * rev_per_s)))
    a = max(1, int(round(ppr_out * rev_per_s2)))
    sdo_write(bus, nid, 0x607F, 0x00, int(v*2).to_bytes(4,'little'))  # max prof vel
    sdo_write(bus, nid, 0x6081, 0x00, int(v).to_bytes(4,'little'))    # prof vel
    sdo_write(bus, nid, 0x6083, 0x00, int(a).to_bytes(4,'little'))    # accel
    sdo_write(bus, nid, 0x6084, 0x00, int(a).to_bytes(4,'little'))    # decel
    return v, a

def ppm_move_rel(bus, nid, units):
    sdo_write(bus, nid, 0x607A, 0x00, int(units).to_bytes(4,'little',signed=True))
    base=0x000F; REL=0x0040; IMMED=0x0020; NEW=0x0010
    for val in (base|REL|IMMED, base|REL|IMMED|NEW, base|REL|IMMED):
        cw(bus, nid, val); time.sleep(0.002)

def set_velocity_target(bus, nid, ppr_out, rev_per_s):
    # PVM target 0x60FF is in pulses/s on EL6 (matches 0x606C units)
    v = int(round(rev_per_s * ppr_out))
    sdo_write(bus, nid, 0x60FF, 0x00, v.to_bytes(4,'little',signed=True))
    return v

def halt(bus, nid): cw(bus, nid, 0x010F)  # Halt bit + enable (optional quick-stop)
def disable(bus, nid): cw(bus, nid, 0x0000)


def save_params(bus, nid):
    """Persist parameters to NVM."""
    sdo_write(bus, nid, 0x1010, 0x01, b"save")
    time.sleep(0.05)

def nmt_reset_node(bus, nid: int):
    """NMT reset node (some drives apply PDO changes only after reset/power-cycle)."""
    bus.send(can.Message(arbitration_id=0x000, is_extended_id=False, data=bytes([0x81, nid])))
    time.sleep(0.05)

def dump_tpdo_maps(bus, nid):
    try:
        m2 = read_tpdo_map(bus, nid, 0x1A01)
        m3 = read_tpdo_map(bus, nid, 0x1A02)
        fmt = lambda lst: ", ".join(f"0x{v:08X}" for v in lst)
        print(f"[0x{nid:02X}] TPDO2: [{fmt(m2)}]")
        print(f"[0x{nid:02X}] TPDO3: [{fmt(m3)}]")
    except Exception as e:
        print(f"[0x{nid:02X}] read map error: {e}")