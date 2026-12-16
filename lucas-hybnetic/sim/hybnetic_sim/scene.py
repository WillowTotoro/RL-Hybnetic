"""Build the MuJoCo model: Y-tube phantom, tethered magnetic tip, feeder, REGO magnets."""
from __future__ import annotations

import math

import mujoco
import numpy as np

# Magnet centres in the T frame, from field_models.MAGNET_POSITIONS.
MAGNET_POSITIONS = np.array([
    [0.337, 0.0, 0.105],
    [0.337, 0.0, -0.105],
    [-0.337, 0.0, 0.105],
    [-0.337, 0.0, -0.105],
])

TETHER_PREFIX = 'T'
TIP_BODY = f'{TETHER_PREFIX}B_last'


def _chain_xml(tether):
    """Tether as a chain of capsules joined by ball joints with bending springs.

    Discrete elastic rod: joint stiffness k = E I / l per joint (I = pi r^4 / 4), which
    reproduces the continuum bending stiffness E I. The first segment is clamped in the
    feeder; all others bend freely. Works on MuJoCo 3.x and 4.x (no cable plugin).
    """
    n = tether['segments']
    seg = tether['length'] / n
    r = tether['radius']
    ei = tether['youngs_modulus'] * math.pi * r ** 4 / 4.0
    k = ei / seg
    geom = (f'<geom type="capsule" fromto="0 0 0 {seg} 0 0" size="{r}" rgba="0.15 0.15 0.15 1" '
            f'density="{tether["density"]}" friction="{tether["friction"]} 0.005 0.0001" '
            f'condim="3" contype="2" conaffinity="1"/>')
    xml = ''
    for i in range(n):
        name = f'{TETHER_PREFIX}B_last' if i == n - 1 else f'{TETHER_PREFIX}B{i}'
        pos = '0 0 0' if i == 0 else f'{seg} 0 0'
        joint = '' if i == 0 else (
            f'<joint name="{TETHER_PREFIX}J{i}" type="ball" stiffness="{k}" '
            f'damping="{tether["damping"]}" armature="1e-8"/>')
        xml += f'<body name="{name}" pos="{pos}">{joint}{geom}'
    return xml + '</body>' * n


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def tube_centrelines(tube):
    """Return the trunk and both branches as (start, unit direction, length) tuples."""
    start = np.asarray(tube['trunk_start'], dtype=float)
    junction = np.asarray(tube['junction'], dtype=float)
    axis = _unit(junction - start)
    a = math.radians(tube['branch_angle_deg'])
    # Branches open in the X-Z plane, symmetric about the trunk axis.
    side = _unit(np.cross([0.0, 1.0, 0.0], axis))
    branches = [_unit(math.cos(a) * axis + s * math.sin(a) * side) for s in (-1.0, 1.0)]
    segs = [(start, axis, float(np.linalg.norm(junction - start)))]
    segs += [(junction, d, tube['branch_length']) for d in branches]
    return segs


def _dist_to_segment(p, start, d, length):
    s = np.clip(np.dot(p - start, d), 0.0, length)
    return np.linalg.norm(p - (start + s * d))


def _wall_tiles(tube):
    """Box tiles approximating the hollow Y: each tube is rings of tiles; tiles that
    fall inside another tube's bore are removed so the junction stays open."""
    r_in, wall = tube['inner_radius'], tube['wall']
    r_mid = r_in + 0.5 * wall
    n = tube['tiles_per_ring']
    seg_len = tube['segment_length']
    half_w = 1.08 * math.pi * r_mid / n          # slight overlap closes seams
    segs = tube_centrelines(tube)
    # The trunk runs on past the junction so the outer elbow has no gap; its bore
    # (used to cut other tubes' tiles) runs on with it.
    ext_len = r_in + wall
    bores = [(segs[0][0], segs[0][1], segs[0][2] + ext_len)] + segs[1:]
    tiles = []
    for k, (start, d, length) in enumerate(segs):
        ext = ext_len if k == 0 else 0.0
        e1 = _unit(np.cross(d, [0.0, 1.0, 0.0]) if abs(d[1]) < 0.9 else np.cross(d, [1, 0, 0]))
        e2 = np.cross(d, e1)
        n_rings = int(math.ceil((length + ext) / seg_len))
        for r in range(n_rings):
            s = (r + 0.5) * seg_len
            for t in range(n):
                th = 2 * math.pi * t / n
                radial = math.cos(th) * e1 + math.sin(th) * e2
                c = start + s * d + r_mid * radial
                inner = start + s * d + r_in * radial
                if any(_dist_to_segment(inner, s2, d2, l2) < r_in - 1e-4
                       for j, (s2, d2, l2) in enumerate(bores) if j != k):
                    continue
                if k == 0 and s > length and not any(
                        _dist_to_segment(c, s2, d2, l2) < r_in + wall
                        for s2, d2, l2 in segs[1:]):
                    continue
                tangent = np.cross(d, radial)
                rot = np.column_stack([radial, tangent, d])
                quat = np.empty(4)
                mujoco.mju_mat2Quat(quat, rot.flatten())
                tiles.append((c, quat, [0.5 * wall, half_w, 0.5 * seg_len]))
    return tiles


def build_model(cfg):
    """Compile the scene; returns (MjModel, info dict)."""
    tube, tether, tip, feeder, cam = (cfg[k] for k in ('tube', 'tether', 'tip', 'feeder', 'camera'))
    segs = tube_centrelines(tube)
    start, axis, trunk_len = segs[0]

    # Tether base so that, at zero insertion, the tip magnet centre is 40 mm inside the trunk.
    tip_extra = tip['body_length'] + 0.5 * tip['magnet_thickness']
    base = start + 0.040 * axis - (tether['length'] + tip_extra) * axis
    # Rotate the cable's local +x onto the trunk axis.
    quat = np.empty(4)
    mujoco.mju_quatZ2Vec(quat, axis)            # z -> axis
    q_x2z = np.array([math.cos(-math.pi / 4), 0.0, math.sin(-math.pi / 4), 0.0])  # x -> z
    q = np.empty(4)
    mujoco.mju_mulQuat(q, quat, q_x2z)

    tiles = _wall_tiles(tube)
    tile_xml = '\n'.join(
        f'<geom class="wall" pos="{c[0]:.6f} {c[1]:.6f} {c[2]:.6f}" '
        f'quat="{qq[0]:.6f} {qq[1]:.6f} {qq[2]:.6f} {qq[3]:.6f}" '
        f'size="{s[0]:.6f} {s[1]:.6f} {s[2]:.6f}"/>' for c, qq, s in tiles)

    mags = '\n'.join(
        f'''<body name="magnet{i + 1}" pos="{p[0]} {p[1]} {p[2]}">
          <joint name="magnet{i + 1}" type="hinge" axis="0 0 -1" damping="0"/>
          <geom class="rego" type="cylinder" size="0.035 0.03" rgba="0.6 0.6 0.65 1"/>
          <geom class="rego" type="box" pos="0.018 0 0" size="0.017 0.034 0.031" rgba="0.8 0.15 0.15 1"/>
        </body>''' for i, p in enumerate(MAGNET_POSITIONS))

    n = tether['segments']
    chain_xml = _chain_xml(tether)
    cam_rows = cam['height']
    fovy_m = cam_rows / (cam['px_per_mm'] * 1000.0)
    junction = np.asarray(tube['junction'])
    cam_pos = junction + np.array([0.0, cam['distance'], 0.0])
    gx, gy, gz = cfg['sim']['gravity']
    xml = f"""
<mujoco model="hybnetic_ytube">
  <compiler autolimits="true"/>
  <option timestep="{cfg['sim']['timestep']}" gravity="{gx} {gy} {gz}" integrator="implicitfast"
          cone="pyramidal" noslip_iterations="0"/>
  <size memory="64M"/>
  <visual>
    <global offwidth="{max(cam['width'], 1280)}" offheight="{max(cam['height'], 720)}"/>
    <headlight ambient="0.55 0.55 0.55" diffuse="0.45 0.45 0.45" specular="0 0 0"/>
    <quality shadowsize="0"/>
  </visual>
  <default>
    <default class="wall">
      <geom type="box" rgba="0.75 0.85 0.95 0.12" friction="{tube['friction']} 0.005 0.0001"
            contype="1" conaffinity="0" condim="3" solref="0.002 1" margin="0.0002"/>
    </default>
    <default class="rego"><geom contype="0" conaffinity="0" group="2"/></default>
  </default>
  <worldbody>
    <geom name="backdrop" type="plane" size="0.3 0.3 0.01" pos="0 -0.03 0" zaxis="0 1 0"
          rgba="0.97 0.97 0.97 1" contype="0" conaffinity="0"/>
    <camera name="tracker" mode="fixed" pos="{cam_pos[0]} {cam_pos[1]} {cam_pos[2]}"
            xyaxes="0 0 -1 -1 0 0" projection="orthographic" fovy="{fovy_m}"/>
    <camera name="overview" pos="0 1.25 0" xyaxes="0 0 -1 -1 0 0" fovy="36"/>
    {tile_xml}
    {mags}
    <body name="feeder" pos="{base[0]} {base[1]} {base[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}">
      <joint name="insert" type="slide" axis="1 0 0" damping="{feeder['slide_damping']}" frictionloss="{feeder['slide_friction']}" range="-0.01 {feeder['max_insertion'] + 0.01}"/>
      <geom type="box" size="0.006 0.004 0.004" pos="-0.006 0 0" rgba="0.3 0.3 0.3 1" contype="0" conaffinity="0" mass="0.05"/>
      {chain_xml}
    </body>
  </worldbody>
  <actuator>
    <position name="insert" joint="insert" kp="{feeder['kp'] if feeder['mode'] == 'stage' else 0.0}" ctrlrange="-0.01 {feeder['max_insertion'] + 0.01}"/>
  </actuator>
</mujoco>"""
    spec = mujoco.MjSpec.from_string(xml)
    seg = tether['length'] / n
    last = spec.body(TIP_BODY)
    body_c = seg + 0.5 * tip['body_length']
    last.add_geom(name='tip_body', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                  size=[tip['body_radius'], 0.5 * tip['body_length'] - tip['body_radius'], 0],
                  pos=[body_c, 0, 0], quat=[math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0],
                  rgba=[0.1, 0.1, 0.1, 1], density=1200.0, contype=2, conaffinity=1,
                  friction=[tether['friction'], 0.005, 0.0001])
    mag_c = seg + tip['body_length'] + 0.5 * tip['magnet_thickness']
    # Red tape over the magnet, slightly emissive so it stays saturated seen
    # through the translucent tube (the tracker segments it by hue/saturation).
    spec.add_material(name='red_tape', rgba=[0.9, 0.02, 0.02, 1], emission=0.4)
    last.add_geom(name='tip_magnet', material='red_tape', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  size=[tip['magnet_outer_radius'], 0.5 * tip['magnet_thickness'], 0],
                  pos=[mag_c, 0, 0], quat=[math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0],
                  rgba=[0.85, 0.05, 0.05, 1], density=tip['magnet_density'], contype=2,
                  conaffinity=1, friction=[tether['friction'], 0.005, 0.0001])
    last.add_site(name='tip_magnet', pos=[mag_c, 0, 0], size=[0.0005, 0, 0], group=4)
    model = spec.compile()
    info = {'n_tiles': len(tiles), 'centrelines': segs, 'fovy_m': fovy_m}
    return model, info
