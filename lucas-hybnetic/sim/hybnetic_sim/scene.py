"""Build the MuJoCo model: tube phantom, tethered magnetic tip, feeder, REGO magnets."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .phantom import Phantom

# Magnet centres in the T frame, from field_models.MAGNET_POSITIONS.
MAGNET_POSITIONS = np.array([
    [0.337, 0.0, 0.105],
    [0.337, 0.0, -0.105],
    [-0.337, 0.0, 0.105],
    [-0.337, 0.0, -0.105],
])

TETHER_PREFIX = 'T'
TIP_BODY = f'{TETHER_PREFIX}B_last'

# Marker colours available on the sim magnet (paint, tape or LED).
MARKER_RGB = {
    'red': (0.9, 0.02, 0.02),
    'green': (0.05, 0.9, 0.1),
    'blue': (0.05, 0.2, 0.95),
    'yellow': (0.95, 0.85, 0.05),
}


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
    rgba = ' '.join(str(v) for v in tether['rgba'])
    geom = (f'<geom type="capsule" fromto="0 0 0 {seg} 0 0" size="{r}" rgba="{rgba}" '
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


def build_model(cfg):
    """Compile the scene; returns (MjModel, info dict)."""
    tether, tip, feeder, cam = (cfg[k] for k in ('tether', 'tip', 'feeder', 'camera'))
    ph_cfg = cfg['phantom']
    phantom = Phantom(cfg)
    start, axis = phantom.entry()

    # Tether base so that, at zero insertion, the tip magnet centre is 20 mm inside the entry.
    tip_extra = tip['body_length'] + 0.5 * tip['magnet_length']
    base = start + 0.020 * axis - (tether['length'] + tip_extra) * axis
    # Rotate the cable's local +x onto the entry direction.
    quat = np.empty(4)
    mujoco.mju_quatZ2Vec(quat, axis)            # z -> axis
    q_x2z = np.array([math.cos(-math.pi / 4), 0.0, math.sin(-math.pi / 4), 0.0])  # x -> z
    q = np.empty(4)
    mujoco.mju_mulQuat(q, quat, q_x2z)

    centres, quats, sizes = phantom.wall_tiles()
    tile_xml = '\n'.join(
        f'<geom class="wall" pos="{c[0]:.6f} {c[1]:.6f} {c[2]:.6f}" '
        f'quat="{qq[0]:.6f} {qq[1]:.6f} {qq[2]:.6f} {qq[3]:.6f}" '
        f'size="{sz[0]:.6f} {sz[1]:.6f} {sz[2]:.6f}"/>' for c, qq, sz in zip(centres, quats, sizes))
    r_out = phantom.r_in + phantom.wall
    plate = ph_cfg.get('plate_size')
    plate_xml = '' if not plate or not plate[0] else (
        f'<geom name="plate" type="box" size="{plate[1] / 2} 0.0015 {plate[0] / 2}" '
        f'pos="{ph_cfg["plate_centre"][0]} {-r_out - 0.0015} {ph_cfg["plate_centre"][1]}" '
        f'rgba="0.85 0.92 0.97 0.25" contype="0" conaffinity="0"/>')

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
    cam_pos = np.asarray(cam['centre'], float) + np.array([0.0, cam['distance'], 0.0])
    gx, gy, gz = cfg['sim']['gravity']
    # Oblique 3D view for videos: looks at side_cam.target from side_cam.offset.
    side_cam = cfg.get('side_camera', {'target': [0.0, 0.0, -0.01], 'offset': [-0.16, 0.22, -0.26], 'fovy': 32})
    tgt = np.asarray(side_cam['target'], float)
    side_pos = tgt + np.asarray(side_cam['offset'], float)
    zc = (side_pos - tgt) / np.linalg.norm(side_pos - tgt)
    xc = np.cross([0.0, 1.0, 0.0], zc)
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    side_xy = ' '.join(f'{v:.5f}' for v in np.concatenate([xc, yc]))
    xml = f"""
<mujoco model="hybnetic_ytube">
  <compiler autolimits="true"/>
  <option timestep="{cfg['sim']['timestep']}" gravity="{gx} {gy} {gz}" integrator="implicitfast"
          cone="pyramidal" noslip_iterations="0"/>
  <size memory="64M"/>
  <visual>
    <global offwidth="{max(cam['width'], 1280)}" offheight="{max(cam['height'], 720)}"/>
    <headlight ambient="0.5 0.5 0.5" diffuse="0.4 0.4 0.4" specular="0 0 0"/>
    <quality shadowsize="0"/>
  </visual>
  <default>
    <default class="wall">
      <geom type="box" rgba="{' '.join(str(v) for v in ph_cfg['rgba'])}" friction="{ph_cfg['friction']} 0.005 0.0001"
            contype="1" conaffinity="0" condim="3" solref="{ph_cfg.get('solref', [0.002, 1.0])[0]} {ph_cfg.get('solref', [0.002, 1.0])[1]}"/>
    </default>
    <default class="rego"><geom contype="0" conaffinity="0" group="2"/></default>
  </default>
  <worldbody>
    <geom name="backdrop" type="plane" size="0.3 0.3 0.01" pos="0 -0.03 0" zaxis="0 1 0"
          rgba="{' '.join(str(v) for v in cfg['camera']['background'])}" contype="0" conaffinity="0"/>
    <camera name="tracker" mode="fixed" pos="{cam_pos[0]} {cam_pos[1]} {cam_pos[2]}"
            xyaxes="0 0 -1 -1 0 0" projection="orthographic" fovy="{fovy_m}"/>
    <camera name="overview" pos="0 1.25 0" xyaxes="0 0 -1 -1 0 0" fovy="36"/>
    <camera name="side" pos="{side_pos[0]} {side_pos[1]} {side_pos[2]}" xyaxes="{side_xy}" fovy="{side_cam['fovy']}"/>
    <light name="key" pos="0.3 0.6 -0.4" dir="-0.3 -0.6 0.4" directional="true" diffuse="0.2 0.2 0.2" castshadow="false"/>
    {plate_xml}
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
    q_z2x = [math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0]
    fric = [tether['friction'], 0.005, 0.0001]
    if tip['body_length'] > 0:
        # Optional dark sleeve behind the magnet (e.g. heat-shrink) to give the tracker a long axis.
        last.add_geom(name='tip_body', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                      size=[tip['body_radius'], max(1e-4, 0.5 * tip['body_length'] - tip['body_radius']), 0],
                      pos=[seg + 0.5 * tip['body_length'], 0, 0], quat=q_z2x,
                      rgba=[0.1, 0.1, 0.1, 1], density=1200.0, contype=2, conaffinity=1, friction=fric)
    mag_c = seg + tip['body_length'] + 0.5 * tip['magnet_length']
    kw = {}
    rgba = list(tip['rgba'])
    if tip.get('marker', False):
        # Coloured paint/tape on the magnet, or a small LED when marker_emission is high.
        # Emission keeps the colour saturated when seen through the translucent tube.
        colour = MARKER_RGB[tip.get('marker_colour', 'red')]
        rgba = [*colour, 1.0]
        spec.add_material(name='tip_marker', rgba=rgba, emission=tip.get('marker_emission', 0.4))
        kw['material'] = 'tip_marker'
    last.add_geom(name='tip_magnet', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  size=[tip['magnet_radius'], 0.5 * tip['magnet_length'], 0],
                  pos=[mag_c, 0, 0], quat=q_z2x, rgba=rgba,
                  density=tip['magnet_density'], contype=2, conaffinity=1, friction=fric, **kw)
    last.add_site(name='tip_magnet', pos=[mag_c, 0, 0], size=[0.0005, 0, 0], group=4)
    model = spec.compile()
    info = {'n_tiles': len(centres), 'phantom': phantom, 'fovy_m': fovy_m,
            'side_target': tgt, 'side_offset': side_pos - tgt}
    return model, info
