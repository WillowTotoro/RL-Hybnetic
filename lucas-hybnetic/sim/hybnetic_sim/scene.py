"""Build the MuJoCo model: tube phantom, tethered magnetic tip, feeder, REGO magnets."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .phantom import make_phantom

# Magnet centres in the T frame, from field_models.MAGNET_POSITIONS.
MAGNET_POSITIONS = np.array([
    [0.337, 0.0, 0.105],
    [0.337, 0.0, -0.105],
    [-0.337, 0.0, 0.105],
    [-0.337, 0.0, -0.105],
])

TETHER_PREFIX = 'T'
LESION_RING = 16      # boxes that make a narrowing (stenosis) band
LESION_ROUGH = 24     # small spheres that make a rough patch
LESION_BLOB = 8       # flat discs that make a bleeding spot (held-out finding, colon_lesions.py)
LESION_MASS = 16      # spheres that make a raised mass with a sunken centre (held-out finding)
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
            f'damping="{tether["damping"]}" armature="{tether.get('armature', 1e-8)}"/>')
        xml += f'<body name="{name}" pos="{pos}">{joint}{geom}'
    return xml + '</body>' * n


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _add_tip_camera(spec, body, front, tc):
    """Forward-looking camera and LED on the front face of the tip magnet.

    The tether's local +x points toward the tip. A MuJoCo camera looks along its -z, with
    +y up, so the camera frame (x, y, z) = (body z, body y, -body x).
    """
    rot = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, rot.flatten())
    pos = [front + tc.get('offset', 0.0003), 0, 0]
    body.add_camera(name='tip', pos=pos, quat=q, fovy=tc.get('fovy', 100.0))
    light = body.add_light(name='tip_led', pos=pos, dir=[1, 0, 0])
    light.cutoff = tc.get('led_cutoff_deg', 70.0)
    light.exponent = 2.0
    light.attenuation = tc.get('led_attenuation', [0.2, 0.0, 4000.0])
    light.diffuse = [tc.get('led_intensity', 1.0)] * 3
    light.ambient = [0.0] * 3
    light.specular = [0.15] * 3
    light.castshadow = False
    light.active = False                     # switched on only while rendering the tip view


def build_model(cfg):
    """Compile the scene; returns (MjModel, info dict)."""
    tether, tip, feeder, cam = (cfg[k] for k in ('tether', 'tip', 'feeder', 'camera'))
    ph_cfg = cfg['phantom']
    phantom = make_phantom(cfg)
    start, axis = phantom.entry()

    # Tether base so that, at zero insertion, the tip magnet centre is 20 mm inside the entry.
    shell_r, shell_l = tip.get('shell_radius', 0.0), tip.get('shell_length', 0.0)
    has_shell = shell_r > 0
    tip_extra = tip['body_length'] + 0.5 * (shell_l if has_shell else tip['magnet_length'])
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
    tile_xml += '\n' + phantom.extra_geoms_xml()
    if ph_cfg.get('bench', False):
        # Smooth bench outside the entry, level with the bore floor, for the cable waiting to go in.
        half = 0.5 * tether['length'] + 0.02
        c = start - (half + 0.001) * axis + np.array([0.0, -phantom.r_in - 0.0052, 0.0])
        tile_xml += (f'<geom name="bench" type="box" size="{half} 0.005 0.05" pos="{c[0]} {c[1]} {c[2]}" '
                     f'quat="{q[0]} {q[1]} {q[2]} {q[3]}" rgba="0 0 0 0" contype="1" conaffinity="0" '
                     f'condim="1" priority="1"/>')
    r_out = phantom.r_in + phantom.wall
    plate = ph_cfg.get('plate_size')
    off = ph_cfg.get('offset', [0.0, 0.0])
    plate_xml = '' if not plate or not plate[0] else (
        f'<geom name="plate" type="box" size="{plate[1] / 2} 0.0015 {plate[0] / 2}" '
        f'pos="{ph_cfg["plate_centre"][0] + off[0]} {-r_out - 0.0015} {ph_cfg["plate_centre"][1] + off[1]}" '
        f'euler="0 {-ph_cfg.get("rotation_deg", 0.0)} 0" '
        f'rgba="0.85 0.92 0.97 0.25" contype="0" conaffinity="0"/>')

    # The 4 REGO permanent magnets at real size (URDF: cylinder r 77 mm, 108 mm long),
    # spinning about T-frame z. Visual only (no contact); their angles are written from
    # the commanded/rate-limited magnet angles every step. Red half = north side, which
    # points along the body's +x at angle 0.
    mags = '\n'.join(
        f'''<body name="magnet{i + 1}" pos="{p[0]} {p[1]} {p[2]}">
          <joint name="magnet{i + 1}" type="hinge" axis="0 0 -1" damping="0"/>
          <geom class="rego" type="mesh" mesh="half_magnet" rgba="0.85 0.12 0.12 1" mass="0.1"/>
          <geom class="rego" type="mesh" mesh="half_magnet" euler="0 0 180" rgba="0.15 0.3 0.8 1" mass="0.1"/>
          <geom class="rego" type="cylinder" size="0.012 0.062" rgba="0.75 0.75 0.78 1" mass="0.01"/>
        </body>''' for i, p in enumerate(MAGNET_POSITIONS))
    # REGO head: two side housings around the magnet pairs, joined by a bridge on the
    # -Y side, under the plate, so the overhead tracking camera's view stays clear.
    # Visual only; the coil (brown) is drawn but off.
    head = '''
    <geom class="rego" type="box" pos="0.337 0 0" size="0.095 0.11 0.22" rgba="0.55 0.57 0.6 0.18"/>
    <geom class="rego" type="box" pos="-0.337 0 0" size="0.095 0.11 0.22" rgba="0.55 0.57 0.6 0.18"/>
    <geom class="rego" type="box" pos="0 -0.13 0" size="0.43 0.02 0.2" rgba="0.55 0.57 0.6 1"/>
    <geom class="rego" type="cylinder" pos="0 -0.2 0" euler="90 0 0" size="0.09 0.05" rgba="0.72 0.5 0.25 1"/>'''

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
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.95 0.95 0.97" rgb2="0.75 0.78 0.82" width="64" height="64"/>
    <mesh name="half_magnet" vertex="0.00000 -0.07700 -0.05400 0.00000 -0.07700 0.05400 0.01005 -0.07634 -0.05400 0.01005 -0.07634 0.05400 0.01993 -0.07438 -0.05400 0.01993 -0.07438 0.05400 0.02947 -0.07114 -0.05400 0.02947 -0.07114 0.05400 0.03850 -0.06668 -0.05400 0.03850 -0.06668 0.05400 0.04687 -0.06109 -0.05400 0.04687 -0.06109 0.05400 0.05445 -0.05445 -0.05400 0.05445 -0.05445 0.05400 0.06109 -0.04687 -0.05400 0.06109 -0.04687 0.05400 0.06668 -0.03850 -0.05400 0.06668 -0.03850 0.05400 0.07114 -0.02947 -0.05400 0.07114 -0.02947 0.05400 0.07438 -0.01993 -0.05400 0.07438 -0.01993 0.05400 0.07634 -0.01005 -0.05400 0.07634 -0.01005 0.05400 0.07700 0.00000 -0.05400 0.07700 0.00000 0.05400 0.07634 0.01005 -0.05400 0.07634 0.01005 0.05400 0.07438 0.01993 -0.05400 0.07438 0.01993 0.05400 0.07114 0.02947 -0.05400 0.07114 0.02947 0.05400 0.06668 0.03850 -0.05400 0.06668 0.03850 0.05400 0.06109 0.04687 -0.05400 0.06109 0.04687 0.05400 0.05445 0.05445 -0.05400 0.05445 0.05445 0.05400 0.04687 0.06109 -0.05400 0.04687 0.06109 0.05400 0.03850 0.06668 -0.05400 0.03850 0.06668 0.05400 0.02947 0.07114 -0.05400 0.02947 0.07114 0.05400 0.01993 0.07438 -0.05400 0.01993 0.07438 0.05400 0.01005 0.07634 -0.05400 0.01005 0.07634 0.05400 0.00000 0.07700 -0.05400 0.00000 0.07700 0.05400"/>
  </asset>
  <default>
    <default class="wall">
      <geom type="box" rgba="{' '.join(str(v) for v in ph_cfg['rgba'])}" friction="{ph_cfg['friction']} 0.005 0.0001"
            contype="1" conaffinity="0" condim="3" solref="{ph_cfg.get('solref', [0.002, 1.0])[0]} {ph_cfg.get('solref', [0.002, 1.0])[1]}"/>
    </default>
    <default class="rego"><geom contype="0" conaffinity="0" group="2"/></default>
  </default>
  <worldbody>
    <geom name="backdrop" type="box" size="0.21 0.004 0.27" pos="0 -0.034 0.02"
          rgba="{' '.join(str(v) for v in cfg['camera']['background'])}" contype="0" conaffinity="0"/>
    <camera name="tracker" mode="fixed" pos="{cam_pos[0]} {cam_pos[1]} {cam_pos[2]}"
            xyaxes="0 0 -1 -1 0 0" projection="orthographic" fovy="{fovy_m}"/>
    <camera name="overview" pos="0 1.25 0" xyaxes="0 0 -1 -1 0 0" fovy="36"/>
    <camera name="rig" pos="-0.5 0.62 -0.6" xyaxes="-0.7682 0.0000 0.6402 0.3980 0.7832 0.4776" fovy="45"/>
    <camera name="side" pos="{side_pos[0]} {side_pos[1]} {side_pos[2]}" xyaxes="{side_xy}" fovy="{side_cam['fovy']}"/>
    <light name="key" pos="0.3 0.6 -0.4" dir="-0.3 -0.6 0.4" directional="true" diffuse="0.2 0.2 0.2" castshadow="false"/>
    {plate_xml}
    {tile_xml}
    {mags}
    {head}
    <body name="feeder" pos="{base[0]} {base[1]} {base[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}">
      <joint name="insert" type="slide" axis="1 0 0" damping="{feeder['slide_damping']}" frictionloss="{feeder['slide_friction']}" range="-0.01 {feeder['max_insertion'] + 0.01}"/>
      <geom type="box" size="0.006 0.004 0.004" pos="-0.006 0 0" rgba="0.3 0.3 0.3 1" contype="0" conaffinity="0" mass="{feeder.get('carriage_mass', 0.05)}"/>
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
    half_front = 0.5 * (shell_l if has_shell else tip['magnet_length'])
    mag_c = seg + tip['body_length'] + half_front
    kw = {}
    rgba = list(tip['rgba'])
    if tip.get('marker', False):
        rgba = [0.85, 0.05, 0.05, 1.0]
        # Red paint/tape on the magnet, slightly emissive so it stays saturated in the tube.
        spec.add_material(name='red_tape', rgba=[0.9, 0.02, 0.02, 1], emission=0.4)
        kw['material'] = 'red_tape'
    last.add_geom(name='tip_magnet', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  size=[tip['magnet_radius'], 0.5 * tip['magnet_length'], 0],
                  pos=[mag_c, 0, 0], quat=q_z2x, rgba=rgba,
                  density=tip['magnet_density'], contype=0 if has_shell else 2,
                  conaffinity=0 if has_shell else 1, friction=fric, **kw)
    if has_shell:
        # Rigid round-ended capsule around the magnet (camera, potting); it makes the contact.
        v_mag = math.pi * tip['magnet_radius'] ** 2 * tip['magnet_length']
        v_shell = math.pi * shell_r ** 2 * (shell_l - 2 * shell_r) + 4 / 3 * math.pi * shell_r ** 3
        last.add_geom(name='tip_shell', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                      size=[shell_r, max(1e-4, 0.5 * shell_l - shell_r), 0],
                      pos=[mag_c, 0, 0], quat=q_z2x, rgba=tip.get('shell_rgba', [0.2, 0.45, 0.8, 0.55]),
                      mass=tip.get('shell_density', 1200.0) * (v_shell - v_mag) + tip.get('camera_mass', 0.0),
                      contype=2, conaffinity=1, friction=fric)
    last.add_site(name='tip_magnet', pos=[mag_c, 0, 0], size=[0.0005, 0, 0], group=4)
    tc = cfg.get('tip_camera', {})
    if tc.get('enabled', False):
        _add_tip_camera(spec, last, mag_c + half_front, tc)
    for i in range(int(cfg.get('targets', {}).get('count', 0))):
        # Coloured beads for the search task; placed and coloured at reset (search_env.py).
        spec.worldbody.add_geom(name=f'target{i}', type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                size=[0.001, 0, 0], pos=[0, -1.0, 0], rgba=[1, 0, 0, 1],
                                contype=0, conaffinity=0, group=1)
        # Shape/texture lesions (search_env task='lesion'): visual only, no contact.
        hid = dict(pos=[0, -1.0, 0], rgba=[1, 1, 1, 0], contype=0, conaffinity=0, group=1)
        spec.worldbody.add_geom(name=f'les{i}_disc', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                size=[0.001, 0.00005, 0], **hid)
        for k in range(int(cfg['targets'].get('ring_parts', LESION_RING))):
            spec.worldbody.add_geom(name=f'les{i}_ring{k}', type=mujoco.mjtGeom.mjGEOM_BOX,
                                    size=[0.0005, 0.0005, 0.002], **hid)
        for k in range(LESION_ROUGH):
            spec.worldbody.add_geom(name=f'les{i}_rough{k}', type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                    size=[0.0004, 0, 0], **hid)
        for k in range(LESION_BLOB):
            spec.worldbody.add_geom(name=f'les{i}_blob{k}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                    size=[0.001, 0.00005, 0], **hid)
        for k in range(LESION_MASS):
            spec.worldbody.add_geom(name=f'les{i}_mass{k}', type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                    size=[0.0004, 0, 0], **hid)
    model = spec.compile()
    if tc.get('enabled', False):
        # Near clip is relative to the model extent (~0.5 m here); the camera sits mm from walls.
        model.vis.map.znear = tc.get('znear', 2e-4) / model.stat.extent
        model.vis.map.zfar = 2.0 / model.stat.extent
    info = {'n_tiles': len(centres), 'phantom': phantom, 'fovy_m': fovy_m,
            'side_target': tgt, 'side_offset': side_pos - tgt}
    return model, info
