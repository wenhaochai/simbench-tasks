"""Rigid-body simulation (MuJoCo) of the block, the table and the gripper.

The robot is kinematic: its pose is written from the recording at every step. The fingers are
driven towards the recorded opening by actuators with limited force. The block is a free body;
nothing but gravity and the contacts with table and gripper acts on it.
"""
import numpy as np
import mujoco

import calib as C
import geom

U = 0.1          # robot unit -> metre

PARAMS = dict(
    mu_table=0.55,     # block on table
    mu_pad=0.34,        # block on finger pads
    squeeze=0.019,     # fingers are commanded this far inside the recorded opening (units)
    kp=3000.0,         # finger servo stiffness, N/m
    fmax=6.0,          # finger force limit, N
    mass=C.BLOCK_MASS,
    dt=0.001,
)


def _xml(p):
    v = geom.hex_vertices() * U
    verts = ' '.join(f'{a:.6f}' for a in v.ravel())
    hy, th, ph = C.PAD_HALF_DEPTH * U, C.PAD_THICK * U, C.PAD_HEIGHT * U
    contact = 'solref="0.004 1" solimp="0.95 0.99 0.001"'
    fingers = ''
    for name, s in (('right', 1), ('left', -1)):
        fingers += f'''
      <body name="{name}" gravcomp="1">
        <joint name="{name}_z" type="slide" axis="0 0 1" armature="100"/>
        <joint name="{name}_x" type="slide" axis="{s} 0 0" armature="0.05" damping="30"/>
        <geom type="box" size="{th/2} {hy} {ph/2}" pos="{s*th/2} {C.PAD_DY*U} {ph/2}" mass="0.05" contype="4" conaffinity="2"
              priority="1" condim="4" friction="{p['mu_pad']} 0.005 0.0001" {contact}/>
      </body>'''
    return f'''
<mujoco>
  <option timestep="{p['dt']}" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="5"/>
  <size memory="1M"/>
  <asset><mesh name="hex" vertex="{verts}"/></asset>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" pos="0 0 {C.TABLE_Z*U}" contype="1" conaffinity="2"
          priority="1" condim="4" friction="{p['mu_table']} 0.002 0.0001" {contact}/>
    <body name="block">
      <freejoint name="block"/>
      <geom name="block" type="mesh" mesh="hex" mass="{p['mass']}" contype="2" conaffinity="5" condim="4" {contact}/>
    </body>
    <body name="hand" gravcomp="1">
      <freejoint name="hand"/>
      <inertial pos="0 0 0.1" mass="1000" diaginertia="100 100 100"/>
      <geom type="box" size="0.04 0.022 0.009" pos="0 0 0.066" contype="4" conaffinity="2" {contact}/>
      <geom type="box" size="0.0535 0.025 0.0525" pos="-0.0005 0 0.1195" contype="4" conaffinity="2" {contact}/>{fingers}
    </body>
  </worldbody>
  <actuator>
    <position joint="right_x" kp="{p['kp']}" forcerange="{-p['fmax']} {p['fmax']}"/>
    <position joint="left_x" kp="{p['kp']}" forcerange="{-p['fmax']} {p['fmax']}"/>
  </actuator>
</mujoco>'''


def rest_pose(x, y, yaw):
    """Block standing on the table (position in units, quaternion)."""
    return (np.array([x, y, C.TABLE_Z + C.BLOCK_H / 2]),
            np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))


def simulate(motion, start_pos, start_quat, n_frames, params=None, fps=5.0):
    """One run from the first frame to the last. Returns the block and finger state per frame."""
    p = dict(PARAMS, **(params or {}))
    m = mujoco.MjModel.from_xml_string(_xml(p))
    d = mujoco.MjData(m)
    jq = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
    jv = lambda n: m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
    bq, bv = jq('block'), jv('block')
    hq, hv = jq('hand'), jv('hand')
    fx = [(jq(f'{s}_x'), jv(f'{s}_x')) for s in ('right', 'left')]
    fz = [(jq(f'{s}_z'), jv(f'{s}_z')) for s in ('right', 'left')]

    d.qpos[bq:bq + 3] = start_pos * U
    d.qpos[bq + 3:bq + 7] = start_quat

    steps_per_frame = int(round(1.0 / fps / p['dt']))
    dt = p['dt']

    def robot(frame):
        pos, quat, g = motion.at(frame)
        half, z0 = geom.finger_offsets(g)
        return pos * U, quat, half * U, z0 * U

    def set_kinematic(now, nxt):
        pos, quat, _, z0 = now
        d.qpos[hq:hq + 3] = pos
        d.qpos[hq + 3:hq + 7] = quat
        d.qvel[hv:hv + 3] = (nxt[0] - pos) / dt
        dq = np.zeros(3)
        mujoco.mju_subQuat(dq, nxt[1], quat)          # rotation from quat to nxt, local frame
        d.qvel[hv + 3:hv + 6] = dq / dt
        for q, v in fz:
            d.qpos[q] = z0
            d.qvel[v] = (nxt[3] - z0) / dt

    def command(r):
        d.ctrl[:] = max(r[2] - p['squeeze'] * U, 0.0)

    cur = robot(0.0)
    for q, v in fx:
        d.qpos[q] = cur[2]
    set_kinematic(cur, cur)
    command(cur)
    mujoco.mj_forward(m, d)

    out = []

    def record():
        q = d.qpos[bq + 3:bq + 7].copy()
        out.append(dict(pos=d.qpos[bq:bq + 3] / U, R=geom.quat2mat(q), quat=q,
                        half=float(np.mean([d.qpos[a] for a, _ in fx])) / U,
                        halves=np.array([d.qpos[a] for a, _ in fx]) / U))

    record()
    for i in range(1, n_frames):
        for k in range(steps_per_frame):
            frame = i - 1 + (k + 1) / steps_per_frame
            nxt = robot(frame)
            set_kinematic(cur, nxt)
            command(nxt)
            mujoco.mj_step(m, d)
            cur = nxt
        record()
    return out
