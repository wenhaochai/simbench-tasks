"""Physics of the microwave (MuJoCo).  World frame = microwave frame: x along the front (to the
right seen from the robot), y into the oven, z up, origin at the front bottom left corner.

The door is only ever moved by forces MuJoCo computes:
  * hinge with dry friction and light damping,
  * a compressed spring plunger in the oven front that pushes on the back of the door,
  * a latch: a spring-loaded bar in the oven that sits in front of a ramped tooth on the door,
  * a sprung push button that lifts the latch bar through a lever with a little give and damping,
  * contact and friction with the solid parts of the robot hands and forearms.
The robot bodies are kinematic: their pose and velocity come from the recording, nothing else.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Rot

from robot import SIDES, SHAPE, gripper_parts

DT = 0.0005

PHYS = dict(
    door_mass=2.4,
    door_inertia=0.10,      # about the hinge, kg m^2
    door_friction=0.1392,    # hinge dry friction, N m
    door_damping=0.0050,
    door_max=2.0,           # mechanical end stop, rad
    edge_round=0.012,       # the free front edge of the door is rounded: trimmed from the collision box, m
    knuckle_w=0.042,        # half width of the gripper palm used for contact, m
    spring_k=474.0,         # plunger spring, N/m
    spring_travel=0.025,    # how far the plunger can follow the door, m
    spring_pre=0.005,       # preload left at full travel, m
    plunger_x=0.300,
    latch_x=0.315, latch_z=0.125,
    latch_gap=0.001,        # play between tooth and bar when latched, m
    door_over=0.012,        # over-travel of the hinge past flush (the door seals give), rad
    latch_engage=0.005,     # vertical overlap of bar and tooth, m
    latch_k=120.0, latch_preload=1.2,
    lever=1.5,              # bar lift per button travel
    latch_lag=0.10,         # the lever follows the button through a damped spring: time constant, s
    lever_k=3000.0,         # stiffness of that spring, N/m
    button_face=0.0171,     # y of the button face, m (fitted with latch_lag to the release time)
    button_k=250.0, button_preload=0.8,
    latch_damping=1.5, button_damping=3.0,
    hand_friction=0.48,
    finger_top=0.16965,     # reach of the finger pads used for contact, in the hand frame, m
                            # (calibrated tip 0.152 m; 18 mm more makes the push match the videos and leaves margin to latch)
)


def _mesh_xml(name, verts):
    v = ' '.join('%.6f' % a for a in np.asarray(verts).reshape(-1))
    return '<mesh name="%s" vertex="%s"/>' % (name, v)


def _unique(tris):
    return np.unique(np.round(tris.reshape(-1, 3), 6), axis=0)


def build_xml(geo, button_xz, P):
    """geo: door geometry dict (hx, hy, td, outline bounds)."""
    hx, hy, td = geo['hx'], geo['hy'], geo['td']
    x0, x1, z0, z1 = geo['bounds']
    meshes, kin = [], []
    S = dict(SHAPE, finger_top=P['finger_top'], knuckle_w=P['knuckle_w'])
    for side in SIDES:
        s = 1.0 if side == 'left' else -1.0
        parts = gripper_parts(0.0, S)
        palm = []
        for k, (name, tris, _) in enumerate(p for p in parts if p[0] == 'palm'):
            meshes.append(_mesh_xml('%s_palm%d' % (side, k), _unique(tris)))
            palm.append('<geom class="rob" type="mesh" mesh="%s_palm%d"/>' % (side, k))
        gx, gy = S['gx'], S['gy']
        palm.append('<geom class="rob" type="cylinder" pos="%f %f %f" size="%f %f"/>' %
                    (gx, gy, (S['wrist_z0'] - .004) / 2, S['wrist_r'], (-.004 - S['wrist_z0']) / 2))
        palm.append('<geom class="rob" type="box" pos="%f %f %f" size="%f %f %f"/>' %
                    (gx + S['cam_x'], s * S['cam_y'], S['cam_z'], S['cam_sx'], S['cam_sy'], S['cam_sz']))
        kin.append(('%s_hand' % side, ''.join(palm)))
        fingers = [t for n, t, _ in parts if n == 'finger']
        for k, tris in enumerate(fingers):
            meshes.append(_mesh_xml('%s_finger%d' % (side, k), _unique(tris)))
            kin.append(('%s_finger%d' % (side, k), '<geom class="rob" type="mesh" mesh="%s_finger%d"/>' % (side, k)))
        # forearm: the only other part that can reach the door
        kin.append(('%s_fore' % side,
                    '<geom class="rob" type="capsule" fromto="-0.34 0 0.178 -0.57 0 0.178" size="0.038"/>'))

    robot_xml = ''.join(
        '<body name="%s" gravcomp="1" pos="0 %f -2"><freejoint name="%s"/>'
        '<inertial pos="0 0 0" mass="200" diaginertia="5 5 5"/>%s</body>' % (n, 0.5 * i, n, g)
        for i, (n, g) in enumerate(kin))

    # ----- door
    x1 = x1 - P['edge_round']
    w = x1 - x0; h = z1 - z0
    cx = (x0 + x1) / 2 - hx; cy = td / 2 - hy; cz = (z0 + z1) / 2
    m = P['door_mass']
    izz = P['door_inertia'] - m * (cx ** 2 + cy ** 2)
    izz = max(izz, 0.004)
    door_geom = ('<geom class="door" type="box" pos="%f %f %f" size="%f %f %f"/>' %
                 (cx, cy, cz, w / 2, td / 2, h / 2))
    # latch geometry, door closed
    r_bar = 0.003
    y_bar = td + 0.007
    y_catch = y_bar + r_bar + P['latch_gap']
    z_top = P['latch_z']
    z_base = z_top - 0.009
    z_bar = z_top - P['latch_engage'] + r_bar
    lx = P['latch_x']
    tooth = [[sx, y, z] for sx in (-0.006, 0.006)
             for y, z in ((y_catch, z_base), (y_catch, z_top), (y_catch + 0.011, z_base))]
    tooth = np.array(tooth) + [lx - hx, -hy, 0]
    meshes.append(_mesh_xml('tooth', tooth))

    latch_ref = -P['latch_preload'] / P['latch_k']
    button_ref = -P['button_preload'] / P['button_k']
    q_ref = P['spring_travel'] + P['spring_pre']
    bx, bz = button_xz
    # button -> lever (sprung, damped) -> latch bar.  The lever only pushes the bar up, so the bar stays
    # free to ride over the tooth when the door is closed.
    xml = """
<mujoco>
  <compiler angle="radian" autolimits="true"/>
  <option timestep="%(dt)f" integrator="implicitfast" cone="elliptic" iterations="60"/>
  <default>
    <default class="rob"><geom contype="2" conaffinity="5" friction="%(mu)f 0.005 0.0001" condim="3"
        solref="0.004 1" solimp="0.95 0.99 0.001" priority="1"/></default>
    <default class="door"><geom contype="1" conaffinity="10" friction="0.2 0.005 0.0001"
        solref="0.003 1" solimp="0.95 0.99 0.001"/></default>
  </default>
  <asset>%(meshes)s</asset>
  <worldbody>
    <body name="door" pos="%(hx)f %(hy)f 0">
      <joint name="hinge" type="hinge" axis="0 0 -1" range="%(dmin)f %(dmax)f" frictionloss="%(df)f" damping="%(dd)f"
             solreflimit="0.004 1" solreffriction="0.002 1" solimpfriction="0.99 0.999 0.001"/>
      <inertial pos="%(cx)f %(cy)f %(cz)f" mass="%(m)f" diaginertia="%(ixx)f %(iyy)f %(izz)f"/>
      %(door_geom)s
      <geom name="tooth" type="mesh" mesh="tooth" contype="16" conaffinity="32" friction="0.08 0.001 0.0001"
            solref="0.002 1" solimp="0.97 0.995 0.0005"/>
    </body>
    <body name="plunger" pos="%(px)f %(py)f %(pz)f">
      <joint name="plunger" type="slide" axis="0 -1 0" range="-0.008 %(travel)f" stiffness="%(k)f"
             springref="%(qref)f" damping="1.0" solreflimit="0.002 1"/>
      <geom type="sphere" size="0.005" mass="0.02" contype="8" conaffinity="1" friction="0.05 0.001 0.0001"
            solref="0.003 1"/>
    </body>
    <body name="latch" pos="%(lx)f %(yb)f %(zb)f">
      <joint name="latch" type="slide" axis="0 0 1" range="0 0.012" stiffness="%(lk)f" springref="%(lref)f"
             damping="%(ld)f" solreflimit="0.002 1"/>
      <geom type="capsule" fromto="-0.009 0 0 0.009 0 0" size="%(rb)f" mass="0.01" contype="32" conaffinity="16"
            solref="0.002 1" solimp="0.97 0.995 0.0005" friction="0.08 0.001 0.0001"/>
    </body>
    <body name="button" pos="%(bx)f %(by)f %(bz)f">
      <joint name="button" type="slide" axis="0 1 0" range="0 0.008" stiffness="%(bk)f" springref="%(bref)f"
             damping="%(bd)f" solreflimit="0.002 1"/>
      <geom type="box" size="0.024 0.004 0.011" mass="0.01" contype="4" conaffinity="2"/>
    </body>
    <body name="lever" pos="0 0.35 0.1">
      <joint name="lever" type="slide" axis="0 0 1" range="0 0.012" damping="%(leverd)f" solreflimit="0.002 1"/>
      <inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>
    </body>
    %(robot)s
  </worldbody>
  <tendon>
    <fixed name="linkage" stiffness="%(leverk)f" springlength="0">
      <joint joint="lever" coef="1"/><joint joint="button" coef="-%(lever)f"/>
    </fixed>
    <fixed name="pickup" range="0 1" solreflimit="0.002 1" solimplimit="0.95 0.99 0.001">
      <joint joint="latch" coef="1"/><joint joint="lever" coef="-1"/>
    </fixed>
  </tendon>
</mujoco>""" % dict(
        dt=DT, mu=P['hand_friction'], meshes=''.join(meshes), hx=hx, hy=hy, dmax=P['door_max'], dmin=-P['door_over'],
        df=P['door_friction'], dd=P['door_damping'], cx=cx, cy=cy, cz=cz, m=m,
        ixx=m * (h ** 2 + td ** 2) / 12, iyy=m * (w ** 2 + h ** 2) / 12, izz=izz, door_geom=door_geom,
        px=P['plunger_x'], py=td + 0.005, pz=0.055, travel=P['spring_travel'], k=P['spring_k'], qref=q_ref,
        lx=lx, yb=y_bar, zb=z_bar, lk=P['latch_k'], lref=latch_ref, ld=P['latch_damping'], bd=P['button_damping'], rb=r_bar,
        bx=bx, by=P['button_face'] + 0.004, bz=bz, bk=P['button_k'], bref=button_ref,
        robot=robot_xml, lever=P['lever'], leverk=P['lever_k'], leverd=P['latch_lag'] * P['lever_k'])
    return xml, [n for n, _ in kin]


def _interp_rot(t, rots, ts):
    """Spherical interpolation of a sequence of rotation matrices."""
    r = Rot.from_matrix(rots)
    if len(t) == 1:
        return r[np.zeros(len(ts), int)]
    i = np.clip(np.searchsorted(t, ts, 'right') - 1, 0, len(t) - 2)
    a = np.clip((ts - t[i]) / (t[i + 1] - t[i]), 0, 1)
    d = (r[:-1].inv() * r[1:]).as_rotvec()
    return r[i] * Rot.from_rotvec(d[i] * a[:, None])


def body_trajectories(names, arms, motion, mw_R, mw_t, ts):
    """Pose of every kinematic body in the microwave frame at the times ts."""
    t = motion['t']
    poses = {n: ([], []) for n in names}
    for f in range(len(t)):
        for side in SIDES:
            R, p = arms.hand(side, motion['hand_' + side][f], motion['hand_rot_' + side][f])
            R = mw_R.T @ R; p = mw_R.T @ (p - mw_t)
            o = np.clip(motion['gripper_' + side][f] / 1001.0, 0, 1)
            L = arms.links(side, motion['joints_' + side][f])[5]
            for n, rr, pp in ((side + '_hand', R, p),
                              (side + '_finger0', R, p - R[:, 0] * 0.040 * o),
                              (side + '_finger1', R, p + R[:, 0] * 0.040 * o),
                              (side + '_fore', mw_R.T @ L[0], mw_R.T @ (L[1] - mw_t))):
                poses[n][0].append(rr); poses[n][1].append(pp)
    out = {}
    for n in names:
        R = np.array(poses[n][0]); p = np.array(poses[n][1])
        pos = np.stack([np.interp(ts, t, p[:, k]) for k in range(3)], 1)
        rot = _interp_rot(t, R, ts)
        vel = np.zeros_like(pos); vel[:-1] = (pos[1:] - pos[:-1]) / DT
        ang = np.zeros_like(pos); ang[:-1] = (rot[:-1].inv() * rot[1:]).as_rotvec() / DT  # body frame
        quat = rot.as_quat()[:, [3, 0, 1, 2]]
        out[n] = (pos, quat, vel, ang)
    return out


def simulate(geo, button_xz, arms, motion, mw_R, mw_t, params=None, log=False):
    """Run once from the first to the last frame.  Returns the hinge angle at every frame."""
    P = dict(PHYS, **(params or {}))
    xml, names = build_xml(geo, button_xz, P)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    t = np.asarray(motion['t'], float) - motion['t'][0]
    motion = dict(motion, t=t)
    nstep = int(round(t[-1] / DT)) + 1
    ts = np.arange(nstep) * DT
    traj = body_trajectories(names, arms, motion, mw_R, mw_t, ts)

    jid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names + ['hinge', 'latch', 'button', 'plunger']}
    qa = np.concatenate([np.arange(m.jnt_qposadr[jid[n]], m.jnt_qposadr[jid[n]] + 7) for n in names])
    va = np.concatenate([np.arange(m.jnt_dofadr[jid[n]], m.jnt_dofadr[jid[n]] + 6) for n in names])
    Q = np.concatenate([np.concatenate(traj[n][:2], 1) for n in names], 1)
    V = np.concatenate([np.concatenate(traj[n][2:], 1) for n in names], 1)
    q_h, q_l, q_b, q_p = (m.jnt_qposadr[jid[n]] for n in ('hinge', 'latch', 'button', 'plunger'))

    # start: door closed and latched, plunger compressed against it.  Let the mechanism settle
    # with the robot held at its first pose.
    d.qpos[q_h] = P['latch_gap'] / P['latch_x']
    d.qpos[q_p] = 0.0
    for _ in range(int(0.15 / DT)):
        d.qpos[qa] = Q[0]; d.qvel[va] = 0
        mujoco.mj_step(m, d)
    frame_step = np.clip(np.round(t / DT).astype(int), 0, nstep - 1)
    theta = np.zeros(len(t))
    hist = []
    k = 0
    for i in range(nstep):
        while k < len(t) and frame_step[k] == i:
            theta[k] = d.qpos[q_h]; k += 1
        d.qpos[qa] = Q[i]; d.qvel[va] = V[i]
        mujoco.mj_step(m, d)
        if log and i % 100 == 0:
            hist.append((i * DT, float(d.qpos[q_h]), float(d.qpos[q_l]), float(d.qpos[q_b]), float(d.qpos[q_p]), d.ncon))
    theta[k:] = d.qpos[q_h]
    if not np.all(np.isfinite(theta)):
        raise RuntimeError('simulation diverged')
    return (theta, hist) if log else theta
