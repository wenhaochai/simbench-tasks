"""MuJoCo model of the scene and the forward simulation.

The robot links are moved exactly along the recorded joint angles (position and
velocity are set on every step).  The foam piece is a free rigid body; nothing
touches it except gravity and the contact/friction forces MuJoCo computes.
"""
import numpy as np
import mujoco
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as Rot
from model import AXES, PTS, HAND0, base_pose, finger_shape, robot_parts, foam_cuboids, table_scaled

SIDES = ('left', 'right')


def _fmt(v):
    return ' '.join('%.6g' % x for x in np.ravel(v))


def build(prm, opening0, moving_fingers=False):
    zt = prm['z_table']
    size = table_scaled(zt) * prm['size_scale']
    tc, mu_t, mu_g = prm['timeconst'], prm['mu_table'], prm['mu_grip']
    tct = prm['timeconst_table']
    mu_f = prm['mu_finger']
    # contact impedance of the robot on the soft foam: rises with penetration
    imp = f"{prm['dmin']:.4g} 0.95 {prm['soft_width']:.5g} 0.5 2"
    assets, arms = [], []
    for side in SIDES:
        pos, yaw = base_pose(side, prm)
        geoms = {i: [] for i in range(7)}
        parts = robot_parts(side, 0.0 if moving_fingers else opening0)
        fingers = []
        for k, (link, V, col, collides) in enumerate(parts):
            if not collides:
                continue
            is_finger = len(V) == 12 and link == 6
            if is_finger:
                V = finger_shape(V, prm)
            name = f'{side}_{k}'
            assets.append(f'<mesh name="{name}" vertex="{_fmt(V)}"/>')
            geom = (f'<geom type="mesh" mesh="{name}" contype="4" conaffinity="1" priority="1" '
                    f'friction="{mu_f if is_finger else mu_g} 0.005 0.0001" solref="{tc} 1" solimp="{imp}" '
                    f'condim="4" mass="0.05"/>')
            if is_finger and moving_fingers:
                # the finger slides sideways in the wrist as the recorded opening says
                d = 1 if V[:, 1].mean() > HAND0[1] else -1
                fingers.append(f'<body name="{side}_f{len(fingers)}" gravcomp="1">'
                               f'<joint name="{side}_f{len(fingers)}" type="slide" axis="0 {d} 0" armature="50"/>'
                               f'{geom}</body>')
            else:
                geoms[link].append(geom)
        geoms[6] += fingers
        xml = ''
        for i in range(6, 0, -1):
            xml = (f'<body name="{side}{i}" gravcomp="1">'
                   f'<joint name="{side}{i}" type="hinge" axis="{_fmt(AXES[i-1])}" pos="{_fmt(PTS[i-1])}" '
                   f'armature="50"/>'
                   + ''.join(geoms[i]) + xml + '</body>')
        arms.append(f'<body name="{side}_base" pos="{_fmt(pos)}" axisangle="0 0 1 {yaw:.6f}">{xml}</body>')

    cub = foam_cuboids(*size, inner=prm.get('inner', (1.0, 1.0, 1.0)))
    vol = sum(8 * c[3] * c[4] * c[5] for c in cub)
    dens = prm['mass'] / vol
    foam = ''.join(
        f'<geom type="box" pos="{_fmt(c[:3])}" size="{_fmt(c[3:])}" density="{dens:.4f}" contype="1" '
        f'conaffinity="0" friction="0.001 0.0001 0.0001"/>' for c in cub)
    xml = f'''<mujoco>
<compiler angle="radian"/>
<option timestep="{prm['dt']}" integrator="implicitfast" cone="elliptic" impratio="{prm['impratio']}">
<flag multiccd="enable" autoreset="disable"/></option>
<asset>{''.join(assets)}</asset>
<worldbody>
<geom name="table" type="plane" pos="0 0.3 {zt:.5f}" size="3 3 0.1" contype="2" conaffinity="1" priority="1"
      friction="{mu_t} 0.005 0.0001" solref="{tct} 1"/>
<body name="foam"><freejoint/>{foam}</body>
{''.join(arms)}
</worldbody></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml), size


def trajectory(robot, dt, moving_fingers=False):
    """joint angles and velocities of both arms at every physics step (with
    moving fingers, followed by the slide of each of the four fingers)"""
    t = np.asarray(robot['t'], float)
    t = t - t[0]
    ts = np.arange(int(round(t[-1] / dt)) + 1) * dt
    tu, iu = np.unique(t, return_index=True)          # ignore repeated time stamps
    q, qd = [], []
    for side in SIDES:
        f = PchipInterpolator(tu, robot['joints_' + side][iu], axis=0)
        q.append(f(ts))
        qd.append(f.derivative()(ts))
    if moving_fingers:
        for side in SIDES:
            f = PchipInterpolator(tu, np.clip(robot['gripper_' + side][iu], 0, None) / 2)
            q.append(np.repeat(f(ts)[:, None], 2, 1))
            qd.append(np.repeat(f.derivative()(ts)[:, None], 2, 1))
    return t, ts, np.concatenate(q, 1), np.concatenate(qd, 1)


def simulate(robot, init_xy_yaw, prm):
    """one forward run.  Returns (R, p) of the foam piece for every frame and
    the piece size used."""
    # the fingers only get their own joints if the recording ever opens them
    moving = max(np.max(robot['gripper_' + s]) for s in SIDES) > 4e-3
    model, size = build(prm, 0.0, moving)
    data = mujoco.MjData(model)
    t, ts, q, qd = trajectory(robot, model.opt.timestep, moving)
    names = [f'{s}{i}' for s in SIDES for i in range(1, 7)]
    if moving:
        names += [f'{s}_f{i}' for s in SIDES for i in range(2)]
    jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    qadr = np.array([model.jnt_qposadr[j] for j in jid])
    vadr = np.array([model.jnt_dofadr[j] for j in jid])
    fj = model.body_jntadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'foam')]
    fq, fv = model.jnt_qposadr[fj], model.jnt_dofadr[fj]

    x, y, yaw = init_xy_yaw
    data.qpos[fq:fq + 3] = [x, y, prm['z_table'] + size[2] / 2 + 2e-4]
    data.qpos[fq + 3:fq + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    data.qpos[qadr] = q[0]
    data.qvel[vadr] = qd[0]

    frame_step = np.round(t / model.opt.timestep).astype(int)
    Rs = np.zeros((len(t), 3, 3))
    ps = np.zeros((len(t), 3))
    k = 0
    for i in range(len(ts)):
        while k < len(t) and frame_step[k] == i:
            ps[k] = data.qpos[fq:fq + 3]
            w, a, b, c = data.qpos[fq + 3:fq + 7]
            # (a diverged state has no orientation: nothing is drawn for it)
            Rs[k] = Rot.from_quat([a, b, c, w]).as_matrix() if np.isfinite(w + a + b + c) else np.nan
            k += 1
        # the robot is put where the recording says, with its recorded velocity
        data.qpos[qadr] = q[i]
        data.qvel[vadr] = qd[i]
        mujoco.mj_step(model, data)
    return Rs, ps, size
