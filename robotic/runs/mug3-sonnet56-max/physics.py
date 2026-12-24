"""MuJoCo model of the scene. The arm and the gripper are driven by the recording; the mug is a free body
that only gravity, contact and friction move."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation, Slerp
import scene

PHYS = dict(
    timestep=0.001,
    mug_mass=0.07,            # kg
    grip_force=12.0,          # N per finger, the force the closed gripper presses with
    finger_friction=1.0, finger_torsion=0.03,
    table_friction=0.7,
    wood_friction=0.3,
    wall_coll=0.0045,         # collision thickness of the mug wall (m)
    handle_w=0.015, handle_th=0.0045,   # collision size of the handle bars (rounded edges of the real one)
    handle_D=0.0308,          # reach of the handle for collisions (the peg needs room to pass)
    n_wall=24,
)


def _fmt(a):
    return ' '.join(f'{v:.6g}' for v in np.ravel(a))


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def _box(c, h, R=np.eye(3), extra=''):
    return f'<geom type="box" pos="{_fmt(c)}" size="{_fmt(h)}" quat="{_fmt(_quat(R))}" {extra}/>\n'


def _mug_geoms(P):
    M = scene.MUG
    Rt, Rb, H = M['Rt'], M['Rb'], M['H']
    n, t = P['n_wall'], P['wall_coll']
    # volumes used to share the mass between wall, floor and handle
    Rm = (Rt + Rb) / 2
    wall_v = 2 * np.pi * (Rm - M['wall'] / 2) * M['wall'] * H
    floor_v = np.pi * Rb ** 2 * 0.004
    bars = scene.handle_bars(dict(M, w=P['handle_w'], th=P['handle_th'], D=P['handle_D']))
    hand_v = sum(8 * np.prod(h) * 0.6 for _, h, _ in bars)
    dens = P['mug_mass'] / (wall_v + floor_v + hand_v)
    out = []
    tilt = np.arctan((Rt - Rb) / H)
    zlo = 0.001
    hh = (H - zlo) / 2
    zc = zlo + hh
    Rc = Rb + (Rt - Rb) * zc / H - t / 2
    for k in range(n):
        a = 2 * np.pi * (k + 0.5) / n
        Ry = np.array([[np.cos(tilt), 0, np.sin(tilt)], [0, 1, 0], [-np.sin(tilt), 0, np.cos(tilt)]])
        R = scene.rotz(a) @ Ry
        half = (t / 2, (Rc + t / 2) * np.tan(np.pi / n), hh)
        out.append(_box((Rc * np.cos(a), Rc * np.sin(a), zc), half, R, f'mass="{dens * wall_v / n:.6g}"'))
    out.append(f'<geom type="cylinder" pos="0 0 0.003" size="{Rb - 0.0012:.5f} 0.003" mass="{dens * floor_v:.6g}"/>\n')
    for c, h, R in bars:
        out.append(_box(c, h, R, f'mass="{dens * 8 * np.prod(h) * 0.6:.6g}"'))
    return ''.join(out)


def _finger_xml(name, sx, P):
    F = scene.FINGER
    w = F['w'] / 2
    fr = f'priority="2" friction="{P["finger_friction"]} {P["finger_torsion"]} 0.0001" conaffinity="0"'
    s = f'<body name="{name}" pos="{scene.X0} 0 0" gravcomp="1">\n'
    s += (f'<joint name="j_{name}" type="slide" axis="{sx} 0 0" range="-0.0005 0.057" armature="0.1" '
          f'damping="5" solreflimit="0.004 1"/>\n')
    s += f'<inertial pos="{sx * 0.015} 0 0.17" mass="0.05" diaginertia="5e-5 5e-5 2e-5"/>\n'
    # flat gripping face, then the sloped back of the finger (thinner than drawn: the real one gives way)
    s += _box((sx * 0.0035, 0, 0.1815), (0.0035, w, 0.0465), extra=fr)
    s += _box((sx * 0.0025, 0, 0.2305), (0.0025, w, 0.0038), extra=fr)
    s += f'<geom type="mesh" mesh="back_{name}" {fr}/>\n'
    s += _box((sx * 0.0225, 0, 0.126), (0.0205, scene.MOUNT_W / 2, 0.022), extra=fr)
    s += '</body>\n'
    return s


def _back_mesh(name, sx):
    F = scene.FINGER
    w = F['w'] / 2 - 0.001
    prof = [(0.001, 0.140), (0.029, 0.140), (0.021, F['zm']), (F['u2'], F['tip'] - 0.001), (0.001, F['tip'] - 0.001)]
    V = [(sx * u, y, z) for y in (-w, w) for u, z in prof]
    return f'<mesh name="back_{name}" vertex="{_fmt(V)}"/>\n'


LINKS = (5, 6, 7)     # forearm and the two wrist links of scene.arm_capsules (the flange is the hand)


def build_xml(mug_pose, tree_pose, P):
    T = scene.TREE
    s = f'''<mujoco>
<compiler angle="radian" autolimits="true"/>
<option timestep="{P['timestep']}" integrator="implicitfast" cone="elliptic" impratio="10" iterations="60"
        noslip_iterations="4"><flag multiccd="enable"/></option>
<size memory="4M"/>
<default><geom condim="4" solref="0.003 1" solimp="0.95 0.99 0.001" friction="0.5 0.005 0.0001"/></default>
<asset>
{_back_mesh('p', 1)}{_back_mesh('m', -1)}
</asset>
<worldbody>
'''
    s += (f'<geom name="table" type="plane" pos="0 0 {scene.ZT}" size="3 3 0.1" priority="1" '
          f'friction="{P["table_friction"]} 0.005 0.0001" conaffinity="0"/>\n')
    s += f'<body name="tree" pos="{_fmt([tree_pose[0], tree_pose[1], scene.ZT])}" euler="0 0 {tree_pose[2]:.6f}">\n'
    wood = f'priority="1" friction="{P["wood_friction"]} 0.005 0.0001" conaffinity="0"'
    s += _box((0, 0, T['hb'] / 2), (T['s'], T['s'], T['hb'] / 2), extra=wood)
    s += _box((0, 0, T['hb'] + T['hpost'] / 2), (T['rp'], T['rp'], T['hpost'] / 2), extra=wood)
    for k in range(len(T['pegs'])):
        a, b = scene.tree_peg(k)
        d = (b - a) / np.linalg.norm(b - a)
        s += f'<geom type="capsule" fromto="{_fmt(a)} {_fmt(b - d * T["rpeg"])}" size="{T["rpeg"]}" {wood}/>\n'
    s += '</body>\n'
    s += f'<body name="mug" pos="{_fmt([mug_pose[0], mug_pose[1], scene.ZT + 0.0003])}" euler="0 0 {mug_pose[2]:.6f}">\n'
    s += '<freejoint name="mug"/>\n' + _mug_geoms(P) + '</body>\n'
    rob = 'conaffinity="0"'
    s += '<body name="hand" gravcomp="1">\n<freejoint name="hand"/>\n'
    s += '<inertial pos="0 0 0.05" mass="20" diaginertia="0.3 0.3 0.3"/>\n'
    s += _box((0, 0, 0.0715), (0.074, 0.024, 0.0315), extra=rob)
    s += f'<geom type="cylinder" pos="0 0 0.02" size="0.0455 0.02" {rob}/>\n'
    s += f'<geom type="cylinder" pos="0 0 -0.055" size="0.044 0.055" {rob}/>\n'      # last wrist joint
    s += _finger_xml('p', 1, P) + _finger_xml('m', -1, P)
    s += '</body>\n'
    caps = scene.arm_capsules(np.zeros(6))
    for i in LINKS:
        a, b, r, _ = caps[i]
        L = np.linalg.norm(np.asarray(b) - np.asarray(a))
        s += (f'<body name="link{i}" gravcomp="1"><freejoint name="link{i}"/>'
              f'<inertial pos="0 0 0" mass="20" diaginertia="0.3 0.3 0.3"/>'
              f'<geom type="capsule" size="{r:.4f} {max(L / 2 - r, 0.005):.4f}" {rob}/></body>\n')
    s += '</worldbody>\n'
    s += '<equality><joint joint1="j_p" joint2="j_m" polycoef="0 1 0 0 0" solref="0.004 1"/></equality>\n<actuator>\n'
    F = P['grip_force']
    for n in ('p', 'm'):
        s += f'<position joint="j_{n}" kp="6000" kv="60" forcerange="{-F} {F}"/>\n'
    s += '</actuator></mujoco>'
    return s


class Robot:
    """the recording, interpolated"""

    def __init__(self, rec):
        self.t = np.asarray(rec['t'], float)
        self.joints = np.asarray(rec['joints'], float)
        self.gripper = np.asarray(rec['gripper'], float)
        self.hand = np.asarray(rec['hand'], float)
        R = Rotation.from_matrix(np.asarray(rec['hand_rot'], float))
        self.slerp = Slerp(self.t, R) if len(self.t) > 1 else None
        self.R0 = R

    def at(self, tq):
        tq = np.clip(np.atleast_1d(tq), self.t[0], self.t[-1])
        p = np.stack([np.interp(tq, self.t, self.hand[:, k]) for k in range(3)], 1)
        R = self.slerp(tq) if self.slerp is not None else self.R0[np.zeros(len(tq), int)]
        g = np.interp(tq, self.t, self.gripper)
        return p, R, g

    def joints_at(self, tq):
        tq = np.clip(np.atleast_1d(tq), self.t[0], self.t[-1])
        return np.stack([np.interp(tq, self.t, self.joints[:, k]) for k in range(6)], 1)


def frame_times(robot):
    """recorded time of the robot state each video frame shows"""
    i = np.arange(len(robot.t))
    return robot.t + scene.LAG + scene.PHASE[i % 4]


def _link_poses(robot, times):
    """pose (pos, quat) of each arm link body at the given times"""
    J = robot.joints_at(times)
    pos = np.zeros((len(times), len(LINKS), 3))
    quat = np.zeros((len(times), len(LINKS), 4))
    for k, q in enumerate(J):
        caps = scene.arm_capsules(q)
        for j, i in enumerate(LINKS):
            a, b = np.asarray(caps[i][0], float), np.asarray(caps[i][1], float)
            d = (b - a) / np.linalg.norm(b - a)
            pos[k, j] = (a + b) / 2
            mujoco.mju_quatZ2Vec(quat[k, j], d)
    return pos, quat


def simulate(rec, mug_pose, tree_pose, params=None):
    """one run from the first frame to the last; returns the states at the frame times"""
    P = dict(PHYS, **(params or {}))
    robot = Robot(rec)
    model = mujoco.MjModel.from_xml_string(build_xml(mug_pose, tree_pose, P))
    data = mujoco.MjData(model)
    h = P['timestep']
    tf = frame_times(robot)
    t0 = tf[0] - 0.02
    nstep = int(np.ceil((tf.max() - t0) / h)) + 1
    ts = t0 + h * np.arange(nstep + 1)
    p, R, g = robot.at(ts)
    quat = R.as_quat()[:, [3, 0, 1, 2]]
    vel = np.diff(p, axis=0) / h
    omg = (R[:-1].inv() * R[1:]).as_rotvec() / h
    coarse = np.arange(t0, ts[-1] + 0.02, 0.02)
    lp, lq = _link_poses(robot, coarse)

    def adr(name):
        j = model.joint(name)
        return int(j.qposadr[0]), int(j.dofadr[0])

    hq, hv = adr('hand')
    mq, mv = adr('mug')
    jp, jm = adr('j_p')[0], adr('j_m')[0]
    links = [adr(f'link{i}') for i in LINKS]
    data.qpos[jp] = data.qpos[jm] = min(g[0] / 2, 0.055)
    frame_step = np.clip(np.round((tf - t0) / h).astype(int), 0, nstep - 1)
    out = dict(mug=np.zeros((len(tf), 7)), finger=np.zeros(len(tf)), tf=tf)

    # the robot bodies (flange and arm links) at every step, straight from the recording
    c = np.minimum(((ts[:nstep] - t0) / 0.02).astype(int), len(coarse) - 2)
    a = ((ts[:nstep] - coarse[c]) / 0.02)[:, None, None]
    pos = lp[c] * (1 - a) + lp[c + 1] * a
    sign = np.where(np.sum(lq[c] * lq[c + 1], axis=2, keepdims=True) > 0, 1.0, -1.0)
    ori = lq[c] * (1 - a) + lq[c + 1] * a * sign
    ori /= np.linalg.norm(ori, axis=2, keepdims=True)
    lin = (lp[c + 1] - lp[c]) / 0.02
    robot_qpos = np.hstack([p[:nstep], quat[:nstep], np.concatenate([pos, ori], 2).reshape(nstep, -1)])
    robot_qvel = np.hstack([vel[:nstep], omg[:nstep],
                            np.concatenate([lin, np.zeros_like(lin)], 2).reshape(nstep, -1)])
    iq = np.concatenate([np.arange(q, q + 7) for q in [hq] + [q for q, _ in links]])
    iv = np.concatenate([np.arange(v, v + 6) for v in [hv] + [v for _, v in links]])
    f = 0
    for k in range(nstep):
        data.qpos[iq] = robot_qpos[k]
        data.qvel[iv] = robot_qvel[k]
        data.ctrl[:] = g[k] / 2
        while f < len(tf) and frame_step[f] <= k:
            out['mug'][f] = data.qpos[mq:mq + 7]
            out['finger'][f] = 0.5 * (data.qpos[jp] + data.qpos[jm])
            f += 1
        mujoco.mj_step(model, data)
    out['mug'][f:] = data.qpos[mq:mq + 7]
    out['finger'][f:] = 0.5 * (data.qpos[jp] + data.qpos[jm])
    out['warnings'] = int(sum(w.number for w in data.warning))
    return out
