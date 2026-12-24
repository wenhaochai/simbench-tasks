"""MuJoCo model of the scene and the rollout.

The arm links follow robot.npz exactly. The hand (palm) tracks the recorded flange pose through a stiff but finite
spring-damper, and the 16 finger joints are torque-limited position servos (see servo_targets). The box is a free
body: only contact, friction and gravity act on it. There is one run, from the first frame to the last.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R, Slerp
import scene
from scene import CAL, UP, arm_fk, arm_geoms, Hand

DT = 0.002


def q_wxyz(Rm):
    x, y, z, w = R.from_matrix(Rm).as_quat()
    return [w, x, y, z]


def pose_matrix(q):
    M = np.eye(4)
    M[:3, 3] = q[:3]
    M[:3, :3] = R.from_quat([q[4], q[5], q[6], q[3]]).as_matrix()
    return M


def _f(v):
    return ' '.join(f'{x:.6g}' for x in np.ravel(v))


def _geom(g, extra):
    s = g['size']
    if g['type'] == 'box':
        shape = f'type="box" size="{_f(s)}"'
    else:
        shape = f'type="{"capsule" if g["type"] == "capsule" else "cylinder"}" size="{_f(s)}"'
    return f'<geom {shape} pos="{_f(g["pos"])}" quat="{_f(q_wxyz(g["rot"]))}" {extra}/>'


def build(P, hand, box_pose, up, palm0):
    zt = CAL['zt']
    d = np.array(CAL['dims'])[UP[up]] * P.get('box_scale', 1.0)
    hg = f'contype="2" conaffinity="0" priority="1" condim="4" friction="{P["mu_h"]} {P["tors"]} 0.0001" solref="{P["tc_h"]} 1" solimp="0.9 0.95 0.001"'
    mass = {'palm': .25, 'mcp': .035, 'rot': .03, 'pip': .035, 'dip': .025, 'cmc': .035, 'axl': .03, 'ipl': .025}
    kids = {}
    for b in hand.bodies:
        kids.setdefault(b[1], []).append(b)

    def body_xml(name):
        gs = [g for g in hand.geoms if g['body'] == name and g['col']]
        key = 'palm' if name == 'palm' else name.split('_')[1]
        m = mass.get(key, mass['pip']) if name != 'th_mcp' else .045
        out = ''.join(_geom(g, hg + f' mass="{m / len(gs):.5f}"') for g in gs)
        for n, par, p, rot, axis, i, sg in kids.get(name, []):
            out += (f'<body name="{n}" pos="{_f(p)}" quat="{_f(q_wxyz(rot))}" gravcomp="1">'
                    f'<joint name="{n}" type="hinge" axis="{_f(np.array(axis) * sg)}" armature="0.002" damping="{P["damp"]}"/>'
                    + body_xml(n) + '</body>')
        return out

    act = ''.join(f'<position name="{b[0]}" joint="{b[0]}" kp="{P["kp"]}" kv="{P["kv"]}" forcerange="{-P["fmax"]} {P["fmax"]}"/>'
                  for b in sorted(hand.bodies, key=lambda b: b[5]))
    mocap = ''
    ag = arm_geoms()
    for k in (3, 4, 5, 6, 7):
        mocap += (f'<body name="arm{k}" mocap="true" pos="0 0 2">'
                  + ''.join(_geom(g, 'contype="4" conaffinity="0" priority="1" friction="0.4 0.005 0.0001"') for g in ag if g['body'] == k)
                  + '</body>')
    x, y, yaw = box_pose
    xml = f'''<mujoco>
<option timestep="{DT}" cone="elliptic" impratio="{P["impratio"]}" integrator="implicitfast" iterations="50" tolerance="1e-9"/>
<compiler angle="radian"/>
<worldbody>
  <geom name="table" type="plane" pos="0 0 {zt}" size="3 3 0.1" contype="1" conaffinity="2" priority="1" condim="4"
        friction="{P["mu_t"]} {P["tors_t"]} 0.0001" solref="{P["tc_t"]} {P["dr_t"]}" solimp="0.9 0.95 0.001"/>
  <body name="box" pos="{x} {y} {zt + d[2] / 2 + 0.0002}" quat="{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}">
    <freejoint name="box"/>
    <geom name="box" type="box" size="{_f(d / 2)}" mass="{P["mass"]}" contype="1" conaffinity="7" condim="4" friction="0.5 0.005 0.0001"/>
  </body>
  <body name="palm" pos="{_f(palm0[:3])}" quat="{_f(palm0[3:])}" gravcomp="1">
    <joint name="palm" type="free" armature="{0 if P.get("k_palm", 0) else 1000}"/>
    {body_xml("palm")}
  </body>
  {mocap}
</worldbody>
<actuator>{act}</actuator>
</mujoco>'''
    return mujoco.MjModel.from_xml_string(xml), d / 2


def servo_targets(q, P):
    """Position targets of the finger servos. robot.npz holds the measured angles; a servo that pushes on something
    stops short of its command. The unknown command is modelled as the measured angle plus an offset that grows with
    how far the fingers are closed, and two small constant trims (finger base flex, thumb flex). The same for every run:
    whether a grasp holds is decided by contact and friction alone."""
    ramp = lambda x: np.clip((x - P['ramp0']) / (P['ramp1'] - P['ramp0']), 0, 1)
    t = q.copy()
    for k in (0, 4, 8):
        a = ramp(q[:, k + 1])
        t[:, k + 1] += P['c_mcp'] + P['d_mcp'] * a
        t[:, k + 2] += P['d_pip'] * a
        t[:, k + 3] += P['d_dip'] * a
    a = ramp(q[:, [1, 5, 9]].mean(1))
    t[:, 12] += P['d_t0'] * a
    t[:, 13] += P['d_t1'] * a
    t[:, 14] += P['c_t2'] + P['d_t2'] * a
    t[:, 15] += P['d_t3'] * a
    return t


def trajectories(motion, P, hand, T_end):
    """robot targets for every physics step"""
    n = int(np.ceil(T_end / DT)) + 2
    tau = np.arange(n) * DT
    ts = motion.t
    links = np.array([arm_fk(q) for q in motion.joints])  # (samples, 8, 4, 4)
    M = hand.M.copy()
    M[:3, 3] += [P.get('off_x', 0), P.get('off_y', 0), P.get('off_z', 0)]
    palm = links[:, 7] @ M
    tc = np.clip(tau, ts[0], ts[-1])

    def pose(Ts):
        p = np.stack([np.interp(tc, ts, Ts[:, i, 3]) for i in range(3)], 1)
        Rm = Slerp(ts, R.from_matrix(Ts[:, :3, :3]))(tc)
        return p, Rm

    p, Rm = pose(palm)
    quat = Rm.as_quat()[:, [3, 0, 1, 2]]
    v = np.zeros((n, 6))
    v[:-1, :3] = np.diff(p, axis=0) / DT
    v[:-1, 3:] = (Rm[:-1].inv() * Rm[1:]).as_rotvec() / DT
    _, fingers = motion.at(tc)
    ctrl = servo_targets(fingers, P)
    mo_p, mo_q = np.zeros((n, 5, 3)), np.zeros((n, 5, 4))
    for j, k in enumerate((3, 4, 5, 6, 7)):
        a, b = pose(links[:, k])
        mo_p[:, j], mo_q[:, j] = a, b.as_quat()[:, [3, 0, 1, 2]]
    return dict(n=n, qpos=np.c_[p, quat], qvel=v, ctrl=ctrl, fingers=fingers, mp=mo_p, mq=mo_q)


class Wrist:
    """spring-damper between the hand and its recorded pose (the arm and the hand mount give a little under load)"""

    def __init__(self, model, data, traj, k):
        self.data = data
        self.body = model.body('palm').id
        self.pq = model.jnt_qposadr[model.joint('palm').id]
        self.pv = model.jnt_dofadr[model.joint('palm').id]
        mass, inertia, lever = 0.75, 0.003, 0.09
        self.k, self.c = k, float(2 * np.sqrt(k * mass))
        self.kr = k * lever ** 2
        self.cr = float(2 * np.sqrt(self.kr * inertia))
        Rm = R.from_quat(traj['qpos'][:, [4, 5, 6, 3]]).as_matrix()
        w = np.einsum('nij,nj->ni', Rm, traj['qvel'][:, 3:])  # world frame
        self.ref = np.c_[traj['qpos'][:, :3], traj['qvel'][:, :3], Rm.reshape(-1, 9), w].tolist()

    def __call__(self, step):
        d = self.data
        px, py, pz, w, x, y, z = d.qpos[self.pq:self.pq + 7].tolist()
        vx, vy, vz, ox, oy, oz = d.qvel[self.pv:self.pv + 6].tolist()
        rx, ry, rz, ux, uy, uz, a, b, c, e, f, g, h, i, j, wx, wy, wz = self.ref[step]
        m00, m01, m02 = 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)
        m10, m11, m12 = 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)
        m20, m21, m22 = 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)
        # rotation error E = R_ref R^T, angular velocity to world
        ex = 0.5 * ((h * m10 + i * m11 + j * m12) - (e * m20 + f * m21 + g * m22))
        ey = 0.5 * ((a * m20 + b * m21 + c * m22) - (h * m00 + i * m01 + j * m02))
        ez = 0.5 * ((e * m00 + f * m01 + g * m02) - (a * m10 + b * m11 + c * m12))
        K, C, Kr, Cr = self.k, self.c, self.kr, self.cr
        d.xfrc_applied[self.body] = (K * (rx - px) + C * (ux - vx), K * (ry - py) + C * (uy - vy), K * (rz - pz) + C * (uz - vz),
                                     Kr * ex + Cr * (wx - (m00 * ox + m01 * oy + m02 * oz)),
                                     Kr * ey + Cr * (wy - (m10 * ox + m11 * oy + m12 * oz)),
                                     Kr * ez + Cr * (wz - (m20 * ox + m21 * oy + m22 * oz)))


def simulate(motion, box_pose, up, P, hand=None, times=None, traj=None):
    """run once from the first frame to the last; returns box pose, finger angles and hand deflection per video frame"""
    hand = hand or Hand.from_params(P)
    times = motion.t if times is None else times
    lag = P['lag'] * 0.1  # the camera sees the robot this much later than the log
    sample = np.clip(times - lag, 0, None)
    traj = traj or trajectories(motion, P, hand, sample.max() + 0.01)
    model, half = build(P, hand, box_pose, up, traj['qpos'][0])
    data = mujoco.MjData(model)
    fadr = np.array([model.jnt_qposadr[model.joint(b[0]).id] for b in hand.bodies])
    fidx = np.array([b[5] for b in hand.bodies])
    cidx = np.argsort(fidx)
    assert np.all(fidx[cidx] == np.arange(16))
    bq = model.jnt_qposadr[model.joint('box').id]
    pq = model.jnt_qposadr[model.joint('palm').id]
    pv = model.jnt_dofadr[model.joint('palm').id]
    # start: fingers at their targets
    data.qpos[fadr] = traj['ctrl'][0][fidx]
    n_out = len(times)
    pos, rot, fq = np.zeros((n_out, 3)), np.zeros((n_out, 3, 3)), np.zeros((n_out, 16))
    dev = np.repeat(np.eye(4)[None], n_out, 0)  # how far the hand is pushed off its recorded pose
    want = np.round(sample / DT).astype(int)
    i = 0
    qpos, qvel, ctrl, mp, mq = traj['qpos'], traj['qvel'], traj['ctrl'], traj['mp'], traj['mq']
    step = mujoco.mj_step
    kp_w = P.get('k_palm', 0)
    drive = Wrist(model, data, traj, kp_w) if kp_w else None
    if drive:
        data.qpos[pq:pq + 7] = qpos[0]
    for k in range(min(want.max() + 1, traj['n'])):
        if drive:
            drive(k)
        else:
            data.qpos[pq:pq + 7] = qpos[k]
            data.qvel[pv:pv + 6] = qvel[k]
        while i < n_out and want[i] <= k:
            pos[i] = data.qpos[bq:bq + 3]
            w, x, y, z = data.qpos[bq + 3:bq + 7]
            rot[i] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
            fq[i, fidx] = data.qpos[fadr]
            if drive:
                dev[i] = pose_matrix(data.qpos[pq:pq + 7]) @ np.linalg.inv(pose_matrix(qpos[k]))
            i += 1
        data.ctrl[:] = ctrl[k]
        data.mocap_pos[:] = mp[k]
        data.mocap_quat[:] = mq[k]
        step(model, data)
    while i < n_out:
        pos[i], rot[i], fq[i], dev[i] = pos[i - 1], rot[i - 1], fq[i - 1], dev[i - 1]
        i += 1
    return dict(pos=pos, rot=rot, fingers=fq, half=half, dev=dev)
