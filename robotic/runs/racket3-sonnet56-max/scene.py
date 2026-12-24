"""MuJoCo model of the scene and the simulation loop.

Only the two hand bases and finger-joint targets are driven by the recorded motion. The ball and the racket are free
bodies; they move through contact, friction and gravity alone."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

M = np.diag([1.0, -1.0, 1.0])            # left hand = mirror image of the right hand
# fingers vector: thumb bend, thumb rota1, thumb rota2, index bend, index 1, 2, middle 1, 2, ring 1, 2, little 1, 2
FINGER_IDX = [(4, 5), (6, 7), (8, 9), (10, 11)]

PHYS = dict(
    timestep=0.002,
    ball_mass=0.012, ball_slide=0.9, ball_spin=0.003,
    roll=0.0009,             # rolling friction of the ball on the string bed (m)
    roll_table=0.002,
    string_time=0.006,       # softness of the string bed (contact time constant, s)
    ring_mass=0.050, grip_mass=0.035, throat_mass=0.012, string_mass=0.008,
    hand_mu=1.2, grip_mu=1.6,
    kp=6.0, kv=0.08, fmax=1.2,   # finger servos (N m/rad, N m s/rad, N m)
    preload=0.15,            # the servo target is this much more closed than the recorded angle (rad)
    finger_r=0.0095,
    ring_radius=0.110, ring_tube=0.012,
)


def _q(Rm):
    x, y, z, w = R.from_matrix(Rm).as_quat()
    return f'{w:.7f} {x:.7f} {y:.7f} {z:.7f}'


def _v(a):
    return ' '.join(f'{float(x):.6f}' for x in np.ravel(a))


def table_height(prm):
    return prm['z_r'] - 0.021


def hand_xml(prm, side, P):
    h = dict(prm['hand'])
    h.update(prm['hand'][side])          # per-side values override the shared ones
    pre = side[0]
    mir = M if side == 'left' else np.eye(3)
    r = P['finger_r']
    x0, y0, s, zk, L1, L2 = h['x0'], h['y0'], h['spacing'], h['zk'], h['L1'], h['L2']
    base = (f'condim="4" contype="8" conaffinity="0" friction="{P.get("hand_mu_" + side, P["hand_mu"])} 0.01 0.0005"')
    ym = y0 - 1.5 * s
    out = [f'<body name="{pre}base" pos="0 0 2" gravcomp="1"><freejoint name="{pre}base_j"/>',
           '<inertial pos="0 0 0" mass="50" diaginertia="0.5 0.5 0.5"/>']
    # palm: white back shell
    out.append(f'<geom name="{pre}palm" type="box" pos="{_v(mir @ [x0 - 0.016, ym, zk / 2 - 0.004])}" '
               f'size="0.0140 {1.5 * s + r:.4f} {zk / 2 + 0.002:.4f}" {base} rgba="0.92 0.92 0.93 1"/>')
    # wrist and forearm, for the picture only
    for name, a, b, rad, col in (('wrist', [x0 - 0.02, ym, 0.0], [x0 - 0.022, ym, -0.040], 0.022, '0.85 0.85 0.87 1'),
                                 ('arm', [x0 - 0.024, ym, -0.045], [x0 - 0.03, ym, -0.16], 0.024, '0.25 0.25 0.28 1')):
        out.append(f'<geom name="{pre}{name}" type="capsule" fromto="{_v(mir @ a)} {_v(mir @ b)}" size="{rad}" '
                   'contype="0" conaffinity="0" rgba="' + col + '" mass="0"/>')
    for i in range(4):
        K = mir @ [x0, y0 - i * s, zk]
        out.append(f'<body name="{pre}f{i}a" pos="{_v(K)}" gravcomp="1">'
                   f'<joint name="{pre}f{i}a" type="hinge" axis="0 1 0"/>'
                   f'<geom name="{pre}f{i}a" type="capsule" fromto="0 0 0 0 0 {L1:.4f}" size="{r}" mass="0.015" {base} '
                   'rgba="0.9 0.9 0.92 1"/>'
                   f'<body name="{pre}f{i}b" pos="0 0 {L1:.4f}" gravcomp="1">'
                   f'<joint name="{pre}f{i}b" type="hinge" axis="0 1 0"/>'
                   f'<geom name="{pre}f{i}b" type="capsule" fromto="0 0 0 0 0 {L2:.4f}" size="{r}" mass="0.012" {base} '
                   'rgba="0.16 0.16 0.18 1"/></body></body>')
    B = mir @ np.array(h['thumb_base'])
    Rt = mir @ np.array(h['thumb_R']) @ mir
    T1, T2 = h['T1'], h['T2']
    zsign = -1 if side == 'left' else 1
    rt = r + 0.0005
    out.append(f'<body name="{pre}t0" pos="{_v(B)}" quat="{_q(Rt)}" gravcomp="1">'
               f'<joint name="{pre}t0" type="hinge" axis="0 0 {zsign}"/>'
               '<inertial pos="0 0 0" mass="0.02" diaginertia="4e-6 4e-6 4e-6"/>'
               f'<body name="{pre}t1" gravcomp="1"><joint name="{pre}t1" type="hinge" axis="0 1 0"/>'
               f'<geom name="{pre}t1" type="capsule" fromto="0 0 0 {T1:.4f} 0 0" size="{rt + 0.001}" mass="0.02" {base} '
               'rgba="0.9 0.9 0.92 1"/>'
               f'<body name="{pre}t2" pos="{T1:.4f} 0 0" gravcomp="1"><joint name="{pre}t2" type="hinge" axis="0 1 0"/>'
               f'<geom name="{pre}t2" type="capsule" fromto="0 0 0 {T2:.4f} 0 0" size="{rt}" mass="0.012" {base} '
               'rgba="0.16 0.16 0.18 1"/></body></body></body>')
    # thumb mount, picture only
    out.append(f'<geom name="{pre}mount" type="capsule" fromto="{_v(mir @ [x0 - 0.014, ym, 0.012])} {_v(B)}" size="0.013" '
               'contype="0" conaffinity="0" rgba="0.2 0.2 0.22 1" mass="0"/>')
    out.append('</body>')
    return ''.join(out)


def racket_xml(prm, P, pose, zt):
    x, y, yaw = pose
    rc, rt = P['ring_radius'], P['ring_tube']
    out = [f'<body name="racket" pos="{x:.5f} {y:.5f} {zt + 0.0213:.5f}" quat="{np.cos(yaw / 2):.7f} 0 0 {np.sin(yaw / 2):.7f}">'
           '<freejoint name="racket_j"/>']
    base = 'condim="4" contype="4" conaffinity="9"'
    N = 30
    zc = -0.009
    for i in range(N):
        a0, a1 = 2 * np.pi * i / N, 2 * np.pi * (i + 1) / N
        p0 = [rc * np.cos(a0), rc * np.sin(a0), zc]
        p1 = [rc * np.cos(a1), rc * np.sin(a1), zc]
        out.append(f'<geom name="ring{i}" type="capsule" fromto="{_v(p0)} {_v(p1)}" size="{rt}" mass="{P["ring_mass"] / N:.5f}" '
                   f'{base} friction="0.6 0.005 0.0002" rgba="0.55 0.76 0.95 1"/>')
    out.append(f'<geom name="strings" type="cylinder" pos="0 0 {zc}" size="{rc - 0.004:.4f} 0.0012" mass="{P["string_mass"]}" '
               f'contype="4" conaffinity="9" priority="1" condim="6" friction="{P["ball_slide"]} {P["ball_spin"]} {P["roll"]}" '
               f'solref="{P["string_time"]} 1" rgba="0.93 0.95 0.97 0.45"/>')
    k = 0
    for sgn in (1, -1):
        pts = [[-0.098, sgn * 0.050, zc], [-0.125, sgn * 0.030, zc], [-0.150, sgn * 0.017, zc], [-0.182, sgn * 0.009, zc]]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            out.append(f'<geom name="throat{k}" type="capsule" fromto="{_v(p0)} {_v(p1)}" size="0.0095" '
                       f'mass="{P["throat_mass"] / 6:.5f}" {base} friction="0.8 0.005 0.0002" rgba="0.55 0.76 0.95 1"/>')
            k += 1
    out.append(f'<geom name="grip" type="capsule" fromto="-0.184 0 -0.0055 -0.262 0 -0.0055" size="0.0162" '
               f'mass="{P["grip_mass"] * 0.85:.5f}" condim="4" contype="4" conaffinity="9" priority="1" '
               f'friction="{P["grip_mu"]} 0.02 0.001" rgba="0.08 0.46 0.72 1"/>')
    out.append(f'<geom name="cap" type="sphere" pos="-0.266 0 -0.0055" size="0.0170" mass="{P["grip_mass"] * 0.15:.5f}" '
               f'{base} friction="0.8 0.005 0.0002" rgba="0.62 0.75 0.95 1"/>')
    out.append('</body>')
    return ''.join(out)


def build(prm, init, P):
    zt = table_height(prm)
    rb = init['ball_radius']
    bx, by = init['ball_xy']
    xml = [f'<mujoco><compiler angle="radian"/><option timestep="{P["timestep"]}" integrator="implicitfast" cone="elliptic" '
           'impratio="10" iterations="60" gravity="0 0 -9.81"/>',
           '<default><geom solref="0.004 1" solimp="0.92 0.98 0.001"/>'
           f'<joint damping="0.02" armature="0.0006"/></default><worldbody>',
           f'<geom name="table" type="plane" pos="0.6 0 {zt:.5f}" size="1.5 1.5 0.1" contype="1" conaffinity="0" '
           'condim="4" friction="0.7 0.01 0.0003"/>',
           f'<body name="ball" pos="{bx:.5f} {by:.5f} {zt + rb:.5f}"><freejoint name="ball_j"/>'
           f'<geom name="ball" type="sphere" size="{rb:.5f}" mass="{P["ball_mass"]}" condim="6" '
           f'friction="{P["ball_slide"]} {P["ball_spin"]} {P["roll_table"]}" contype="2" conaffinity="13" '
           'rgba="0.98 0.80 0.05 1"/></body>',
           racket_xml(prm, P, init['racket'], zt),
           hand_xml(prm, 'right', P), hand_xml(prm, 'left', P),
           '</worldbody><actuator>']
    for pre, side in (('r', 'right'), ('l', 'left')):
        kp, fmax = P.get('kp_' + side, P['kp']), P.get('fmax_' + side, P['fmax'])
        for j in [f't{k}' for k in range(3)] + [f'f{i}{s}' for i in range(4) for s in 'ab']:
            xml.append(f'<position name="{pre}{j}" joint="{pre}{j}" kp="{kp}" kv="{P["kv"]}" '
                       f'forcerange="{-fmax} {fmax}"/>')
    xml.append('</actuator></mujoco>')
    return mujoco.MjModel.from_xml_string(''.join(xml))


def _preload(P, side):
    return P.get('preload_' + side, P['preload'])


class Motion:
    """The recorded motion of one hand, interpolated in time, as the pose of the hand base."""

    def __init__(self, robot, prm, side, P):
        t = np.asarray(robot['t'], float)
        self.t = t
        Rw = R.from_euler('xyz', robot[f'hand_rot_{side}']).as_matrix()
        Rh = np.array(prm['hand'][side]['R'])
        th = np.array(prm['hand'][side]['t'])
        self.pos = robot[f'hand_{side}'] + np.einsum('nij,j->ni', Rw, th)
        self.rot = R.from_matrix(Rw @ Rh)
        self.slerp = Slerp(t, self.rot) if len(t) > 1 else None
        fg = np.asarray(robot[f'fingers_{side}'], float)
        pre = _preload(P, side)
        tgt = []
        for i in [0, 1, 2]:
            tgt.append(fg[:, i] + (pre if i > 0 else 0.0))
        for a, b in FINGER_IDX:
            tgt.append(fg[:, a] + pre)
            tgt.append(fg[:, b] + pre)
        self.fingers = np.stack(tgt, 1)          # same order as the actuators
        # velocities of every segment
        dt = np.diff(t)[:, None]
        self.v = np.diff(self.pos, axis=0) / dt
        rel = self.rot[:-1].inv() * self.rot[1:]
        self.w = rel.as_rotvec() / dt            # in the body frame

    def at(self, tau):
        t = self.t
        tau = min(max(tau, t[0]), t[-1])
        k = int(min(max(np.searchsorted(t, tau, side='right') - 1, 0), len(t) - 2))
        a = (tau - t[k]) / (t[k + 1] - t[k])
        pos = (1 - a) * self.pos[k] + a * self.pos[k + 1]
        rot = self.slerp(tau)
        fg = (1 - a) * self.fingers[k] + a * self.fingers[k + 1]
        return pos, rot, self.v[k], self.w[k], fg


def simulate(robot, prm, init, phys=None, keep_geoms=False, upto=None):
    """One run from the first frame to the last. Returns the ball position per frame and, if asked, all geometry."""
    P = dict(PHYS)
    P.update(phys or {})
    model = build(prm, init, P)
    data = mujoco.MjData(model)
    motions = {s: Motion(robot, prm, s, P) for s in ('right', 'left')}
    adr = {}
    for side in ('right', 'left'):
        pre = side[0]
        j = model.joint(f'{pre}base_j')
        names = [f'{pre}t{k}' for k in range(3)] + [f'{pre}f{i}{s}' for i in range(4) for s in 'ab']
        adr[side] = (int(j.qposadr[0]), int(j.dofadr[0]),
                     [int(model.joint(n).qposadr[0]) for n in names], [model.actuator(n).id for n in names])

    def drive(tau, fingers_too=False):
        for side, mo in motions.items():
            qa, va, jq, act = adr[side]
            pos, rot, v, w, fg = mo.at(tau)
            x, y, z, qw = rot.as_quat()
            data.qpos[qa:qa + 7] = [*pos, qw, x, y, z]
            data.qvel[va:va + 3] = v
            data.qvel[va + 3:va + 6] = w
            data.ctrl[act] = fg
            if fingers_too:
                data.qpos[jq] = fg

    t = np.asarray(robot['t'], float)
    drive(t[0], fingers_too=True)
    mujoco.mj_forward(model, data)
    bid = model.body('ball').id
    rid = model.body('racket').id
    frames = []
    h = P['timestep']

    def snapshot():
        s = dict(ball=data.xpos[bid].copy(), ball_R=data.xmat[bid].reshape(3, 3).copy(),
                 racket=data.xpos[rid].copy(), racket_R=data.xmat[rid].reshape(3, 3).copy())
        if keep_geoms:
            s['geom_xpos'] = data.geom_xpos.copy()
            s['geom_xmat'] = data.geom_xmat.copy()
        return s

    mujoco.mj_kinematics(model, data)
    frames.append(snapshot())
    now = t[0]
    for k in range(1, len(t) if upto is None else min(upto, len(t))):
        n = max(1, int(round((t[k] - now) / h)))
        step = (t[k] - now) / n
        model.opt.timestep = step
        for i in range(n):
            drive(now + i * step)
            mujoco.mj_step(model, data)
        now = t[k]
        drive(now)
        mujoco.mj_kinematics(model, data)
        frames.append(snapshot())
    return model, frames
