"""MuJoCo scene: hands are bodies that follow robot.npz exactly; ball and racket are free bodies."""
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Ro, Slerp
import scene as S

DEFAULT = dict(   # fitted on dev/
    ltx=0.00014089301540876834,
    lty=0.00024393612585648365,
    ltz=-0.0001054035497530383,
    hw=0.014494364253235935,
    hh=0.012479231404487224,
    impratio=5.0,
    noslip=1,
    lx=-0.0006070204868833151,
    ly=-0.0122894215190613,
    lz=-0.02418246673667877,
    lpad=0.000985072501627675,
    palm=-0.005843232940084043,
    lrot=0.5635104235058416,
    lsh=-0.17408248485572472,
   
    rx=0.003492246236802832,
    ry=-0.002732035621914316,
    rz=-0.0004201101100605443,
    mu_r=2.071498398644242,
    tc_r=0.008433418469710624,
    pad=-0.0007176599136117709,
    tx=-0.008030709725828604,
    ty=0.0,
    tz=-0.004350019346075,
    mu_h=1.0601719699193435,
    tc_h=0.010335996031082862,
    roll_h=0.001,
    mu_b=0.8965509458007123,
    tc_b=0.008426470589540738,
    roll_b=0.0009149754211223337,
    damp_b=1.1163849737403322,
    m_ball=0.019460319449718606,
    m_rack=0.11590142512771946,
    net_z=-0.0042901238268206795,
)

NSEG = 10

def xml(p, rack, ball):
    f = lambda *a: ' '.join(f'{float(v):.6g}' for v in a)
    N = 32; g = []
    for i in range(N):
        a = 2 * np.pi * i / N
        g.append(f'<geom type="box" pos="{f(S.RIM_R*np.cos(a), S.RIM_R*np.sin(a), 0)}" euler="0 0 {a}" '
                 f'size="0.008 {f(np.pi*S.RIM_R/N*1.05)} 0.01" mass="{p["m_rack"]*0.6/N}" material="racket"/>')
    for s in (1, -1):
        g.append(f'<geom type="capsule" fromto="{f(0.108*np.cos(0.45), s*0.108*np.sin(0.45), 0)} {f(S.COLLAR, s*0.008, 0)}" size="0.008" mass="{p["m_rack"]*0.07}" material="racket"/>')
    g.append(f'<geom type="box" pos="{(S.COLLAR+S.END)/2} 0 0" size="{(S.END-S.COLLAR)/2} {p["hw"]} {p["hh"]}" mass="{p["m_rack"]*0.22}" material="grip"/>')
    g.append(f'<geom type="sphere" pos="{S.END} 0 0" size="0.016" mass="{p["m_rack"]*0.04}" material="racket"/>')
    g.append(f'<geom name="net" type="cylinder" pos="0 0 {p["net_z"]}" size="0.113 0.0012" mass="0.004" material="net" group="1"/>')
    hands = []
    for side in ('l', 'r'):
        hp = f'contype="2" conaffinity="0" priority="2" condim="6" friction="{f(p["mu_h"], 0.02, p["roll_h"])}" solref="{p["tc_h"]} 1" solimp="0.9 0.95 0.002"'
        if side == 'r':
            hp = f'contype="2" conaffinity="0" priority="2" condim="6" friction="{f(p["mu_r"], 0.02, p["roll_h"])}" solref="{p["tc_r"]} 1" solimp="0.9 0.95 0.002"'
        for i in range(NSEG + 1):
            hands.append(f'<body name="{side}{i}" gravcomp="1"><freejoint/><inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>')
            if i < NSEG:
                half, r = hands_size[side][i]
                hands.append(f'<geom type="capsule" size="{f(r, half)}" material="{"thumb" if i >= 8 else "hand"}" {hp}/>')
            else:
                my = -1 if side == 'l' else 1
                pos = np.array([p["palm"], -0.007 * my, 0.028])
                if side == 'l':
                    pos = S.tilt_left(pos[None], p)[0]
                hands.append(f'<geom type="box" pos="{f(*pos)}" euler="{p["lrot"] if side == "l" else 0} 0 0" size="0.016 0.037 0.03" material="hand" {hp}/>')
                hands.append('<geom type="capsule" fromto="0 0 -0.11 0 0 -0.01" size="0.033" material="hand" contype="0" conaffinity="0"/>')
            hands.append('</body>')
    quat = Ro.from_euler('z', rack[2]).as_quat()[[3, 0, 1, 2]]
    return f'''<mujoco>
<compiler angle="radian"/><option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="{p["impratio"]}" noslip_iterations="{int(p["noslip"])}"/>
<visual><global offwidth="640" offheight="480"/><quality shadowsize="2048"/><headlight ambient="0.35 0.33 0.33" diffuse="0.35 0.35 0.35" specular="0.05 0.05 0.05"/></visual>
<asset>
<material name="racket" rgba="0.55 0.75 0.93 1"/><material name="grip" rgba="0.08 0.42 0.68 1"/>
<material name="net" rgba="0.9 0.93 0.97 0.35"/><material name="hand" rgba="0.86 0.86 0.88 1"/>
<material name="thumb" rgba="0.25 0.25 0.28 1"/><material name="ball" rgba="0.95 0.76 0.04 1"/>
</asset>
<worldbody>
<light pos="0.5 -0.3 2.2" dir="0.1 0.2 -1" diffuse="0.4 0.4 0.38" castshadow="true"/>
<geom name="table" type="box" pos="0.62 0 {S.TABLE_Z-0.02}" size="0.34 0.45 0.02" rgba="0.55 0.6 0.66 1" contype="1" conaffinity="1"/>
<body name="racket" pos="{f(rack[0], rack[1], S.TABLE_Z+0.0112)}" quat="{f(*quat)}"><freejoint/>
{''.join(x.replace('<geom ', f'<geom contype="1" conaffinity="3" friction="0.8 0.005 0.0005" solref="0.006 1" condim="4" ') for x in g)}</body>
<body name="ball" pos="{f(*ball)}"><freejoint name="ballj"/>
<geom name="ball" type="sphere" size="{S.BALL_R}" mass="{p["m_ball"]}" material="ball" contype="1" conaffinity="3" priority="1" condim="6"
 friction="{f(p["mu_b"], 0.01, p["roll_b"])}" solref="{p["tc_b"]} {p["damp_b"]}" solimp="0.9 0.95 0.003"/></body>
{''.join(hands)}
</worldbody></mujoco>'''

hands_size = {}

def trajectories(rob, p, dt):
    """pose of every hand body at every time step: pos (T, 22, 3), quat wxyz (T, 22, 4)"""
    t = rob['t'] - rob['t'][0]
    n = len(t)
    T = np.arange(int(round(t[-1] / dt)) + 2) * dt
    Tc = np.clip(T, 0, t[-1])
    P, Q = [], []
    for side, left in (('left', True), ('right', False)):
        segs = [S.hand_segments(rob['fingers_' + side][i], left, p) for i in range(n)]
        a = np.array([[s[0] for s in fr] for fr in segs]); b = np.array([[s[1] for s in fr] for fr in segs])
        mid = (a + b) / 2; d = b - a
        L = np.linalg.norm(d, axis=2); d = d / L[..., None]
        hands_size[side[0]] = [(float(np.median(L[:, i]) / 2), segs[0][i][2]) for i in range(NSEG)]
        interp = lambda x: np.stack([np.interp(Tc, t, c) for c in x.reshape(n, -1).T], 1).reshape((len(T),) + x.shape[1:])
        mid, d = interp(mid), interp(d)
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        R = Slerp(t, Ro.from_euler('xyz', rob['hand_rot_' + side]))(Tc).as_matrix()
        h = interp(rob['hand_' + side])
        for i in range(NSEG):
            wd = np.einsum('tij,tj->ti', R, d[:, i])
            P.append(h + np.einsum('tij,tj->ti', R, mid[:, i]))
            # smallest rotation that takes z to the direction of the segment
            q = np.stack([1 + wd[:, 2], -wd[:, 1], wd[:, 0], 0 * wd[:, 0]], 1)
            q[1 + wd[:, 2] < 1e-6] = [0, 1, 0, 0]
            Q.append(q / np.linalg.norm(q, axis=1, keepdims=True))
        P.append(h); Q.append(Ro.from_matrix(R).as_quat()[:, [3, 0, 1, 2]])
    return np.stack(P, 1), np.stack(Q, 1)

def velocities(P, Q, dt):
    V = np.zeros(P.shape[:2] + (6,))
    V[:-1, :, :3] = np.diff(P, axis=0) / dt
    a = Ro.from_quat(Q[:-1].reshape(-1, 4)[:, [1, 2, 3, 0]]); b = Ro.from_quat(Q[1:].reshape(-1, 4)[:, [1, 2, 3, 0]])
    V[:-1, :, 3:] = (a.inv() * b).as_rotvec().reshape(len(P) - 1, -1, 3) / dt   # body frame
    return V

def simulate(rob, rack, ball, params=None, upto=None):
    """run once from the first frame to the last; returns model and qpos at every video frame"""
    p = dict(DEFAULT, **(params or {}))
    dt = 0.002
    P, Q = trajectories(rob, p, dt)
    V = velocities(P, Q, dt)
    m = mujoco.MjModel.from_xml_string(xml(p, rack, ball))
    d = mujoco.MjData(m)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'{s}{i}') for s in 'lr' for i in range(NSEG + 1)]
    qa = m.jnt_qposadr[m.body_jntadr[ids]]; va = m.jnt_dofadr[m.body_jntadr[ids]]
    iq = (qa[:, None] + np.arange(7)).ravel(); iv = (va[:, None] + np.arange(6)).ravel()
    Qp = np.concatenate([P, Q], 2).reshape(len(P), -1); V = V.reshape(len(V), -1)
    t = rob['t'] - rob['t'][0]
    frames = np.round(t / dt).astype(int)[:upto]
    out = []; k = 0
    for fr in frames:
        while k < fr:
            d.qpos[iq] = Qp[k]; d.qvel[iv] = V[k]
            mujoco.mj_step(m, d)
            k += 1
        d.qpos[iq] = Qp[k]; d.qvel[iv] = V[k]
        out.append(d.qpos.copy())
    return m, np.array(out)
