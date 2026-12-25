"""The MuJoCo scene. The only things driven from the recording are the two wrist bodies (pose and velocity of the
recorded wrist) and the targets of the finger joint servos. Racket and ball are free bodies: they move by contact,
friction and gravity alone."""
import numpy as np
import mujoco
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as Rot, RotationSpline
import params as P
import hands

# contact / actuator parameters (tuned on the dev videos)
PHYS = dict(
    dt=0.002,
    finger_kp=6.3625, finger_kv=0.082713, finger_tmax=1.7393,        # right hand finger servos [Nm/rad, Nms/rad, Nm]
    grip_kp=6.1227, grip_kv=0.073473, grip_tmax=2.0246,               # left hand: firm power grip on the handle
    thumb_scale=1.8706,                                        # thumb motors are stronger
    hand_mu=2.0718, hand_tc=0.02, grip_mu=0.89528,
    net_mu=0.61914, net_roll=0.011952, net_tc=0.027128, net_damp=0.30383,
    rim_mu=0.686, table_mu=0.2138, ball_mu=0.41914, ball_roll=0.00053051, ball_damp=0.64362,
    impratio=8.0, noslip=4,
    hand_width=0.010037,                                       # give of the right fingertip contacts (foam ball) [m]
    squeeze_l=0.40174, squeeze_r=0.22636,                           # servo command beyond the measured finger angle [rad]
)


def _f(v):
    return ' '.join(f'{x:.6g}' for x in np.ravel(v))


def _cap(a, b, r, extra):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.linalg.norm(b - a) < 1e-4:
        return f'<geom type="sphere" pos="{_f(a)}" size="{r:.5g}" {extra}/>'
    return f'<geom type="capsule" fromto="{_f(a)} {_f(b)}" size="{r:.5g}" {extra}/>'


def racket_parts():
    """[(kind, a, b, radius, mass, group)] in the racket frame"""
    parts = []
    n = 28
    th = np.linspace(0, 2 * np.pi, n + 1)
    pts = np.c_[P.RIM_AX * np.cos(th), P.RIM_AY * np.sin(th), 0 * th]
    for i in range(n):
        parts.append(('cap', pts[i], pts[i + 1], P.RIM_R, 0.45 * P.RACKET_MASS / n, 'rim'))
    parts.append(('cap', (P.HANDLE_X0, 0, 0), (P.HANDLE_X1, 0, 0), P.HANDLE_R, 0.38 * P.RACKET_MASS, 'grip'))
    parts.append(('cap', (P.HANDLE_X1, 0, 0), (P.CAP_X, 0, 0), P.HANDLE_R * 0.93, 0.05 * P.RACKET_MASS, 'cap'))
    for s in (1, -1):
        q = [(x, s * y, 0.0) for x, y in P.THROAT]
        for a, b in zip(q[:-1], q[1:]):
            parts.append(('cap', a, b, P.THROAT_R, 0.03 * P.RACKET_MASS, 'rim'))
    return parts


def racket_rest_tilt():
    """a racket lying flat rests on the far rim and on the thicker handle: centre height and nose-down pitch"""
    slope = (P.RIM_R - P.HANDLE_R) / (P.RIM_AX - P.HANDLE_X1)
    return P.TABLE_Z + P.HANDLE_R + slope * (0.0 - P.HANDLE_X1), -slope


def table_centre():
    yaw = P.CLOTH_GRID[2]
    u, v = np.mean(P.CLOTH_U), np.mean(P.CLOTH_V)
    return np.array([np.cos(yaw) * u - np.sin(yaw) * v, np.sin(yaw) * u + np.cos(yaw) * v, P.TABLE_Z - 0.02])


def build(cfg):
    yaw = P.CLOTH_GRID[2]
    x = []
    x.append(f'''<mujoco><compiler angle="radian"/>
<option timestep="{cfg['dt']}" integrator="implicitfast" cone="elliptic" impratio="{cfg['impratio']}"
        noslip_iterations="{int(cfg['noslip'])}" gravity="0 0 -9.81"/>
<worldbody>
<geom name="table" type="box" pos="{_f(table_centre())}" quat="{np.cos(yaw / 2):.6g} 0 0 {np.sin(yaw / 2):.6g}"
      size="{0.5 * (P.CLOTH_U[1] - P.CLOTH_U[0]):.5g} {0.5 * (P.CLOTH_V[1] - P.CLOTH_V[0]):.5g} 0.02" contype="1"
      conaffinity="12" friction="{cfg['table_mu']} 0.005 0.0001" solref="0.008 1"/>
<geom name="floor" type="plane" pos="0 0 0" size="3 3 0.05" contype="1" conaffinity="12"/>''')
    # hands
    acts = []
    for side in ('left', 'right'):
        grip = side == 'left'
        mu = cfg['grip_mu'] if grip else cfg['hand_mu']
        hg = (f'contype="2" conaffinity="12" priority="2" condim="4" friction="{mu} 0.02 0.0001" '
              f'solref="{cfg["hand_tc"]} 1" solimp="0.9 0.97 {0.002 if grip else cfg["hand_width"]:.5g}"')
        links = hands.links(side)
        x.append(f'<body name="{side}_wrist" gravcomp="1"><freejoint name="{side}_free"/>'
                 '<inertial pos="0 0 0" mass="40" diaginertia="0.5 0.5 0.5"/>')
        for a, b, r, _ in hands.palm(side):
            x.append(_cap(a, b, r, hg + ' mass="0"'))
        kids = {i: [j for j, l in enumerate(links) if l['parent'] == i] for i in range(-1, len(links))}

        def emit(i):
            l = links[i]
            name = f'{side}_{l["name"]}'
            x.append(f'<body name="{name}" pos="{_f(l["pos"])}" gravcomp="1">'
                     f'<joint name="{name}" type="hinge" axis="{_f(l["axis"])}" armature="0.0006" damping="0.01"/>'
                     '<inertial pos="0 0 0" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>')
            for a, b, r, _ in l['caps']:
                x.append(_cap(a, b, r, hg + ' mass="0"'))
            for j in kids[i]:
                emit(j)
            x.append('</body>')
        for i in kids[-1]:
            emit(i)
        x.append('</body>')
        pre = 'grip' if grip else 'finger'
        for l in links:
            sc = cfg['thumb_scale'] if l['name'].startswith('th') else 1.0
            name = f'{side}_{l["name"]}'
            acts.append(f'<position joint="{name}" kp="{cfg[pre + "_kp"] * sc}" kv="{cfg[pre + "_kv"] * sc}" '
                        f'forcerange="{-cfg[pre + "_tmax"] * sc} {cfg[pre + "_tmax"] * sc}"/>')
    # racket
    x.append('<body name="racket"><freejoint name="racket_free"/>')
    rg = (f'contype="4" conaffinity="11" condim="4" friction="{cfg["rim_mu"]} 0.01 0.0001" solref="0.006 1"')
    for _, a, b, r, m, grp in racket_parts():
        x.append(_cap(a, b, r, rg + f' mass="{m:.6g}"'))
    x.append(f'<geom name="net" type="cylinder" pos="0 0 0" size="{0.5 * (P.NET_AX + P.NET_AY) + 0.003:.5g} {P.NET_HALF}" '
             f'contype="4" conaffinity="8" priority="1" condim="6" mass="{0.08 * P.RACKET_MASS}" '
             f'friction="{cfg["net_mu"]} 0.005 {cfg["net_roll"]}" solref="{cfg["net_tc"]} {cfg["net_damp"]}"/>')
    x.append('</body>')
    # ball
    x.append(f'<body name="ball"><freejoint name="ball_free"/><geom name="ball" type="sphere" size="{P.BALL_R}" '
             f'mass="{P.BALL_MASS}" contype="8" conaffinity="7" condim="6" '
             f'friction="{cfg["ball_mu"]} 0.005 {cfg["ball_roll"]}" solref="0.006 {cfg["ball_damp"]}"/></body>')
    x.append('</worldbody><actuator>' + ''.join(acts) + '</actuator></mujoco>')
    return mujoco.MjModel.from_xml_string(''.join(x))


class Motion:
    """smooth wrist trajectory and finger targets of one hand, sampled at the physics rate"""

    def __init__(self, t, rec, side, ts):
        pos, rot = hands.wrist_poses(rec, side)
        tc = np.clip(ts, t[0], t[-1])
        if len(t) > 2:
            sp = CubicSpline(t, pos, bc_type='clamped')
            rs = RotationSpline(t, rot)
            self.p, self.v = sp(tc), sp(tc, 1)
            r = rs(tc)
            w = rs(tc, 1)                   # angular rate in the body frame
        else:
            self.p, self.v = np.repeat(pos[:1], len(ts), 0), np.zeros((len(ts), 3))
            r, w = rot[np.zeros(len(ts), int)], np.zeros((len(ts), 3))
        inside = ((ts >= t[0]) & (ts <= t[-1]))[:, None]
        self.v, self.w = self.v * inside, w * inside
        self.q = r.as_quat()[:, [3, 0, 1, 2]]
        fq = rec['fingers_' + side]
        fi = np.stack([np.interp(tc, t, fq[:, j]) for j in range(fq.shape[1])], 1)
        self.target = hands.joint_targets(side, fi)


def quat_from_mat(R):
    return Rot.from_matrix(R).as_quat()[[3, 0, 1, 2]]


def simulate(rec, ball0, racket0, cfg=None, settle=0.5, stop=None):
    """rec: dict of the robot recording; ball0: xyz of the ball centre; racket0: (x, y, yaw).
    Returns per recorded frame: ball position, racket position and matrix, hand link poses."""
    cfg = {**PHYS, **(cfg or {})}
    m = build(cfg)
    d = mujoco.MjData(m)
    t = np.asarray(rec['t'], float)
    t = t - t[0]
    dt = m.opt.timestep
    nframes = len(t)
    nsettle = int(round(settle / dt))
    nsteps = int(np.ceil(t[-1] / dt)) + 1
    if stop is not None and stop < nframes:          # used when fitting: simulate only the first `stop` frames
        nframes, t = stop, t[:stop]
        nsteps = int(np.ceil(t[-1] / dt)) + 1
    ts = np.r_[np.zeros(nsettle), np.arange(nsteps) * dt]
    mot = {s: Motion(rec['t'] - rec['t'][0], rec, s, ts) for s in ('left', 'right')}
    for s in mot:
        mot[s].v[:nsettle] = 0
        mot[s].w[:nsettle] = 0
        mot[s].target = mot[s].target + cfg['squeeze_l' if s == 'left' else 'squeeze_r'] * hands.flexion_joints()

    def adr(name):
        j = m.joint(name).id
        return int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])

    hand = {}
    for s in ('left', 'right'):
        names = [f'{s}_{l["name"]}' for l in hands.links(s)]
        hand[s] = dict(free=adr(s + '_free'),
                       qadr=np.array([adr(n)[0] for n in names]),
                       act=np.array([next(a for a in range(m.nu) if m.actuator_trnid[a, 0] == m.joint(n).id) for n in names]),
                       bodies=[m.body(n).id for n in [s + '_wrist'] + names])
    bq, bv = adr('ball_free')
    rq, rv = adr('racket_free')
    for s, h in hand.items():
        qa, va = h['free']
        d.qpos[qa:qa + 3] = mot[s].p[0]
        d.qpos[qa + 3:qa + 7] = mot[s].q[0]
        d.qpos[h['qadr']] = mot[s].target[0]
    x, y, yaw = racket0
    z, pitch = racket_rest_tilt()
    d.qpos[rq:rq + 3] = [x, y, z + 0.0005]
    d.qpos[rq + 3:rq + 7] = quat_from_mat(Rot.from_euler('ZY', [yaw, pitch]).as_matrix())
    d.qpos[bq:bq + 3] = ball0
    d.qpos[bq + 3] = 1
    rid, bid = m.body('racket').id, m.body('ball').id

    frame_step = nsettle + np.round(t / dt).astype(int)
    out = dict(ball=np.zeros((nframes, 3)), racket_p=np.zeros((nframes, 3)), racket_R=np.zeros((nframes, 3, 3)),
               hands={s: [None] * nframes for s in hand})
    k = 0
    for i in range(len(ts)):
        for s, h in hand.items():
            mo = mot[s]
            qa, va = h['free']
            d.qpos[qa:qa + 3] = mo.p[i]
            d.qpos[qa + 3:qa + 7] = mo.q[i]
            d.qvel[va:va + 3] = mo.v[i]
            d.qvel[va + 3:va + 6] = mo.w[i]
            d.ctrl[h['act']] = mo.target[i]
        if i == nsettle // 2:
            # the ball is placed where the first frame shows it, after the racket has come to rest
            d.qpos[bq:bq + 3] = ball0
            d.qvel[bv:bv + 6] = 0
        while k < nframes and frame_step[k] == i:
            mujoco.mj_kinematics(m, d)
            out['ball'][k] = d.xpos[bid]
            out['racket_p'][k] = d.xpos[rid]
            out['racket_R'][k] = d.xmat[rid].reshape(3, 3)
            for s, h in hand.items():
                out['hands'][s][k] = (d.xpos[h['bodies']].copy(), d.xmat[h['bodies']].reshape(-1, 3, 3).copy())
            k += 1
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            break
    for j in range(k, nframes):            # only reached if the integration blew up
        out['ball'][j], out['racket_p'][j], out['racket_R'][j] = out['ball'][k - 1], out['racket_p'][k - 1], out['racket_R'][k - 1]
        for s in hand:
            out['hands'][s][j] = out['hands'][s][k - 1]
    return out
