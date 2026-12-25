"""Scene model: calibrated camera, robot kinematics, MuJoCo scene (hands, racket, ball, table)."""
import json, os
import numpy as np
import mujoco
from scipy.linalg import cho_factor, cho_solve
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
CAL = json.load(open(os.path.join(HERE, 'calib.json')))
CAM_R, CAM_T, CAM_F, CAM_K1 = np.array(CAL['cam_R']), np.array(CAL['cam_t']), CAL['f'], CAL['k1']
HOLES = np.array(CAL['holes'])
SIDES = ('left', 'right')

# physical / geometric parameters (metres, kg, s)
P = dict(
    ball_r=.0296, ball_m=.012, table_z=.9575, rim_R=.1170, rim_r=.0095, rim_z=-.0084, net_z=-.0086,
    rack_m=.11, head=.55, handle_r=.0157, handle_z=-.0015, grip_a=-.277, grip_b=-.193,
    mu_grip=1.0, mu_ball=.9, mu_net=.7, mu_table=.6, roll=.0006, net_roll=.0012,
    kd=.3, ball_soft=.02, grip_soft=.012, net_soft=.012, ball_damp=1.0,
    lam_f=3e-5, lam=3e-5, shift=.03, shift_l=.0, dt=.002,
    sq_l=.0, sq_r=.0, sq_t=.0, handle_dz=.0, dlx=.0, dly=.0, dlz=.0, drx=.0, dry=.0, drz=.0,
    mu_palm=1.0, tip_r=.008, pad_l=.0027, pad_r=.0027, palm_y_l=-.0125, palm_y_r=-.0125, mu_rim=.2, rim_roll=.0002, rim_soft=.008, rim_damp=1., sqb_r=.0, sqi_r=.0, sqm_r=.0, tors=.002, tors_b=.001, kp_l=20., kp_r=20., fmax_l=4., fmax_r=4.,
    sqt_l=.0, sqb_l=.0, sqi=.0, sqm=.0, sqp=.0, palm_rx=.0, palm_rz=.0,
)


def project(X):
    """robot frame (m) -> pixels"""
    c = (np.asarray(X) - CAM_T) @ CAM_R
    x = c[..., :2] / c[..., 2:]
    return x * (1 + CAM_K1 * (x ** 2).sum(-1, keepdims=True)) * CAM_F + np.array([320., 240.]), c[..., 2]


def pixel_rays(uv):
    """pixels -> unit rays in the robot frame"""
    y = (np.asarray(uv, float) - np.array([320., 240.])) / CAM_F
    x = y.copy()
    for _ in range(4):
        x = y / (1 + CAM_K1 * (x ** 2).sum(-1, keepdims=True))
    d = np.concatenate([x, np.ones(x.shape[:-1] + (1,))], -1)
    return (d / np.linalg.norm(d, axis=-1, keepdims=True)) @ CAM_R.T


# ---------------------------------------------------------------- robot motion
def unsmooth(Y, lam, shift=0., W=16, sub=3, pad=12):
    """The recording is a 16-sample (0.53 s) moving average of a 30 Hz signal (its spectrum has the zeros of that filter).
    Return the 30 Hz signal: regularised least-squares inverse of the average. Row pad + sub*k is recorded frame k."""
    n = len(Y); N = (n - 1) * sub + 1 + 2 * pad; B = np.zeros((n, N)); a = np.arange(N)
    for k in range(n):
        c = k * sub + pad + shift * sub
        ov = np.clip(np.minimum(a + .5, c + W / 2) - np.maximum(a - .5, c - W / 2), 0, 1); B[k] = ov / ov.sum()
    D = np.diff(np.eye(N), 3, axis=0) * sub ** 3; E = np.zeros((2 * pad, N))
    for j in range(pad):
        E[j, j], E[j, j + 1], E[pad + j, N - 1 - j], E[pad + j, N - 2 - j] = 1, -1, 1, -1
    return cho_solve(cho_factor(B.T @ B + lam * D.T @ D + 1e-4 * E.T @ E), B.T @ Y)


def wrist(side, J):
    """forward kinematics of the arm, fitted to the recorded wrist poses"""
    x = np.array(CAL['fk'][side]); n = len(J)
    Rm = np.tile(R.from_rotvec(x[3:6]).as_matrix(), (n, 1, 1)); p = np.zeros((n, 3)) + x[:3]
    for k in range(6):
        w = x[6 + 6 * k:9 + 6 * k]; w = w / np.linalg.norm(w)
        Rm = Rm @ R.from_rotvec(w * J[:, k:k + 1]).as_matrix(); p = p + Rm @ x[9 + 6 * k:12 + 6 * k]
    return p, Rm @ R.from_rotvec(x[42:45]).as_matrix()


class Motion:
    """continuous motion of one hand base and its 12 finger joints, time in s"""
    def __init__(s, rob, side, p):
        sh = p['shift'] + (p['shift_l'] if side == 'left' else 0.)      # small time offset of the recording, in frames
        Z = np.hstack([unsmooth(rob['joints_' + side], p['lam'], sh), unsmooth(rob['fingers_' + side], p['lam_f'], sh)]); t = (np.arange(len(Z)) - 12) / 30.
        s.side, s.J, s.F = side, CubicSpline(t, Z[:, :6]), CubicSpline(t, Z[:, 6:])
        k = 'Rr tr'.split() if side == 'right' else 'Rl tl'.split()
        s.Rh, s.th = np.array(CAL[k[0]]), np.array(CAL[k[1]])
        s.th = s.th + s.Rh @ np.array([p[f'd{side[0]}{a}'] for a in 'xyz'])      # small mounting offset (hand frame)
        q = p['sq_' + side[0]]; s.sq = np.array([0, p['sq_t'], p['sq_t'], 0] + [q] * 8)
        if side == 'left': s.sq = s.sq + np.array([p['sqb_l'], p['sqt_l'], p['sqt_l']] + [0] * 9) + np.array([0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0]) * p['sqi'] + np.array([0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0]) * p['sqm'] + np.array([0] * 10 + [1, 1]) * p['sqp']
        else: s.sq = s.sq + np.array([p['sqb_r'], 0, 0, 0, p['sqi_r'], p['sqi_r'], p['sqm_r'], p['sqm_r'], 0, 0, 0, 0])
          # the motors push a little past the measured angle

    def sample(s, t):
        q, Rm = wrist(s.side, s.J(t))
        return q + Rm @ s.th, Rm @ s.Rh, s.F(t) + s.sq


# ---------------------------------------------------------------- hand (RobotEra XHand, 12 joints), right hand; left = mirror in x
def hand_xml(side, p, V=None):
    V = V or {}; vis = lambda b: ''.join(V.get(b, []))
    g = {k: np.array(v) for k, v in CAL['g'].items()}; m = 1. if side == 'right' else -1.
    M = np.array([m, 1, 1]); v = lambda a: ' '.join('%.5f' % c for c in np.asarray(a) * M)
    # a reflection turns the axis w of a rotation into -(M w)
    ax = lambda a: ' '.join('%.5f' % c for c in (np.asarray(a) / np.linalg.norm(a) * M * m))
    s = side[0]; pad = p['pad_' + s]; py = p['palm_y_' + s]; o = []
    fr = f'friction="{p["mu_grip"]} .005 .0002" solref="{p["grip_soft"]} 1" solimp=".7 .97 .004"'
    cap = lambda a, b, r, n: o.append(f'<geom name="{s}_{n}" class="hand" type="capsule" fromto="{v(a)} {v(b)}" size="{r + pad:.5f}" {fr}/>')
    J = lambda n, a, lo, hi: o.append(f'<joint name="{s}_{n}" class="fin" axis="{ax(a)}" range="{lo} {hi}"/>')
    I = '<inertial pos="0 0 0" mass=".02" diaginertia="1e-5 1e-5 1e-5"/>'
    o.append(f'<body name="{s}_base" gravcomp="1"><freejoint name="{s}_root"/><inertial pos="0 0 .05" mass="2000" diaginertia="200 200 200"/>')
    for n, (c, h) in dict(palm=((-.004, (.0245 + py) / 2, .050), (.041, (.0245 - py) / 2, .041)), heel=((-.002, .004, .0), (.033, .017, .03))).items():
        e = f'{p["palm_rx"]} 0 {m * p["palm_rz"]}' if n == 'palm' and s == 'l' else '0 0 0'
        o.append(f'<geom name="{s}_{n}" class="hand" type="box" pos="{v(c)}" euler="{e}" size="{h[0]} {h[1]} {h[2]}" {fr}/>')
    o.append(vis('base'))
    # thumb
    o.append(f'<body name="{s}_t0" pos="{v(g["tb"])}" gravcomp="1">{I}'); J('j0', g['a1'], -.3, 2.2); cap([0, 0, 0], g['o1'], .0105, 't0'); o.append(vis('t0'))
    o.append(f'<body name="{s}_t1" pos="{v(g["o1"])}" gravcomp="1">{I}'); J('j1', g['a2'], -1, 1.9); cap([0, 0, 0], g['u'], .0095, 't1'); o.append(vis('t1'))
    o.append(f'<body name="{s}_t2" pos="{v(g["u"])}" gravcomp="1">{I}'); J('j2', g['a2'], -.3, 1.9)
    cap([0, 0, 0], g['tt'] * (1 - .0085 / np.linalg.norm(g['tt'])), .0085, 't2'); o.append(vis('t2') + '</body></body></body>')
    # fingers
    y, z = g['ib'][1], g['ib'][2] + g['i1'][2]
    for n, (c, j1, j2) in dict(index=(None, 4, 5), mid=((.004, y, z + .0005), 6, 7), ring=((-.016, y, z - .0025), 8, 9), pinky=((-.036, y, z - .0055), 10, 11)).items():
        if n == 'index':
            o.append(f'<body name="{s}_{n}0" pos="{v(g["ib"])}" gravcomp="1">{I}'); J('j3', [0, 1, 0], -.3, .5); c = g['i1']
        o.append(f'<body name="{s}_{n}1" pos="{v(c)}" gravcomp="1">{I}'); J(f'j{j1}', [1, 0, 0], -.3, 2.1); cap([0, 0, 0], g['i2'], .0085, n + '1'); o.append(vis(n + '1'))
        o.append(f'<body name="{s}_{n}2" pos="{v(g["i2"])}" gravcomp="1">{I}'); J(f'j{j2}', [1, 0, 0], -.3, 2.1)
        cap([0, 0, 0], g['it'] * (1 - .008 / np.linalg.norm(g['it'])), p['tip_r'], n + '2'); o.append(vis(n + '2') + '</body></body>' + ('</body>' if n == 'index' else ''))
    o.append('</body>')
    return '\n'.join(o)


AXIS = np.radians(-2.2)      # handle axis in the racket frame (mirror axis of the nine holes)
AX = lambda x, y=0.: np.array([x * np.cos(AXIS) - y * np.sin(AXIS), x * np.sin(AXIS) + y * np.cos(AXIS)])
ARMS = [np.array([AX(x, m * y) for x, y in ((-.190, .008), (-.160, .011), (-.140, .020), (-.124, .032), (-.106, .056))]) for m in (1, -1)]


def scene_xml(p, xy_ball, rack, look=None):
    look = look or {}
    x, y, yaw = rack; o = []
    zr, zb = p['rim_z'] - p['rim_r'], p['handle_z'] + p['handle_dz'] - p['handle_r']      # lowest points of rim and handle end
    xb = abs(p['grip_a']) + .008; pit = max(0., np.arcsin((zr - zb) / (p['rim_R'] + xb))); rz = p['table_z'] + p['rim_R'] * np.sin(pit) - p['rim_z'] * np.cos(pit) + p['rim_r']      # at rest on both
    mr = p['rack_m']; q = ' '.join('%.7f' % c for c in np.roll((R.from_rotvec([0, 0, yaw]) * R.from_rotvec([0, pit, 0])).as_quat(), 1))
    N = 32; a = np.linspace(0, 2 * np.pi, N + 1); X = np.c_[np.cos(a), np.sin(a)] * p['rim_R']
    sg = lambda A, B, r, c, n: o.append(f'<geom name="{n}" class="rack" type="capsule" fromto="{A[0]:.5f} {A[1]:.5f} {A[2]:.5f} {B[0]:.5f} {B[1]:.5f} {B[2]:.5f}" size="{r:.5f}" mass="{c:.5f}"/>')
    for i in range(N): sg([*X[i], p['rim_z']], [*X[i + 1], p['rim_z']], p['rim_r'], p['head'] * mr / N, f'rim{i}')
    for j, A in enumerate(ARMS):
        for i in range(len(A) - 1): sg([*A[i], p['rim_z']], [*A[i + 1], p['rim_z']], .0085, (.99 - p['head']) * .3 * mr / 8, f'arm{j}_{i}')
    ra, rb, hz = p['grip_a'], p['grip_b'], p['handle_z']
    hr, h0 = p['handle_r'], hz + p['handle_dz']; A, B, C = AX(ra), AX(rb), AX(ra - .008)
    o.append(f'<geom name="grip" class="rack" type="capsule" fromto="{A[0]} {A[1]} {h0} {B[0]} {B[1]} {hz}" size="{hr}" mass="{(.99 - p["head"]) * .6 * mr}"/>')
    o.append(f'<geom name="butt" class="rack" type="capsule" fromto="{C[0]} {C[1]} {h0} {A[0]} {A[1]} {h0}" size="{hr}" mass="{(.99 - p["head"]) * .1 * mr}"/>')
    o.append(f'<geom name="net" type="cylinder" pos="0 0 {p["net_z"]}"  group="3" size="{p["rim_R"] - .004} .0015" mass="{.01 * mr}" contype="0" conaffinity="0"/>')
    r = p['ball_r']; pairs = []
    pr = lambda g1, g2, mu, ro, sr, si='.8 .97 .004', dr=1., to=.001: pairs.append(f'<pair geom1="{g1}" geom2="{g2}" condim="6" friction="{mu} {mu} {to} {ro} {ro}" solref="{sr} {dr}" solimp="{si}"/>')
    pr('ball', 'table', p['mu_table'], p['roll'], .008)
    pr('ball', 'net', p['mu_net'], p['net_roll'], p['net_soft'], dr=p['ball_damp'])
    rack = [f'rim{i}' for i in range(N)] + [f'arm{j}_{i}' for j, A in enumerate(ARMS) for i in range(len(A) - 1)] + ['grip', 'butt']
    for n in rack:
        pr('ball', n, p['mu_rim'], p['rim_roll'], p['rim_soft'], dr=p['rim_damp']); pr('table', n, p['mu_table'], .0001, .008)
    for s in 'lr':
        for n in ('palm', 'heel', 't0', 't1', 't2', *[f + k for f in ('index', 'mid', 'ring', 'pinky') for k in '12']):
            pr('ball', f'{s}_{n}', p['mu_ball'], .0005, p['ball_soft'], '.5 .95 .008', to=p['tors_b'])
            for n2 in rack:
                pr(f'{s}_{n}', n2, p['mu_palm'] if n in ('palm', 'heel') else p['mu_grip'], .0002, p['grip_soft'], '.6 .97 .004', to=p['tors'])
    act = ''.join(f'<position name="{s}_a{j}" joint="{s}_j{j}" kp="{p["kp_" + s]}" kv="{p["kd"]}" forcerange="-{p["fmax_" + s]} {p["fmax_" + s]}"/>' for s in 'lr' for j in range(12))
    return f'''<mujoco><compiler angle="radian" autolimits="true"/><option timestep="{p['dt']}" integrator="implicitfast" cone="elliptic" impratio="5" iterations="40"/>
<size memory="60M"/><visual>{look.get('visual', '')}<global offwidth="1280" offheight="960"/></visual>
<default><default class="hand"><geom contype="0" conaffinity="0" mass="0" group="3"/></default><default class="rack"><geom contype="0" conaffinity="0" group="3"/></default>
<default class="vis"><geom contype="0" conaffinity="0" group="2" mass="0"/></default><default class="fin"><joint armature=".002" damping=".02" limited="false"/></default></default>
<worldbody><geom name="table" group="3" type="box" pos=".7 0 {p['table_z'] - .05}" size=".6 .8 .05" contype="0" conaffinity="0"/>
<body name="ball" pos="{xy_ball[0]} {xy_ball[1]} {p['table_z'] + r}"><freejoint name="ball"/><geom name="ball" group="2" rgba="1 .79 .13 1" type="sphere" size="{r}" mass="{p['ball_m']}" contype="0" conaffinity="0"/></body>
<body name="racket" pos="{x} {y} {rz + .0003}" quat="{q}"><freejoint name="racket"/>{''.join(o)}{look.get('racket', '')}</body>
{hand_xml('left', p, look.get('left'))}
{hand_xml('right', p, look.get('right'))}
{look.get('world', '')}</worldbody><asset>{look.get('asset', '')}</asset><actuator>{act}</actuator><contact>{''.join(pairs)}</contact></mujoco>'''


def simulate(rob, xy_ball, rack, p=None):
    """run the physics once. Returns dict of body/geom poses at every recorded frame."""
    p = {**P, **(p or {})}
    m = mujoco.MjModel.from_xml_string(scene_xml(p, xy_ball, rack)); d = mujoco.MjData(m)
    t = np.asarray(rob['t'], float); t = t - t[0]; dt = p['dt']; n = int(round(t[-1] / dt)) + 1
    ts = np.arange(n + 1) * dt; H = {}
    for s in SIDES:
        pos, Rm, F = Motion(rob, s, p).sample(ts); q = R.from_matrix(Rm)
        v = np.gradient(pos, dt, axis=0); w = np.zeros_like(v); w[:-1] = (q[:-1].inv() * q[1:]).as_rotvec() / dt; w[-1] = w[-2]
        Q = q.as_quat()[:, [3, 0, 1, 2]]
        k = s[0]; jr = m.joint(f'{k}_root'); fj = [m.joint(f'{k}_j{j}').qposadr[0] for j in range(12)]
        ac = [m.actuator(f'{k}_a{j}').id for j in range(12)]
        H[s] = (pos, Q, v, w, F, jr.qposadr[0], jr.dofadr[0], fj, ac)
        d.qpos[fj] = F[0]
    out = {k: [] for k in ('qpos', 'xpos', 'xmat', 'gpos', 'gmat', 'ncon')}; want = np.round(t / dt).astype(int); nx = 0
    for i in range(n):
        for pos, Q, v, w, F, a, b, fj, ac in H.values():      # the recording moves the bodies of the robot and nothing else
            d.qpos[a:a + 3] = pos[i]; d.qpos[a + 3:a + 7] = Q[i]; d.qvel[b:b + 3] = v[i]; d.qvel[b + 3:b + 6] = w[i]; d.ctrl[ac] = F[i]
        if nx < len(want) and i == want[nx]:
            mujoco.mj_kinematics(m, d)
            out['qpos'].append(d.qpos.copy()); out['xpos'].append(d.xpos.copy()); out['xmat'].append(d.xmat.reshape(-1, 3, 3).copy())
            out['gpos'].append(d.geom_xpos.copy()); out['gmat'].append(d.geom_xmat.reshape(-1, 3, 3).copy()); out['ncon'].append(d.ncon); nx += 1
        mujoco.mj_step(m, d)
    out = {k: np.array(v) for k, v in out.items()}; out['model'] = m; out['p'] = p; out['J'] = {s: Motion(rob, s, p).J(t) for s in SIDES}; out['ball'] = m.body('ball').id; out['racket'] = m.body('racket').id
    return out
