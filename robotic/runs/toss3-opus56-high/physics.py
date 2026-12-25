"""Rigid body simulation (MuJoCo). The fingers follow the recorded joints; the cubes are free bodies moved by contact only."""
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Ro
from scene import Motion

# finger contact shapes in mm, frame of the link: boxes (x0, x1, y0, y1) with the stepped grip pads, and the round finger end (x, y, r)
FIX = dict(boxes=[(9, 20, -69, -42), (8, 19, -89, -69), (7, 17, -99, -89), (6, 13, -106, -99), (17, 28, -76, -44), (1, 40, -41, -7)], end=(9.2, -106.0, 3.2))
MOV = dict(boxes=[(-9, 7, -65, -25), (-10.5, 3, -76, -65), (-12.5, -4, -81, -76), (-14, 14, -25, 11)], end=(-9.3, -81.8, 3.2))


def finger_xml(name, g, p, shift):
    out = []; zc, hw = p['pad_z'] * (1 if name == 'jaw' else -1), p['pad_w']
    for i, (x0, x1, y0, y1) in enumerate(g['boxes']):
        w = hw if y1 < -24.5 else 20.; x0 = x0 - shift
        out.append(f'<geom class="pad" type="box" pos="{(x0+x1)/2e3} {(y0+y1)/2e3} {zc/1e3}" size="{(x1-x0)/2e3} {(y1-y0)/2e3} {w/1e3}"/>')
    x, y, r = g['end']; x -= shift; h = max(hw - r, 1.)
    out.append(f'<geom class="pad" type="capsule" fromto="{x/1e3} {y/1e3} {(zc-h)/1e3} {x/1e3} {y/1e3} {(zc+h)/1e3}" size="{r/1e3}"/>')
    return f'<body name="{name}" gravcomp="1" pos="0 0 1"><freejoint/><inertial pos="0 0 0" mass="2000" diaginertia="200 200 200"/>{"".join(out)}</body>'


def build(p, red, black):
    s, b = p['red'], p['black']; h = p['table']
    cube = lambda n, q, sz, m: (f'<body name="{n}" pos="{q[0]} {q[1]} {h+sz[2]/2}" euler="0 0 {np.degrees(q[2])}"><freejoint/>'
                                f'<geom class="{n}" type="box" size="{sz[0]/2} {sz[1]/2} {sz[2]/2}" mass="{m}"/></body>')
    xml = f'''<mujoco><option timestep="{p['dt']}" cone="elliptic" impratio="{p['impratio']}" integrator="implicitfast" iterations="50" tolerance="1e-10" noslip_iterations="{p['noslip']}"/>
<size memory="8M"/><default>
<default class="pad"><geom contype="1" conaffinity="0" priority="2" condim="4" friction="{p['mu_pad']} {p['tor_pad']} 0.0001" solref="{p['tc_pad']} {p['dr_pad']}" solimp="{p['imp_pad']} 0.98 0.001"/></default>
<default class="red"><geom priority="1" contype="2" conaffinity="7" condim="{p['cd_tab']}" friction="{p['mu_tab']} {p['tor_tab']} {p['roll_tab']}" solref="{p['tc_tab']} {p['dr_tab']}" solimp="{p['imp_tab']} 0.98 0.001"/></default>
<default class="black"><geom contype="2" conaffinity="7" condim="4" friction="{p['mu_black']} .001 0.0001" solref="{p['tc_tab']} {p['dr_tab']}"/></default></default>
<worldbody><geom name="table" type="plane" pos="0 0 {h}" size="3 3 .1" contype="4" conaffinity="2" friction="0.01 0 0" condim="1"/>
{finger_xml('jaw', FIX, p, 0.)}{finger_xml('mov', MOV, p, p['pad_in'])}
{cube('red', red, (s, s, s), 1000*p['rho']*s**3)}{cube('black', black, b, 1000*b[0]*b[1]*b[2]) if black is not None else ''}
</worldbody></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)


def simulate(rob, p, red, black, sub=1):
    """-> dict of poses at the exposure times of the video frames; sub > 1 gives sub samples inside each exposure (motion blur)."""
    m = build(p, red, black); d = mujoco.MjData(m); mo = Motion(rob, p); dt = p['dt']
    tf = np.asarray(rob['t'], float) - p['lag']; ts0 = tf[0] - p['shutter']; N = int(np.ceil((tf[-1] + p['shutter'] - ts0) / dt)) + 2
    ts = ts0 + dt * np.arange(N + 1); L = mo(ts); P = {}
    for k in ('jaw', 'mov'):
        R, T = L[k]; r = Ro.from_matrix(R); w = (r[:-1].inv() * r[1:]).as_rotvec() / dt
        P[k] = np.c_[T[:-1], r[:-1].as_quat()[:, [3, 0, 1, 2]]], np.c_[np.diff(T, axis=0) / dt, w]
    qp = np.concatenate([P['jaw'][0], P['mov'][0]], 1); qv = np.concatenate([P['jaw'][1], P['mov'][1]], 1)
    X = np.zeros((N, m.nq - 14))
    for i in range(N):
        d.qpos[:14] = qp[i]; d.qvel[:12] = qv[i]      # robot bodies only
        X[i] = d.qpos[14:]
        mujoco.mj_step(m, d)
    off = np.array([0.]) if sub == 1 else np.linspace(-.5, .5, sub) * p['shutter']
    ti = (tf[:, None] + off[None]).ravel(); idx = np.clip(np.round((ti - ts0) / dt).astype(int), 0, N - 1); n = len(tf), len(off)
    out = {'t': ti.reshape(n)}
    for j, k in enumerate(['red', 'black'][:X.shape[1] // 7]):
        x = X[idx, 7 * j:7 * j + 7]; out[k] = (Ro.from_quat(x[:, [4, 5, 6, 3]]).as_matrix().reshape(*n, 3, 3), x[:, :3].reshape(*n, 3))
    out['links'] = {k: (R.reshape(*n, 3, 3), T.reshape(*n, 3)) for k, (R, T) in mo(ti).items()}
    return out
