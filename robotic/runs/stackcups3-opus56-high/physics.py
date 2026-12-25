"""Rigid-body physics of the scene (MuJoCo, CPU). The robot is a kinematic body that follows the recorded
joints; the cups are free bodies that only feel gravity, contact and friction."""
import numpy as np, mujoco
from scipy.interpolate import PchipInterpolator
A = np.array([0, 0, .28503, -.02198, 0, 0]); AL = np.array([0, -np.pi/2, 0, np.pi/2, -np.pi/2, np.pi/2])
TH = np.array([0, -np.radians(172.22), -np.radians(102.78), 0, 0, 0]); DD = np.array([.123, 0, 0, .25075, 0, .091])
DEF = dict(tc=.006, dr=1., mu=.9, mu_t=.004, mu_r=.0005, mu_floor=.5, mu_cup=.35, mass=.010, delta=-.0005, padx=.010, xoff=0., dt=.002, nw=20, tip=0., side=.25, fw=.8)

def fk(q, dq):
    """link frames (n,7,4,4) of the arm; modified DH"""
    q = np.atleast_2d(q) + dq; n = len(q); T = np.tile(np.eye(4), (n, 1, 1)); out = [T]
    for i in range(6):
        t = q[:, i] + TH[i]; co, s = np.cos(t), np.sin(t); ca, sa = np.cos(AL[i]), np.sin(AL[i]); z = np.zeros(n)
        M = np.array([[co, -s, z, z+A[i]], [s*ca, co*ca, z-sa, z-sa*DD[i]], [s*sa, co*sa, z+ca, z+ca*DD[i]], [z, z, z, z+1]]).transpose(2, 0, 1)
        T = T @ M; out.append(T)
    return np.stack(out, 1)

def quat(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel()); return q
def s_(v): return ' '.join(f'{x:.7g}' for x in np.ravel(v))

PR = .004
def finger_poly(): # (y outward from the pad face, z along the hand)
    return np.array([[.0035, .096], [.0035, .147], [.005, .151], [.010, .151], [.018, .130], [.030, .110], [.036, .096]])

def build(cup, floor, prm):
    Rl, Rw, Rt, H, _ = cup; P = {**DEF, **prm}; N = int(P['nw']); assets = []; geoms = []
    # hollow cup: N wall panels, closed end, rim
    th = np.linspace(0, 2*np.pi, N+1); tw = .0025; m = P['mass']
    rad = lambda z: Rw + (Rt-Rw)*z/H
    for i in range(N):
        v = []
        for a in (th[i], th[i+1]):
            for z in (.004, H-.001):
                for r in (rad(z), rad(z)-tw): v.append([r*np.cos(a), r*np.sin(a), z])
        assets.append(f'<mesh name="w{i}" vertex="{s_(v)}"/>')
        geoms.append(f'<geom class="cup" type="mesh" mesh="w{i}" mass="{m*.6/N:.6g}"/>')
        a = (th[i]+th[i+1])/2; r = Rl-.002; l = np.pi*r/N
        geoms.append(f'<geom class="cup" type="capsule" size=".002" fromto="{s_([r*np.cos(th[i]), r*np.sin(th[i]), .002, r*np.cos(th[i+1]), r*np.sin(th[i+1]), .002])}" mass="{m*.2/N:.6g}"/>')
    geoms.append(f'<geom class="cup" type="cylinder" size="{Rt-.0003:.5g} .0015" pos="0 0 {H-.0015:.5g}" mass="{m*.2:.6g}"/>')
    a = np.linspace(0, 2*np.pi, 48, endpoint=False); v = np.vstack([np.c_[r*np.cos(a), r*np.sin(a), 0*a+z] for r, z in ((Rw, .003), (Rt, H))])
    assets.append(f'<mesh name="cone" vertex="{s_(v)}"/>'); geoms.append('<geom class="cone" type="mesh" mesh="cone" mass="0"/>')
    cups = ''.join(f'<body name="cup{c}"><freejoint/>{"".join(geoms)}</body>' for c in range(3))
    pads = {}; poly = finger_poly(); poly[:, 1] += P['tip']; poly[:, 0] = .0035+(poly[:, 0]-.0035)*P['fw']; px = P['padx']
    for s, nm in ((1, 'fl'), (-1, 'fr')):
        v = [[x+P['xoff'], s*y, z] for x in (-px, px) for y, z in poly]; assets.append(f'<mesh name="{nm}" vertex="{s_(v)}"/>')
        pads[nm] = ''.join(f'<geom class="pad" pos="{x+P["xoff"]:.5g} {s*PR} {z:.5g}"/>' for x in np.linspace(-px+.001, px-.001, 5) for z in np.linspace(.100, .151+P['tip']-PR, 7))
    body = ''; end = ''
    for i in range(6):
        Rx = np.array([[1, 0, 0], [0, np.cos(AL[i]), -np.sin(AL[i])], [0, np.sin(AL[i]), np.cos(AL[i])]])
        pos = [A[i], -np.sin(AL[i])*DD[i], np.cos(AL[i])*DD[i]]
        body += f'<body name="l{i+1}" pos="{s_(pos)}" quat="{s_(quat(Rx))}" gravcomp="1"><joint name="j{i+1}" axis="0 0 1" armature="1e4"/><inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>'; end += '</body>'
    hand = ('<geom class="rob" type="box" pos="0 0 .045" size=".035 .040 .045"/><geom class="rob" type="box" pos="-.078 -.035 .030" size=".014 .045 .014"/>'
            + ''.join(f'<body name="{n}" gravcomp="1"><joint name="{n}" type="slide" axis="0 1 0" armature="1e4"/><inertial pos="0 0 .12" mass="50" diaginertia="1 1 1"/><geom class="fing" type="mesh" mesh="{n}"/>{pads[n]}</body>' for n in ('fl', 'fr')))
    zt, tx, ty = floor; nrm = np.array([-tx, -ty, 1.]); nrm /= np.linalg.norm(nrm); q = np.r_[1+nrm[2], np.cross([0, 0, 1], nrm)]; q /= np.linalg.norm(q)
    xml = f'''<mujoco><compiler angle="radian" inertiafromgeom="auto"/>
<option timestep="{P['dt']}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10" iterations="60" noslip_iterations="4"/>
<size memory="60M"/><default>
<default class="cup"><geom contype="1" conaffinity="7" condim="4" friction="{P['mu_cup']} .002 .0001" solref=".006 1" solimp=".9 .98 .001"/></default>
<default class="rob"><geom contype="2" conaffinity="1" condim="4" friction="{P['mu']} .002 .0001"/></default>
<default class="fing"><geom contype="2" conaffinity="1" condim="3" priority="2" friction="{P['side']} .002 .0001"/></default>
<default class="cone"><geom contype="8" conaffinity="8"/></default>
<default class="pad"><geom type="sphere" size="{PR}" contype="8" conaffinity="8" condim="4" priority="3" friction="{P['mu']} {P['mu_t']} {P['mu_r']}" solref="{P['tc']} {P['dr']}" solimp=".95 .99 .001"/></default></default>
<asset>{''.join(assets)}</asset><worldbody>
<geom name="floor" type="plane" size="3 3 .1" pos="0 0 {zt}" quat="{s_(q)}" contype="4" conaffinity="1" condim="4" priority="1" friction="{P['mu_floor']} .003 .0001" solref=".006 1" solimp=".9 .98 .001"/>
{body}{hand}{end}{cups}</worldbody></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml), P

def simulate(t, joints, grip, cup, floor, dq, xy0, prm={}, log=None, lag=0., at=None):
    """one forward run. returns cup poses (n,3,7) and the arm link frames (n,7,4,4)"""
    m, P = build(cup, floor, prm); d = mujoco.MjData(m); dt = m.opt.timestep; at = t+lag if at is None else np.asarray(at, float); n = len(at) # at: moments to report
    f = PchipInterpolator(t, np.c_[joints+dq, grip/2+P['delta'], -(grip/2+P['delta'])], axis=0); fv = f.derivative()
    ra = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in ('j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'fl', 'fr')]
    rd = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in ('j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'fl', 'fr')]
    cb = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'cup{c}') for c in range(3)]
    zt, tx, ty = floor
    for c in range(3):
        a = m.jnt_qposadr[m.body_jntadr[cb[c]]]; x, y = xy0[c]; d.qpos[a:a+7] = [x, y, zt+tx*x+ty*y, 1, 0, 0, 0]
    off = np.array(TH); steps = int(round((t[-1]-t[0])/dt)); tt = np.clip(t[0]+dt*np.arange(steps+1), t[0], t[-1]); Q = f(tt); QV = fv(tt); Q[:, :6] += off
    out = np.zeros((n, 3, 7)); k = 0
    for s in range(steps+1):
        d.qpos[ra] = Q[s]; d.qvel[rd] = QV[s]         # the recorded motion moves the robot, nothing else
        while k < n and at[k] <= tt[s]+dt/2:
            for c in range(3):
                a = m.jnt_qposadr[m.body_jntadr[cb[c]]]; out[k, c] = d.qpos[a:a+7]
            if log is not None: log(k, m, d)
            k += 1
        mujoco.mj_step(m, d)
    while k < n: out[k] = out[k-1]; k += 1
    return out, fk(f(np.clip(at, t[0], t[-1]))[:, :6]-dq, dq)
