"""MuJoCo model: rope (chain of capsules with bending stiffness), loose hex ring threaded on it, table, SO-100 arm.
The arm joints follow the recording; the rope and the ring are free bodies and feel only contact, friction,
gravity and the inner forces of the rope."""
import numpy as np, mujoco
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as R
from geom import *

DEF = dict(nseg=30, dt=.002, rope_m=.006, bead_m=.006, EI=6e-5, damp=2e-5, set=.8, fl=0.,
           mu_t=.45, mu_f=1.0, mu_b=.25, gap=.004, tsr=.006, fsr=.006, fw=.003, rc=.9, kc=.85,
           lag=0., hx=0., hy=0., hz=0., tipl=.0, tipw=.0, gapf=.0015, bsol=.004, impr=10., noslip=4, kst=1., ky=1e3, tor=.003, ke=.0, mccd=0, mu_g=None)          # ky: elastic limit of the bend, 1/m

def quat(Rm):
    q = R.from_matrix(Rm).as_quat(); return q[[3, 0, 1, 2]]

def fmt(v): return ' '.join('%.7g' % x for x in np.ravel(v))

def ground(P):
    """level ground made of coplanar boxes in the frame of the sheet: paper in the middle, bare stone around it"""
    c = paper_corners(TABLE); m = c.mean(0); u = c[1] - c[0]; a, b = np.linalg.norm(u) / 2, np.linalg.norm(c[3] - c[0]) / 2; ang = np.arctan2(u[1], u[0]); S = 1.2; h = .05
    o = f'<body name="ground" pos="{m[0]} {m[1]} {TABLE - h}" quat="{np.cos(ang / 2)} 0 0 {np.sin(ang / 2)}">'
    for k, (x, y, sx, sy, mu) in enumerate(((0, 0, a, b, P['mu_t']), (0, b + S, 2 * S, S, P['mu_g']), (0, -b - S, 2 * S, S, P['mu_g']), (a + S, 0, S, b, P['mu_g']), (-a - S, 0, S, b, P['mu_g']))):
        o += f'<geom name="g{k}" type="box" pos="{x} {y} 0" size="{sx} {sy} {h}" priority="1" friction="{mu} .002 .0001" solref="{P["tsr"]} 1" contype="1" conaffinity="6"/>'
    return o + '</body>'

def build(X, G, P, bead_c, bead_R, q0):
    """X: (nseg+1,3) node positions of the start shape"""
    if P['mu_g'] is None: P['mu_g'] = P['mu_t']
    n = P['nseg']; ds = G['L'] / n; s_mid = (np.arange(n) + .5) * ds
    # segment frames: local x along the rope, minimal rotation from one to the next
    T = np.diff(X, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    F = []; y = np.cross([0, 0, 1.], T[0]); y /= np.linalg.norm(y); F.append(np.stack([T[0], y, np.cross(T[0], y)], 1))
    for i in range(1, n):
        v = np.cross(T[i - 1], T[i]); s_ = np.linalg.norm(v); a = np.arctan2(s_, T[i - 1] @ T[i])
        F.append((R.from_rotvec(v / s_ * a).as_matrix() if s_ > 1e-9 else np.eye(3)) @ F[-1])
    lin = P['rope_m'] / G['L']
    o = ['<mujoco><compiler angle="radian" autolimits="true" inertiafromgeom="true" boundmass="1e-6" boundinertia="1e-10"/>',
         f'<option timestep="{P["dt"]}" integrator="implicitfast" cone="elliptic" jacobian="dense" impratio="{P["impr"]}" noslip_iterations="{P["noslip"]}" noslip_tolerance="1e-7" iterations="30" ls_iterations="20" tolerance="1e-9">{"<flag multiccd='enable'/>" if P["mccd"] else ""}</option>',
         '<size memory="60M"/><worldbody>',
         ground(P)]
    # --- arm
    ind = ''
    mesh = []; jA, jB = jaw_sections()
    def hull(name, V, extra=''):
        mesh.append(f'<mesh name="{name}" vertex="{fmt(V)}"/>')
        return f'<geom name="{name}" type="mesh" mesh="{name}" contype="8" conaffinity="6" priority="2" condim="4" friction="{P["mu_f"]} {P["tor"]} .0002" solref="{P["fsr"]} 1" solimp=".6 .95 {P["fw"]}" mass=".05"/>'
    close = 0
    for i in range(5):
        o.append(f'<body name="link{i}" pos="{fmt(LINK_POS[i] + (np.array([P['hx'], P['hy'], P['hz']]) if i == 0 else 0))}" quat="{fmt(LINK_QUAT[i])}"><joint name="r{i}" axis="{fmt(LINK_AXIS[i])}" armature="100"/><geom type="sphere" size=".01" mass=".1" contype="0" conaffinity="0"/>')
    a = jA.copy(); b = jB.copy()
    for f in (a, b):                                           # finger tips: length and half width are fitted
        f[2, :, 1] -= P['tipl']
        for k in (1, 2): c = f[k, :, 2]; mid = (c.max() + c.min()) / 2; f[k, :, 2] = mid + (c - mid) * (1 + P['tipw'] * 1e3 / 4.4 * (1 if k == 2 else .5))
    a[1:, :, 0] += P['gapf'] * np.array([[.5], [1.]])          # inner face of the fixed finger
    o += [hull('fix0', a[:2]), hull('fix1', a[1:])]
    o.append(f'<body name="jaw" pos="{fmt(PIVOT)}" quat="0 0 1 0"><joint name="r5" axis="0 0 1" armature="100"/>')
    b[:, :, 0] -= P['gap']                                     # position of the inner face of the moving finger
    o += [hull('mov0', b[:2]), hull('mov1', b[1:]), '</body>'] + ['</body>'] * 5
    # --- rope
    rg = P['rc'] * G['r']
    ks = G['knot_s']; lo, hi = ks[1] + P['ke'], ks[2] - P['ke']                  # each end of the cord, from knot to knot, is stiffer than the free middle
    kf = [1 + (P['kst'] - 1) * np.clip(.5 + max(lo - i * ds, i * ds - hi) / ds, 0, 1) for i in range(n)]
    for i in range(n):
        if i == 0: o.append(f'<body name="s0" pos="{fmt(X[0])}" quat="{fmt(quat(F[0]))}"><freejoint name="root"/>')
        else: o.append(f'<body name="s{i}" pos="{ds} 0 0" quat="{fmt(quat(F[i - 1].T @ F[i]))}"><joint name="b{i}" type="ball" stiffness="{P["EI"] * kf[i] / ds}" damping="{P["damp"] * kf[i] / ds}" armature="1e-9" frictionloss="{P["fl"] * kf[i]}"/>')
        rad = rg
        if s_mid[i] < G['tuft'][0] or s_mid[i] > G['L'] - G['tuft'][1]: rad = P['kc'] * G['tuft_r'][0]
        o.append(f'<geom name="c{i}" type="capsule" fromto="0 0 0 {ds} 0 0" size="{rad}" mass="{lin * ds}" contype="2" conaffinity="0" condim="4"/>')
        for k, (ks, kr) in enumerate(zip(G['knot_s'], G['knot_r'])):
            if i * ds <= ks < (i + 1) * ds: o.append(f'<geom name="k{k}" type="ellipsoid" pos="{ks - i * ds} 0 0" size="{G["knot_h"][k] * .95} {P["kc"] * kr} {P["kc"] * kr}" mass="{lin * .009}" contype="2" conaffinity="0" condim="4"/>')
    o.append('</body>' * n)
    # --- ring: 6 walls + inner hole
    ap, h, hole = G['bead_af'] / 2, G['bead_h'] / 2, P.get('bead_hole') or G['bead_hole']; w = (ap - hole) / 2; side = ap / np.cos(np.pi / 6) / 2
    o.append(f'<body name="bead" pos="{fmt(bead_c)}" quat="{fmt(quat(bead_R))}"><freejoint name="bead"/>')
    for k in range(6):
        t = (k + .5) * np.pi / 3; d = np.array([0, np.cos(t), np.sin(t)]); m = d * (hole + w)
        o.append(f'<geom name="w{k}" type="box" pos="{fmt(m)}" euler="{t} 0 0" size="{h} {w} {side}" mass="{P["bead_m"] / 6}" contype="4" conaffinity="2" priority="1" friction="{P["mu_b"]} .001 .0001" condim="3" solref="{P["bsol"]} 1"/>')
    o.append('</body></worldbody>')
    ex = ''.join(f'<exclude body1="s{i}" body2="s{i + 1}"/>' for i in range(n - 1))
    o.append('<asset>' + ''.join(mesh) + '</asset></mujoco>')
    m = mujoco.MjModel.from_xml_string(''.join(o))
    return m

def cross(a, b): return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2], a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1)

class Sim:
    def __init__(s, X, G, P, bead_c, bead_R, t, q):
        s.P = P = {**DEF, **P}; s.G = G; s.t = t
        s.m = m = build(X, G, P, bead_c, bead_R, q[0]); s.d = d = mujoco.MjData(m); n = P['nseg']
        s.jr = [m.joint(f'r{i}').qposadr[0] for i in range(6)]; s.vr = [m.joint(f'r{i}').dofadr[0] for i in range(6)]
        assert m.body('s1').pos[0] > 0
        # rest shape of the rope: a fraction 'set' of the start curvature is permanent; the elastic part stays below the yield limit
        s.thy = P['ky'] * G['L'] / n; s.ja = np.array([m.joint(f'b{i}').qposadr[0] for i in range(1, n)])[:, None] + np.arange(4)
        for i in range(1, n):
            a = m.joint(f'b{i}').qposadr[0]; rel = R.from_quat(m.body(f's{i}').quat[[1, 2, 3, 0]]).as_rotvec()
            # joint angle zero = start shape; spring reference points towards the straight rope
            e = (1 - P['set']) * rel; e *= min(1, .95 * s.thy / (np.linalg.norm(e) + 1e-12))
            r = R.from_rotvec(-e).as_quat(); m.qpos_spring[a:a + 4] = r[[3, 0, 1, 2]]
        s.f = PchipInterpolator(t, q, axis=0); s.fd = s.f.derivative()
        s.q0 = q[0]; s.lag = CAL['dt'] + P['lag']
        s.sb = [m.body(f's{i}').id for i in range(n)]; s.bb = m.body('bead').id
        s.ncon = 0
    def robot(s, t):
        u = t + s.lag
        if u <= s.t[0]: return s.f(s.t[0]), np.zeros(6)
        if u >= s.t[-1]: return s.f(s.t[-1]), np.zeros(6)
        return s.f(u), s.fd(u)
    def state(s):
        d = s.d; X = d.xpos[s.sb]; e = X[-1] + d.xmat[s.sb[-1]].reshape(3, 3)[:, 0] * s.G['L'] / s.P['nseg']
        return np.r_[X, e[None]].copy(), d.xpos[s.bb].copy(), d.xmat[s.bb].reshape(3, 3).copy()
    def plastic(s):
        """bending beyond the elastic limit becomes permanent (friction between the fibres of the cord)"""
        q = s.d.qpos[s.ja]; p = s.m.qpos_spring[s.ja]; w, v = q[:, :1], q[:, 1:]; pw, pv = p[:, :1], p[:, 1:]
        ew = w * pw + (v * pv).sum(1, keepdims=True); ev = pw * v - w * pv - cross(pv, v)          # conj(p) * q
        ev = np.where(ew < 0, -ev, ev); ew = np.abs(ew); sn = np.sqrt((ev * ev).sum(1, keepdims=True)); th = 2 * np.arctan2(sn, ew)
        if th.max() <= s.thy: return
        k = th[:, 0] > s.thy; u = ev[k] / sn[k]; c, z = np.cos(s.thy / 2), -np.sin(s.thy / 2) * u     # p <- q * exp(-thy u)
        w, v = w[k], v[k]; r = np.hstack([w * c - (v * z).sum(1, keepdims=True), w * z + c * v + cross(v, z)])
        s.m.qpos_spring[s.ja[k]] = r / np.linalg.norm(r, axis=1, keepdims=True)
    def rest(s, T):
        """state after T seconds with the arm standing still"""
        d = s.d; d.qpos[s.jr] = s.q0
        for _ in range(int(T / s.m.opt.timestep)): d.qvel[s.vr] = 0; d.qpos[s.jr] = s.q0; mujoco.mj_step(s.m, d); s.plastic()
        mujoco.mj_kinematics(s.m, d); return s.state()
    def run(s, settle=.4):
        m, d = s.m, s.d; dt = m.opt.timestep; out = []
        nq = np.array(s.jr); nv = np.array(s.vr); tc = -settle
        N = len(s.t); k = 0
        # tabulate the arm motion once
        nst = int(round((s.t[-1] + settle) / dt)) + 2; tt = -settle + np.arange(nst) * dt; u = np.clip(tt + s.lag, s.t[0], s.t[-1])
        Q = s.f(u); V = s.fd(u) * ((tt + s.lag > s.t[0]) & (tt + s.lag < s.t[-1]))[:, None]
        for i in range(nst):
            d.qpos[nq] = Q[i]; d.qvel[nv] = V[i]
            while k < N and tt[i] >= s.t[k] - dt / 2:
                mujoco.mj_kinematics(m, d); out.append((*s.state(), Q[i].copy())); k += 1
            if k >= N: break
            mujoco.mj_step(m, d); s.ncon += d.ncon; s.plastic()
            if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number: s.bad = True
        while len(out) < N: out.append(out[-1])
        return out
