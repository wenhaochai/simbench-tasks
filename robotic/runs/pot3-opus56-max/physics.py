"""Rigid-body simulation (MuJoCo). The pot is a free body. Nothing but contact, friction and gravity acts on it.

The gripper is a heavy body on stiff position servos that follow the recorded pose; the two fingers slide on a common
force-limited servo that follows the recorded opening. No constraint, weld or force ever connects robot and pot.
"""
import numpy as np, mujoco
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
import geom as G

PAR = dict(
    dt=.001,
    m_pot=0.1847,                   # kg
    mu_pad=0.62, mu_tip=0.11,        # finger pads / rounded finger end against the pot
    mu_stove=0.1163, mu_counter=0.1433, mu_sink=.2,
    kp=11720.0, m_grip=1.2,         # arm servo stiffness N/m, effective mass kg
    kp_f=8.0e3, m_f=.05, fmax=14., bias=.0010,   # finger servo; bias = how far the closing motor aims past the measured opening
    wall_n=36, sink_z=-.068,
    h_end=.9, h_mid=.7,             # shape of the handles: width at the end, length of the straight part (as fractions)
    solref='.004 1', solimp='.95 .99 .0005',
    pot_solref='.003 1',
)


K_ROT, I_ROT = .02, 4e-3         # wrist: rotational stiffness / kp (m^2), inertia (kg m^2)


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1., 0, 0], [0, cr, -sr], [0, sr, cr]]))


def smooth_path(P, lam=1., maxd=.3):
    """The state samples have a timing jitter (seen against the video). Even out the progress along the recorded path;
    the path itself is unchanged and no sample is shifted by more than maxd frames."""
    P = np.asarray(P, float); n = len(P)
    if n < 5: return P
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    D = np.diff(np.eye(n), 2, axis=0); a = np.linalg.solve(np.eye(n) + lam * D.T @ D, d)
    v = np.maximum(np.gradient(d), 1e-9); a = np.maximum.accumulate(d + np.clip(a - d, -maxd * v, maxd * v))
    dd = d + np.arange(n) * 1e-9
    return np.stack([np.interp(a, dd, P[:, k]) for k in range(3)], 1)


class Robot:
    """recorded motion -> tool pose in the counter frame and pad half gap, as smooth functions of time"""

    def __init__(self, t, state):
        t = np.asarray(t, float); s = np.asarray(state, float)
        P = smooth_path(s[:, :3]); self.t0, self.t1 = t[0], t[-1]
        ang = np.unwrap(s[:, 3:6] * 100. * np.pi / 180., axis=0)    # recorded in units of 100 degrees
        R = np.array([G.rotz(G.TOOL['YAW']) @ G.W_R.T @ rpy(*a) for a in ang]); self.R0 = R[0]
        rot = np.unwrap(Rotation.from_matrix(self.R0.T @ R).as_euler('XYZ'), axis=0)      # wrist hinge angles, zero at the start
        X = np.c_[G.tool_point(P), rot, G.half_gap(s[:, 6])]
        self.f = PchipInterpolator(t, X) if len(t) > 1 else (lambda x: np.broadcast_to(X[0], (*np.shape(x), 7)))

    def path(self, x):
        """tool position, wrist angles and half gap at the times x (the robot stands still before and after the recording)"""
        v = np.asarray(self.f(np.clip(x, self.t0, self.t1))); return v[..., :3], v[..., 3:6], v[..., 6]


def _box(lo, hi):
    lo, hi = np.array(lo), np.array(hi); c, h = (lo + hi) / 2, (hi - lo) / 2
    return 'pos="%.6f %.6f %.6f" size="%.6f %.6f %.6f"' % (*c, *h)


def mjcf(R0, p0, g0, pot_pos, pot_yaw, P):
    s = G.POT; n = P['wall_n']; H = s['H']; w = s['wall']; pot = []
    # --- pot: base disc, faceted thin wall, band, two handles
    a = 2 * np.pi / n
    pot.append('<geom type="cylinder" pos="0 0 .003" size="%.5f .003" class="pot"/>' % s['foot'])
    zb = H - s['zb0']; ri = s['r2'] - w                    # the inside of the wall is smooth, the band sits on the outside
    q = (s['rr'] - ri) / 2                                 # the rim is round, so a finger that lands on it can slide off
    for k in range(n):
        c, d = np.cos(k * a), np.sin(k * a); e = np.degrees(k * a)
        for r_out, z0, z1, ww in ((s['r1'] - .0010, .006, .5 * zb, w), (s['r2'], .5 * zb, zb, w), (s['rr'], zb, H - q, s['rr'] - ri)):
            r = r_out - ww / 2; hw = r_out * np.tan(a / 2)
            pot.append('<geom type="box" pos="%.6f %.6f %.6f" size="%.6f %.6f %.6f" euler="0 0 %.4f" class="pot"/>' % (r * c, r * d, (z0 + z1) / 2, ww / 2, hw, (z1 - z0) / 2, e))
        r = s['rr'] - q; h = r * np.tan(a / 2)
        pot.append('<geom type="capsule" fromto="%.6f %.6f %.6f %.6f %.6f %.6f" size="%.6f" class="pot"/>' % (r * c + h * d, r * d - h * c, H - q, r * c - h * d, r * d + h * c, H - q, q))
    # handles: flat tapered tabs with round edges, built from a ring of capsules and two filling boxes
    qh = (s['hz0'] - s['hz1']) / 2; zh = H - (s['hz0'] + s['hz1']) / 2; hw, he = s['hw'] - qh, s['hw'] * P['h_end'] - .7 * qh
    xr, xm, xe = s['rr'] - .004, s['rr'] + (s['hl'] - qh) * P['h_mid'], s['rr'] + s['hl'] - qh
    line = [(xr, -hw), (xm, -hw), (xe, -he), (xe, he), (xm, hw), (xr, hw)]
    for g in (1, -1):
        for (xa, ya), (xb, yb) in zip(line[:-1], line[1:]):
            pot.append('<geom type="capsule" fromto="%.5f %.5f %.5f %.5f %.5f %.5f" size="%.5f" class="pot"/>' % (g * xa, ya, zh, g * xb, yb, zh, qh))
        for x1, h in ((xe, he), (xm, hw)):
            pot.append('<geom type="box" pos="%.5f 0 %.5f" size="%.5f %.5f %.5f" class="pot"/>' % (g * (xr + x1) / 2, zh, (x1 - xr) / 2, h, qh))
    # inertia of a thin pot: wall + band + bottom
    m = P['m_pot']; ro = .056; Ixx = m * (.5 * ro ** 2 * .8 + .25 * ro ** 2 * .2 + H ** 2 / 10); Izz = m * (.85 * ro ** 2)
    inert = '<inertial pos="0 0 %.5f" mass="%.5f" diaginertia="%.8f %.8f %.8f"/>' % (H * .47, m, Ixx, Ixx, Izz)
    # --- fixed kitchen
    x0, x1, y0, y1 = G.SINK; X0, X1, Y0, Y1 = -.30, .52, G.Y_FRONT, G.Y_BACK; dz = P['sink_z']; st = G.STOVE
    fixed = []
    slab = lambda lo, hi, c: fixed.append('<geom type="box" %s class="%s"/>' % (_box(lo, hi), c))
    slab((X0, Y0, -.12), (x0, Y1, 0), 'counter'); slab((x1, Y0, -.12), (X1, Y1, 0), 'counter')
    slab((x0, Y0, -.12), (x1, y0, 0), 'counter'); slab((x0, y1, -.12), (x1, Y1, 0), 'counter')
    slab((x0, y0, -.12), (x1, y1, dz), 'sink')
    # rounded corners of the basin
    rc = G.SINK_RC
    for sx, cx in ((-1, x0), (1, x1)):
        for sy, cy in ((-1, y0), (1, y1)):
            fixed.append('<geom type="box" pos="%.5f %.5f %.5f" size="%.5f .01 .055" euler="0 0 %.1f" class="sink"/>' % (cx - sx * (rc * .293 - .0071), cy - sy * (rc * .293 - .0071), -.0555, rc * .6, -45. * sx * sy))
    slab((st[0], st[2], 0), (st[1], st[3], G.STOVE_H), 'stove')
    slab((X0, Y1, -.12), (X1, Y1 + .02, .45), 'counter')                              # back board
    fixed.append('<geom type="cylinder" pos=".268 .232 .06" size=".012 .06" class="counter"/>')   # tap
    # --- gripper; fingers slide along tool y
    q = np.zeros(4); mujoco.mju_mat2Quat(q, R0.ravel())
    fing = ''
    for sg, nm in ((1, 'a'), (-1, 'b')):
        gs = ''
        for k, (lo, hi) in enumerate(G.FINGER):
            l, h = np.array(lo), np.array(hi); ly, hy = sorted((sg * l[1], sg * h[1]))
            gs += '<geom type="box" %s class="pad"/>' % _box((l[0], ly, l[2]), (h[0], hy, h[2]))
        x0, x1, th = G.FINGER[0][0][0], G.FINGER[0][1][0], G.FINGER[0][1][1]; r = G.TIP_R; zc = G.TIP_Z - r
        for yc in (r, th - r):
            gs += '<geom type="capsule" fromto="%.5f %.5f %.5f %.5f %.5f %.5f" size="%.5f" class="tip"/>' % (x0 + r, sg * yc, zc, x1 - r, sg * yc, zc, r)
        fing += '<body name="f%s" gravcomp="1"><inertial pos="0 0 -.03" mass="%.4f" diaginertia="2e-5 2e-5 2e-5"/><joint name="j%s" type="slide" axis="0 %d 0" range="0 .05" limited="true" damping="1"/>%s</body>' % (nm, P['m_f'], nm, sg, gs)
    kp, mg = P['kp'], P['m_grip']; kv = 2 * np.sqrt(kp * mg); kr = kp * K_ROT; Ir = I_ROT; kvr = 2 * np.sqrt(kr * Ir)
    act = ''.join('<general joint="g%s" gainprm="%g" biasprm="0 %g %g" biastype="affine"/>' % (a_, kp, -kp, -kv) for a_ in 'xyz')
    act += ''.join('<general joint="r%s" gainprm="%g" biasprm="0 %g %g" biastype="affine"/>' % (a_, kr, -kr, -kvr) for a_ in 'xyz')
    kf = P['kp_f']; kvf = 2 * np.sqrt(kf * P['m_f'])
    act += ''.join('<general joint="j%s" gainprm="%g" biasprm="0 %g %g" biastype="affine" forcelimited="true" forcerange="%g %g"/>' % (a_, kf, -kf, -kvf, -P['fmax'], P['fmax']) for a_ in 'ab')
    ff = lambda mu: '%.3f %.4f .00005' % (mu, .002)
    return f'''<mujoco><compiler angle="degree" autolimits="true"/>
<option timestep="{P['dt']}" cone="elliptic" impratio="10" integrator="implicitfast" iterations="60" tolerance="1e-9"><flag multiccd="enable"/></option>
<size memory="64M"/>
<default><geom solref="{P['solref']}" solimp="{P['solimp']}" condim="4"/>
<default class="pot"><geom contype="1" conaffinity="2" friction=".01 .001 .00001" mass="0" solref="{P['pot_solref']}" priority="0"/></default>
<default class="counter"><geom contype="2" conaffinity="1" friction="{ff(P['mu_counter'])}" priority="1"/></default>
<default class="stove"><geom contype="2" conaffinity="1" friction="{ff(P['mu_stove'])}" priority="1"/></default>
<default class="sink"><geom contype="2" conaffinity="1" friction="{ff(P['mu_sink'])}" priority="1"/></default>
<default class="pad"><geom contype="2" conaffinity="1" friction="{ff(P['mu_pad'])}" priority="2"/></default>
<default class="tip"><geom contype="2" conaffinity="1" friction="{ff(P['mu_tip'])}" priority="2"/></default></default>
<worldbody>{''.join(fixed)}
<body name="pot" pos="{pot_pos[0]:.6f} {pot_pos[1]:.6f} {pot_pos[2]:.6f}" euler="0 0 {np.degrees(pot_yaw):.5f}"><freejoint name="pot"/>{inert}{''.join(pot)}</body>
<body name="grip" pos="0 0 0" gravcomp="1">
<joint name="gx" type="slide" axis="1 0 0"/><joint name="gy" type="slide" axis="0 1 0"/><joint name="gz" type="slide" axis="0 0 1"/>
<inertial pos="0 0 0" mass="{mg}" diaginertia="{Ir} {Ir} {Ir}"/>
<body name="hand" quat="{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}" gravcomp="1">
<joint name="rx" type="hinge" axis="1 0 0"/><joint name="ry" type="hinge" axis="0 1 0"/><joint name="rz" type="hinge" axis="0 0 1"/>
<inertial pos="0 0 0" mass=".001" diaginertia="{Ir} {Ir} {Ir}"/>
<geom type="box" {_box((-.03, -.05, -.16), (.03, .05, -.072))} class="tip"/>{fing}</body></body>
</worldbody>
<equality><joint joint1="ja" joint2="jb" polycoef="0 1 0 0 0" solref=".002 1"/></equality>
<actuator>{act}</actuator></mujoco>'''


def simulate(robot, times, pot_pos, pot_yaw, par=None, settle=.3, trace=False):
    """one run from times[0]-settle to times[-1]; returns pot pose, tool pose and finger half gap at `times`"""
    P = dict(PAR); P.update(par or {})
    p, r, g = robot.path(robot.t0)
    m = mujoco.MjModel.from_xml_string(mjcf(robot.R0, p, g, pot_pos, pot_yaw, P)); d = mujoco.MjData(m)
    adr = lambda n: m.joint(n).qposadr[0]
    d.qpos[[adr('gx'), adr('gy'), adr('gz')]] = p; d.qpos[adr('ja')] = d.qpos[adr('jb')] = g
    dt = P['dt']; kvkp = 2 * np.sqrt(P['m_grip'] / P['kp']); kvkr = 2 * np.sqrt(I_ROT / (P['kp'] * K_ROT)); kvf = 2 * np.sqrt(P['m_f'] / P['kp_f'])
    ip, ih = m.body('pot').id, m.body('hand').id; ja = adr('ja')
    t = robot.t0 - settle; out = []; tr = []; k = 0
    N = int(round((times[-1] - t) / dt)) + 1
    tt = t + np.arange(N + 1) * dt; tc = np.clip(tt, robot.t0, robot.t1)
    Pg, Rg, Gg = robot.path(tc)
    vP, vR, vG = (np.gradient(x, dt, axis=0) for x in (Pg, Rg, Gg))          # velocity feed-forward, so that the servos do not lag
    ctrl = np.hstack([Pg + kvkp * vP, Rg + kvkr * vR, np.repeat((Gg - P['bias'] + kvf * vG)[:, None], 2, 1)])
    for i in range(N + 1):
        while k < len(times) and tt[i] >= times[k] - 1e-9:
            mujoco.mj_kinematics(m, d)
            out.append((d.xpos[ip].copy(), d.xmat[ip].reshape(3, 3).copy(), d.xpos[ih].copy(), d.xmat[ih].reshape(3, 3).copy(), float(d.qpos[ja])))
            k += 1
        if k >= len(times): break
        d.ctrl[:] = ctrl[i]
        mujoco.mj_step(m, d)
        if trace and i % 10 == 0:
            f = np.zeros(6); F = 0.
            for c in range(d.ncon):
                b1, b2 = m.geom_bodyid[d.contact.geom1[c]], m.geom_bodyid[d.contact.geom2[c]]
                if ip in (b1, b2) and min(b1, b2) != 0: mujoco.mj_contactForce(m, d, c, f); F += f[0]
            tr.append((tt[i], *d.xpos[ip], np.degrees(np.arccos(min(1, d.xmat[ip][8]))), np.degrees(np.arctan2(d.xmat[ip][3], d.xmat[ip][0])), F, d.qpos[ja]))
    return (out, np.array(tr)) if trace else out
