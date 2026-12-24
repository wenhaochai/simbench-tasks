"""Rigid/compliant multi-body simulation. The recorded log moves the arm joints and the two finger slides, nothing else;
the mug is a free body that only feels gravity and contact."""
import numpy as np, mujoco
from scene import build_xml, LAG


def hermite(t, y, s, x):
    i = np.clip(np.searchsorted(t, x, side='right')-1, 0, len(t)-2); h = (t[i+1]-t[i])[:, None]; u = (x-t[i])[:, None]/h
    return (2*u**3-3*u**2+1)*y[i]+(u**3-2*u**2+u)*h*s[i]+(3*u**2-2*u**3)*y[i+1]+(u**3-u**2)*h*s[i+1]


def cubic(t, y, x):
    """C2 cubic spline with not-a-knot ends through (t, y[:, j]), at x (written out because importing scipy can be slow)"""
    n = len(t); d = np.diff(t)[:, None]; m = np.diff(y, axis=0)/d; a = np.zeros((n, 1)); b = np.zeros((n, 1)); c = np.zeros((n, 1)); r = np.zeros_like(y)
    a[1:-1], b[1:-1], c[1:-1] = d[1:], 2*(d[1:]+d[:-1]), d[:-1]; r[1:-1] = 3*(d[1:]*m[:-1]+d[:-1]*m[1:])
    e = t[2]-t[0]; b[0], c[0] = d[1], e; r[0] = ((d[0]+2*e)*d[1]*m[0]+d[0]**2*m[1])/e
    e = t[-1]-t[-3]; a[-1], b[-1] = e, d[-2]; r[-1] = (d[-1]**2*m[-2]+(2*e+d[-1])*d[-2]*m[-1])/e
    for i in range(1, n):
        w = a[i]/b[i-1]; b[i] = b[i]-w*c[i-1]; r[i] = r[i]-w*r[i-1]
    s = np.zeros_like(y); s[-1] = r[-1]/b[-1]
    for i in range(n-2, -1, -1):
        s[i] = (r[i]-c[i]*s[i+1])/b[i]
    return hermite(t, y, s, x)


def monotone(t, y, x):
    """monotone (PCHIP) interpolation: no overshoot of the gripper opening"""
    d = np.diff(t); m = np.diff(y)/d; s = np.zeros_like(y); w1, w2 = 2*d[1:]+d[:-1], d[1:]+2*d[:-1]; ok = m[1:]*m[:-1] > 0
    s[1:-1][ok] = ((w1+w2)[ok])/(w1[ok]/m[:-1][ok]+w2[ok]/m[1:][ok])
    for k, (h0, h1, m0, m1) in ((0, (d[0], d[1], m[0], m[1])), (-1, (d[-1], d[-2], m[-1], m[-2]))):
        e = ((2*h0+h1)*m0-h0*m1)/(h0+h1); s[k] = 0. if np.sign(e) != np.sign(m0) else (3*m0 if np.sign(m0) != np.sign(m1) and abs(e) > 3*abs(m0) else e)
    return hermite(t, y[:, None], s[:, None], x)[:, 0]


def camera_times(t):
    return t+LAG[np.arange(len(t)) % 4]


def simulate(p, robot, tree_pose, mug_pose, pre=.4, extra=False):
    t = np.asarray(robot['t'], float); q = np.asarray(robot['joints'], float); g = np.asarray(robot['gripper'], float)
    m = mujoco.MjModel.from_xml_string(build_xml(p, tree_pose, mug_pose)); d = mujoco.MjData(m)
    arm = [m.joint(f'q{i}').id for i in range(6)]; sl = [m.joint('slideA').id, m.joint('slideB').id]
    qa = m.jnt_qposadr[arm+sl]; va = m.jnt_dofadr[arm+sl]
    sq = p['squeeze']

    def refs(x):
        """arm joints and finger slides at the times x"""
        x = np.clip(x, t[0], t[-1])
        if len(t) > 3:
            a, o = cubic(t, q, x), monotone(t, g, x)
        else:
            i = np.clip(np.searchsorted(t, x), 0, len(t)-1); a, o = q[i], g[i]
        o = np.maximum(o, 0.)/2-sq; return np.c_[a, o, o]
    dt = m.opt.timestep; ct = camera_times(t); T0 = min(ct[0], t[0])-pre; n = int(np.ceil((ct[-1]-T0)/dt))+2
    nb = m.nbody; X = np.zeros((len(t), nb, 3)); Q = np.zeros((len(t), nb, 3, 3)); k = 0
    ref = refs(T0+np.arange(n+1)*dt); d.qpos[qa] = ref[0]; mujoco.mj_forward(m, d); log = []
    for i in range(n):
        now = T0+i*dt; d.qpos[qa] = ref[i]; d.qvel[va] = (ref[i+1]-ref[i])/dt
        while k < len(t) and ct[k] <= now+dt/2:
            mujoco.mj_kinematics(m, d); X[k] = d.xpos; Q[k] = d.xmat.reshape(-1, 3, 3); k += 1
        if k >= len(t):
            break
        mujoco.mj_step(m, d)
        if extra and i % 20 == 0:
            c = [(m.geom(int(d.contact[j].geom1)).name, m.geom(int(d.contact[j].geom2)).name) for j in range(d.ncon)]
            log.append((now, d.body('mug').xpos.copy(), d.body('mug').xmat.reshape(3, 3).copy(), sorted(set(c))))
    names = [m.body(i).name for i in range(nb)]
    bad = sum(int(d.warning[w].number) for w in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC))      # 0 unless the solver diverged
    return dict(names=names, X=X, R=Q, log=log, model=m, bad=bad)
