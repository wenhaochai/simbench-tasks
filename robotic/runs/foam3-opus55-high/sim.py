"""Simulator of two WidowX AI arms tipping a foam box.  python sim.py IN OUT [--render]"""
import os
import sys
import time
import subprocess


def _pick_gl():
    """for --render: use headless EGL if it works here (checked in a child process), else MuJoCo's default."""
    if '--render' not in sys.argv or 'MUJOCO_GL' in os.environ:
        return
    code = ("import mujoco; m = mujoco.MjModel.from_xml_string('<mujoco/>'); "
            "r = mujoco.Renderer(m, 8, 8); mujoco.mj_forward(m, mujoco.MjData(m)); print('ok')")
    try:
        p = subprocess.run([sys.executable, '-c', code], env=dict(os.environ, MUJOCO_GL='egl'),
                           capture_output=True, text=True, timeout=30)
        if p.returncode == 0 and 'ok' in p.stdout:
            os.environ['MUJOCO_GL'] = 'egl'
    except Exception:
        pass


if __name__ == '__main__':
    _pick_gl()
import numpy as np   # noqa: E402
import cv2           # noqa: E402
import mujoco        # noqa: E402
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scene as S          # noqa: E402
import raster              # noqa: E402

PRM = dict(slab=0.035, wall=0.045, mass=0.25, dt=0.002, impratio=1, mu_robot=0.7, mu_table=0.5,
           solref_r=0.005, solref=0.005)
SIDES = ('left', 'right')
# parameters fitted to the dev videos (random search, see NOTES.md)
FIT = dict(PRM, **{
    'mass': 0.21747,
    'mu_robot': 0.95173,
    'mu_table': 0.48593,
    'pd': True,
    'tdelay': 0.10022,
    'tau_scale': 1.10141,
    'tau_l': 1.43359,
    'tau_r': 1.46475,
    'kp_scale': 1.84909,
    'kv_scale': 0.83615,
    'gap_r': 0.00068,
    'k_r': 14418.0605,
    'cav': (-0.12, 0.12, -0.10402, 0.10402, 0.035),
    'slitL': (0.015, 0.075, 0.07995, 0.11159, 0.01152),
    'slitR': (0.015, 0.075, 0.07995, 0.11159, 0.01152),
    'nl': (-0.0085, 0.09619, 0.03675, -0.00752),
    'nr': (-0.12815, -0.06628, 0.01842, 0.00953),
    'finger': (0.03235, 0.011, 0.018),
    'grip_body': (0.042, 0.045, 0.03191, 0.045),
    'lb': (-0.00442, 0.00077, -0.01724),
})


# ------------------------------------------------------------------ geometry helpers
def geom_tris_local(m, g):
    """triangles of geom g in its own frame."""
    t, sz = m.geom_type[g], m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return raster.box_mesh(sz)
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return raster.cyl_mesh(sz[0], sz[1])
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return raster.capsule_mesh(sz[0], [0, 0, -sz[1]], [0, 0, sz[1]])
    return np.zeros((0, 3, 3))


class Scene:
    def __init__(self, box_pos, box_quat, prm=PRM):
        self.prm = prm
        self.m = mujoco.MjModel.from_xml_string(S.build_xml(box_pos, box_quat, prm))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.foam_body = m.body('foam').id
        self.foam_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == self.foam_body]
        self.robot_geoms = [g for g in range(m.ngeom) if m.geom_contype[g] == 1]
        self.local = {g: geom_tris_local(m, g) for g in self.foam_geoms + self.robot_geoms}
        self.qadr = {s: np.array([m.jnt_qposadr[m.joint(f'{s}_j{i}').id] for i in range(6)]) for s in SIDES}
        self.vadr = {s: np.array([m.jnt_dofadr[m.joint(f'{s}_j{i}').id] for i in range(6)]) for s in SIDES}
        fj = m.joint('foam').id
        self.fq, self.fv = m.jnt_qposadr[fj], m.jnt_dofadr[fj]

    def set_robot(self, q, qd=None):
        for s in SIDES:
            self.d.qpos[self.qadr[s]] = q[s]
            self.d.qvel[self.vadr[s]] = 0 if qd is None else qd[s]

    def command(self, q, qd):
        """servo targets (pd mode): ctrl = q_ref + kv/kp * qdot_ref."""
        k = 0
        for s in SIDES:
            for i in range(6):
                a = self.m.actuator(f'{s}_a{i}').id
                kp = self.m.actuator_gainprm[a, 0]
                kv = -self.m.actuator_biasprm[a, 2]
                self.d.ctrl[a] = q[s][i] + kv / kp * qd[s][i]

    def world_tris(self, geoms, xpos, xmat):
        out, ids = [], []
        for g in geoms:
            T = self.local[g] @ xmat[g].reshape(3, 3).T + xpos[g]
            out.append(T)
            ids.append(np.full(len(T), g))
        return np.concatenate(out), np.concatenate(ids)


def project_tris(T):
    uv, z = S.project(T.reshape(-1, 3))
    return np.c_[uv, z].reshape(-1, 3, 3)


def render_ids(sc, xpos, xmat, foam=True, robot=True, roi=None):
    zb = np.full((S.H, S.W), np.inf)
    ib = np.full((S.H, S.W), -1, np.int32)
    bbox = None
    if foam:
        T, I = sc.world_tris(sc.foam_geoms, xpos, xmat)
        P = project_tris(T)
        raster.rasterize(P, I, zb, ib)
        uv = P[..., :2].reshape(-1, 2)
        bbox = (uv[:, 0].min() - 2, uv[:, 1].min() - 2, uv[:, 0].max() + 2, uv[:, 1].max() + 2)
    if robot:
        T, I = sc.world_tris(sc.robot_geoms, xpos, xmat)
        raster.rasterize(project_tris(T), I, zb, ib, bbox=bbox if roi is None else roi)
    return ib


def foam_mask(sc, xpos, xmat):
    ib = render_ids(sc, xpos, xmat)
    return np.isin(ib, sc.foam_geoms)


# ------------------------------------------------------------------ start state from the first frame
def box_hull_mask(pose, dims=S.BOX):
    x, y, yaw = pose
    a, b, h = dims
    s = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)]) * dims
    X = s @ S.Rz(yaw).T + np.array([x, y, S.TABLE_Z + h / 2])
    uv, _ = S.project(X)
    m = np.zeros((S.H, S.W), np.uint8)
    hull = cv2.convexHull(np.round(uv * 8).astype(np.int32))
    cv2.fillConvexPoly(m, hull, 1, lineType=cv2.LINE_8, shift=3)
    return m.astype(bool)


def backproject(u, v, z):
    d = np.array([(u - S.CAM_CX) / S.CAM_F, (v - S.CAM_CY) / S.CAM_F, 1.0])
    dw = S.CAM_R.T @ d
    s = (z - S.CAM_EYE[2]) / dw[2]
    return S.CAM_EYE + s * dw


def fit_start(mask, robot_mask):
    """box pose (x, y, yaw) lying flat, fitted to the visible foam mask; robot pixels are ignored."""
    valid = ~robot_mask | mask
    ys, xs = np.nonzero(mask)
    c = backproject(xs.mean(), ys.mean(), S.TABLE_Z + S.BOX[2] / 2)

    def loss(p):
        r = box_hull_mask(p) & valid
        return 1 - (r & mask).sum() / max((r | mask).sum(), 1)
    best = None
    for yaw0 in np.linspace(np.pi / 2 - 0.7, np.pi / 2 + 0.7, 8):
        r = minimize(loss, [c[0], c[1], yaw0], method='Powell',
                     bounds=[(c[0] - 0.2, c[0] + 0.2), (c[1] - 0.2, c[1] + 0.2), (np.pi / 2 - 0.8, np.pi / 2 + 0.8)],
                     options=dict(xtol=1e-4, ftol=1e-6, maxfev=600))
        if best is None or r.fun < best.fun:
            best = r
    x, y, yaw = best.x
    yaw = yaw % np.pi
    return np.array([x, y, yaw]), best.fun


def silhouette_error(p, r):
    """mean pixel distance between two silhouettes (earth mover's distance on the pixels that differ, as described for
    the task's error measure); used only to fit the start pose to the first frame."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    if not p.any():
        return 100.0
    a, b = p & ~r, r & ~p
    na, nb = int(a.sum()), int(b.sum())
    n = max(na, nb)
    if not n:
        return 0.0
    k = min(160, n)

    def sample(msk, cnt):
        q = np.argwhere(msk)
        m_ = round(k * cnt / n)
        return q[np.linspace(0, len(q) - 1, m_).round().astype(int)] if m_ else q[:0]
    A, B = sample(a, na), sample(b, nb)
    C = cdist(A, B)
    i, j = linear_sum_assignment(C)
    t = C[i, j].sum()
    u = np.setdiff1d(np.arange(len(A)), i)
    v = np.setdiff1d(np.arange(len(B)), j)
    dist = lambda msk: cv2.distanceTransform((~msk).astype(np.uint8), cv2.DIST_L2, 5)
    t += dist(r)[tuple(A[u].T)].sum() + dist(p)[tuple(B[v].T)].sum()
    return min(100.0, t / k * n / max(p.sum(), r.sum()))


def estimate_start(rob, mask0):
    """flat start pose (x, y, yaw): coarse fit of the box outline (IoU, robot pixels ignored), then a fine fit of the
    rendered box silhouette (with its cut-outs) to the first-frame mask, ignoring pixels near the rendered arms."""
    sc = Scene([0, 0, -5], [1, 0, 0, 0])
    rmask = robot_mask_at(sc, rob, 0)
    start, _ = fit_start(mask0, rmask)
    near_robot = cv2.dilate(rmask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    target = mask0 & ~near_robot
    m, d = sc.m, sc.d
    scale = np.array([0.01, 0.01, 0.05])

    def err(q):
        x, y, yaw = start + q * scale
        d.qpos[sc.fq:sc.fq + 3] = [x, y, S.TABLE_Z + S.BOX[2] / 2]
        d.qpos[sc.fq + 3:sc.fq + 7] = S.mat2quat(S.Rz(yaw))
        mujoco.mj_kinematics(m, d)
        fo = np.isin(render_ids(sc, d.geom_xpos, d.geom_xmat, robot=False), sc.foam_geoms)
        return silhouette_error(fo & ~near_robot, target)
    r = minimize(err, np.zeros(3), method='Powell', bounds=[(-3, 3), (-3, 3), (-3, 3)],
                 options=dict(xtol=0.05, ftol=0.01, maxfev=200))
    return start + r.x * scale, rmask, r.fun


# ------------------------------------------------------------------ simulation
def simulate(rob, start, prm=PRM, log=None):
    t = rob['t'] - rob['t'][0]
    n = len(t)
    spl = {s: CubicSpline(t, rob['joints_' + s], axis=0) for s in SIDES}
    x, y, yaw = start
    pos = [x, y, S.TABLE_Z + S.BOX[2] / 2 + 0.0005]
    quat = S.mat2quat(S.Rz(yaw))
    sc = Scene(pos, quat, prm)
    m, d = sc.m, sc.d
    dt = m.opt.timestep
    sc.set_robot({s: spl[s](0.0) for s in SIDES})
    mujoco.mj_forward(m, d)
    # let the box settle on the table with the robot still
    q0 = {s: spl[s](0.0) for s in SIDES}
    zero = {s: np.zeros(6) for s in SIDES}
    for _ in range(int(0.3 / dt)):
        if prm.get('pd', False):
            sc.command(q0, zero)
        else:
            sc.set_robot(q0)
        mujoco.mj_step(m, d)
    d.time = 0.0
    xpos = np.zeros((n, m.ngeom, 3))
    xmat = np.zeros((n, m.ngeom, 9))
    qbox = np.zeros((n, 7))
    qall = np.zeros((n, m.nq))
    k = 0
    tt = 0.0
    nsteps = int(round(t[-1] / dt))
    for step in range(nsteps + 1):
        while k < n and tt >= t[k] - 1e-9:
            mujoco.mj_kinematics(m, d)
            xpos[k], xmat[k] = d.geom_xpos, d.geom_xmat
            qbox[k] = d.qpos[sc.fq:sc.fq + 7]
            qall[k] = d.qpos
            k += 1
        if k >= n:
            break
        te = min(max(tt - prm.get('tdelay', 0.0), 0.0), t[-1])
        q = {s: spl[s](te) for s in SIDES}
        qd = {s: spl[s](te, 1) for s in SIDES}
        if prm.get('pd', False):
            sc.command(q, qd)
        else:
            sc.set_robot(q, qd)
        mujoco.mj_step(m, d)
        tt = (step + 1) * dt
    while k < n:
        mujoco.mj_kinematics(m, d)
        xpos[k], xmat[k] = d.geom_xpos, d.geom_xmat
        qbox[k] = d.qpos[sc.fq:sc.fq + 7]
        qall[k] = d.qpos
        k += 1
    sc.qall = qall
    return sc, xpos, xmat, qbox


def robot_mask_at(sc, rob, i):
    for s in SIDES:
        sc.d.qpos[sc.qadr[s]] = rob['joints_' + s][i]
    mujoco.mj_kinematics(sc.m, sc.d)
    ib = render_ids(sc, sc.d.geom_xpos.copy(), sc.d.geom_xmat.copy(), foam=False)
    return ib >= 0


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    inp, out = args[0], args[1]
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    rob = dict(np.load(os.path.join(inp, 'robot.npz')))
    mask0 = cv2.imread(os.path.join(inp, 'mask_foam.png'), cv2.IMREAD_GRAYSCALE) > 127
    start, rmask, err = estimate_start(rob, mask0)
    print('start', start.round(4), 'fit err', round(err, 3), f'{time.time()-t0:.1f}s', flush=True)
    sc, xpos, xmat, qbox = simulate(rob, start, FIT)
    print(f'sim done {time.time()-t0:.1f}s', flush=True)
    masks = np.stack([foam_mask(sc, xpos[i], xmat[i]) for i in range(len(rob['t']))])
    np.savez_compressed(os.path.join(out, 'masks.npz'), foam=masks)
    np.save(os.path.join(out, 'qbox.npy'), qbox)
    print(f'masks done {time.time()-t0:.1f}s', flush=True)
    if render:
        import render as R
        R.render_videos(sc, rob, xpos, xmat, qbox, inp, out, robot_mask0=rmask)
        print(f'render done {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
