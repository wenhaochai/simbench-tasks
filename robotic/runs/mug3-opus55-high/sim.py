"""Simulator of the UR5 mug-hanging scene.

python sim.py IN OUT [--render]

The robot arm is driven kinematically by the recorded joints (and the fingers by position servos that
follow the recorded opening). The mug is a free rigid body in MuJoCo; it moves only through contact,
friction and gravity. Masks are rendered with a small z-buffer rasterizer through the calibrated camera.
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot

import scene as sc
import mugmodel as mm
import raster
from build import build, tree_geoms

P = json.load(open(os.path.join(HERE, 'params.json')))
W, H = 640, 360


def camera():
    c = P['camera']
    return sc.Camera(c['f'], c['rvec'], c['tvec'], c['k1'], c.get('cx', 320.0), c.get('cy', 180.0))


# ---------------------------------------------------------------- silhouettes for start-state fitting
def sil_mesh(cam, V, F, shape=(H, W)):
    u, v, z = cam.project(V)
    uv = np.stack([u, v], 1)
    uv = np.clip(uv, -3000, 3000)
    img = np.zeros(shape, np.uint8)
    pts = np.round(uv[F] * 8).astype(np.int32)
    for tri in pts:
        cv2.fillConvexPoly(img, tri, 1, shift=3)
    return img.astype(bool)


def chamfer(s, m, dtm):
    if not s.any():
        return 1e3
    a = np.minimum(dtm[s], 30).mean()
    ds = cv2.distanceTransform((~s).astype(np.uint8), cv2.DIST_L2, 3)
    b = np.minimum(ds[m], 30).mean()
    return a + b


def fit_mug_start(cam, mask):
    """mug standing upright on the table: fit x, y, yaw to the first-frame mask."""
    MP = P['mug']; zt = P['zt']
    V, F = mm.mesh(MP, n=24)
    dtm = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    ys, xs = np.nonzero(mask)
    C = cam.center
    d = cam.ray(xs.mean(), ys.mean())
    s = (zt + MP['H'] * 0.5 - C[2]) / d[2]
    p0 = C + s * d

    def pose(w):
        R = Rot.from_euler('z', w[2]).as_matrix()
        return R, np.array([w[0], w[1], zt])

    def loss(w):
        R, p = pose(w)
        return chamfer(sil_mesh(cam, V @ R.T + p, F), mask, dtm)

    best = None
    for yaw in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        w = np.array([p0[0], p0[1], yaw]); l = loss(w)
        if best is None or l < best[0]:
            best = (l, w)
    w = best[1]
    for scale in (1.0, 0.3):
        r = minimize(loss, w, method='Nelder-Mead',
                     options=dict(initial_simplex=w + scale * np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.3]]),
                                  xatol=1e-5, fatol=1e-4, maxfev=400))
        w = r.x
    return pose(w), r.fun


def wood_mask(img):
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int)
    m = (h[..., 0] >= 12) & (h[..., 0] <= 32) & (h[..., 1] >= 35) & (h[..., 1] <= 170) & (h[..., 2] >= 150)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + np.argmax(st[1:, 4])
    mk = (lab == k).astype(np.uint8)
    return cv2.morphologyEx(mk, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)


def tree_mesh(pose):
    Vs, Fs, off = [], [], 0
    for g in tree_geoms(P['tree'], pose, P['zt']):
        if g['type'] == 'capsule':
            V, F = sc.cyl_mesh(g['p0'], g['p1'], g['size'][0], n=10)
        else:
            V, F = sc.box_verts(g['pos'], g['size'], g['R']), sc.BOX_F.copy()
        Vs.append(V); Fs.append(F + off); off += len(V)
    return np.vstack(Vs), np.vstack(Fs)


def tree_parts_convex(pose):
    out = []
    for g in tree_geoms(P['tree'], pose, P['zt']):
        if g['type'] == 'capsule':
            V, F = sc.cyl_mesh(g['p0'], g['p1'], g['size'][0], n=10)
        else:
            V = sc.box_verts(g['pos'], g['size'], g['R'])
        out.append(V)
    return out


def sil_convex(cam, parts):
    img = np.zeros((H, W), np.uint8)
    for V in parts:
        u, v, z = cam.project(V)
        uv = np.clip(np.stack([u, v], 1), -3000, 3000)
        hull = cv2.convexHull(np.round(uv * 8).astype(np.int32))
        cv2.fillConvexPoly(img, hull, 1, shift=3)
    return img.astype(bool)


def fit_tree(cam, img, mug_mask):
    m = wood_mask(img)
    default = np.array(P['tree']['pose_default'])
    if m is None or m.sum() < 500:
        return default, -1
    dtm = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)

    def loss(w):
        return chamfer(sil_convex(cam, tree_parts_convex(w)), m, dtm)

    # init: base centroid = lowest part of wood mask
    ys, xs = np.nonzero(m)
    yb = np.percentile(ys, 85)
    sel = ys > yb - 15
    C = cam.center; d = cam.ray(xs[sel].mean(), ys[sel].mean())
    s = (P['zt'] + P['tree']['tb'] - C[2]) / d[2]; p0 = C + s * d
    cands = [default]
    for yaw in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        cands.append(np.array([p0[0], p0[1], yaw]))
    cands.sort(key=loss)
    best = None
    for w in cands[:3]:
        for scale in (1.0, 0.3):
            r = minimize(loss, w, method='Nelder-Mead',
                         options=dict(initial_simplex=w + scale * np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.1]]),
                                      xatol=1e-5, fatol=1e-4, maxfev=300))
            w = r.x
        if best is None or r.fun < best[1]:
            best = (w, r.fun)
    return best


# ---------------------------------------------------------------- simulation
def simulate(rob, mug_pose, tree_pose, record_dt=0.1):
    S = P['sim']
    t = rob['t']; q = rob['joints']; g = rob['gripper']
    n = len(t)
    xml = build(P, mug_pose, tree_pose, q[0], float(g[0]))
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    jq = [model.joint(f'j{i+1}').qposadr[0] for i in range(6)]
    jv = [model.joint(f'j{i+1}').dofadr[0] for i in range(6)]
    fl = model.joint('fl').qposadr[0]; fr = model.joint('fr').qposadr[0]
    mq = model.joint('mug').qposadr[0]
    try:
        cxa = model.joint('cx').qposadr[0]; cya = model.joint('cy').qposadr[0]
    except Exception:
        cxa = cya = None
    if n >= 4:
        spl = CubicSpline(t, q, axis=0)
    else:
        spl = None
    gi = lambda tt: np.interp(tt, t, g)
    g0 = float(g[0])
    data.qpos[jq] = q[0]
    data.qpos[fl] = 0; data.qpos[fr] = 0
    mujoco.mj_forward(model, data)
    out_mug = []; out_q = []; out_f = []
    # settle the mug on the table first (robot frozen)
    for k in range(int(S['settle'] / dt)):
        data.qpos[jq] = q[0]; data.qvel[jv] = 0
        data.ctrl[:] = [0, 0]
        mujoco.mj_step(model, data)
    tt = t[0]
    nsub = int(round(record_dt / dt))
    for i in range(n):
        # record state at frame i
        out_mug.append(data.qpos[mq:mq + 7].copy())
        out_q.append(data.qpos[jq].copy())
        fr_state = [data.qpos[fl] - (g0 / 2 + P['robot']['fc']), data.qpos[fr] + (g0 / 2 + P['robot']['fc'])]
        if cxa is not None:
            fr_state += [data.qpos[cxa], data.qpos[cya]]
        out_f.append(np.array(fr_state))
        if i == n - 1:
            break
        t0, t1 = t[i], t[i + 1]
        m = max(1, int(round((t1 - t0) / dt)))
        h = (t1 - t0) / m
        model.opt.timestep = h
        for k in range(m):
            ta = t0 + (k + 1) * h
            if spl is not None:
                qa = spl(ta); qd = spl(ta, 1)
            else:
                qa = q[i] + (q[i + 1] - q[i]) * (k + 1) / m; qd = (q[i + 1] - q[i]) / (t1 - t0)
            data.qpos[jq] = spl(ta - h) if spl is not None else qa - qd * h
            data.qvel[jv] = qd
            gg = gi(ta)
            data.ctrl[0] = -(gg - g0) / 2 + S['squeeze']
            data.ctrl[1] = (gg - g0) / 2 - S['squeeze']
            mujoco.mj_step(model, data)
    return np.array(out_mug), np.array(out_q), np.array(out_f)


# ---------------------------------------------------------------- rendering
def robot_meshes(qv, fpos):
    """triangles of arm + gripper in world, plus a part label per triangle (for colouring)."""
    RP = P['robot']
    C, T6 = sc.arm_cylinders(qv, RP)
    Vs, Fs, L, off = [], [], [], 0

    def add(V, F, lab):
        nonlocal off
        Vs.append(V); Fs.append(F + off); L.extend([lab] * len(F)); off += len(V)
    for k, (p0, p1, r) in enumerate(C):
        V, F = sc.cyl_mesh(p0, p1, r, n=16)
        add(V, F, 'arm' if k not in (1, 2, 4) else 'cap')
    R6, h6 = T6[:3, :3], T6[:3, 3]
    gy = RP.get('gyaw', 0.0)
    R6 = R6 @ np.array([[np.cos(gy), -np.sin(gy), 0], [np.sin(gy), np.cos(gy), 0], [0, 0, 1]])
    for c, hh in sc.gripper_local(RP):
        add(sc.box_verts(c, hh) @ R6.T + h6, sc.BOX_F.copy(), 'body')
    if len(fpos) > 2:
        ax, ay = fpos[2], fpos[3]
        Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
        Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
        Rc = Rx @ Ry; zp = np.array([0, 0, P['sim'].get('comp_z', 0.21)])
        cmp = lambda V: (V - zp) @ Rc.T + zp
    else:
        cmp = lambda V: V
    for s, x in zip((-1, 1), fpos[:2]):
        off_l = np.array([x, RP.get('fy', 0.0), 0])
        V = sc.finger_local(RP, s) + off_l
        add(cmp(V) @ R6.T + h6, sc.BOX_F.copy(), 'finger')
        mc, mh = sc.mount_local(RP, s)
        add(cmp(sc.box_verts(mc + off_l, mh)) @ R6.T + h6, sc.BOX_F.copy(), 'mount')
    return np.vstack(Vs), np.vstack(Fs), L


def mug_world(qm, Vm):
    R = Rot.from_quat([qm[4], qm[5], qm[6], qm[3]]).as_matrix()
    return Vm @ R.T + qm[:3]


def render_masks(cam, mug_traj, q_traj, f_traj, tree_pose):
    Vm, Fm = mm.mesh(P['mug'], n=40)
    Vt, Ft = tree_mesh(tree_pose)
    masks = np.zeros((len(mug_traj), H, W), bool)
    for i in range(len(mug_traj)):
        Vw = mug_world(mug_traj[i], Vm)
        u, v, z = cam.project(Vw)
        x0 = int(max(0, np.floor(u.min()) - 2)); x1 = int(min(W, np.ceil(u.max()) + 3))
        y0 = int(max(0, np.floor(v.min()) - 2)); y1 = int(min(H, np.ceil(v.max()) + 3))
        if x1 <= x0 or y1 <= y0:
            continue
        Vr, Fr, _ = robot_meshes(q_traj[i], f_traj[i])
        V = np.vstack([Vw, Vr, Vt]); F = np.vstack([Fm, Fr + len(Vw), Ft + len(Vw) + len(Vr)])
        ids = np.r_[np.ones(len(Fm), int), np.full(len(Fr), 2), np.full(len(Ft), 3)]
        u, v, z = cam.project(V)
        idb = raster.zbuffer(u[F], v[F], z[F], ids, H, W, roi=(x0, y0, x1, y1))
        masks[i] = idb == 1
    return masks


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    IN, OUT = a[0], a[1]
    do_render = '--render' in sys.argv
    os.makedirs(OUT, exist_ok=True)
    T0 = time.time()
    rob = dict(np.load(os.path.join(IN, 'robot.npz')))
    img = cv2.imread(os.path.join(IN, 'first.png'))
    mask = cv2.imread(os.path.join(IN, 'mask_mug.png'), 0) > 127
    cam = camera()
    (Rm, pm), lm = fit_mug_start(cam, mask)
    tree_pose, lt = fit_tree(cam, img, mask)
    print(f'start fit: mug {pm.round(4)} yaw {np.degrees(Rot.from_matrix(Rm).as_euler("zyx")[0]):.1f} (err {lm:.2f}), '
          f'tree {np.round(tree_pose, 4)} (err {lt:.2f})  [{time.time()-T0:.1f}s]', flush=True)
    mug_traj, q_traj, f_traj = simulate(rob, (Rm, pm), tree_pose)
    print(f'simulated [{time.time()-T0:.1f}s]', flush=True)
    masks = render_masks(cam, mug_traj, q_traj, f_traj, tree_pose)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), mug=masks)
    np.savez_compressed(os.path.join(OUT, 'state.npz'), mug=mug_traj, q=q_traj, f=f_traj, tree=tree_pose)
    print(f'masks written [{time.time()-T0:.1f}s]', flush=True)
    if do_render:
        import render_video
        render_video.render_all(P, cam, img, mask, mug_traj, q_traj, f_traj, tree_pose, OUT)
        print(f'videos written [{time.time()-T0:.1f}s]', flush=True)


if __name__ == '__main__':
    main()
