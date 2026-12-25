#!/usr/bin/env python
"""Pea scooping simulator: soft-sphere DEM (own C engine) driven by the recorded robot motion.
usage: python sim.py IN OUT [--render]
"""
import sys, os, json, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from engine import Engine, load_lib  # noqa: E402
import ctypes  # noqa: E402

CAL = json.load(open(os.path.join(HERE, 'calib.json')))
FKP = np.array(CAL['fk'])
SC = {k: np.array(v) for k, v in CAL['scoop'].items()}

# ----------------------------------------------------------------------------- parameters
P = dict(
    r=0.005, rjit=0.1, rho=1350.0, phi=0.54,            # particle radius (m), radius spread, material density (kg/m3)
    kn=300.0, e=0.4, mu=0.6, muk=0.15, muw=0.3, # contact stiffness (N/m), restitution, frictions
    e_w=0.6, mu_tray=0.1,
    dt=5e-4,
    z_table=-0.036,
    # box (inner rim corners at z_rim, vertical walls, floor)
    box_rim=[[0.219, -0.121], [0.224, 0.038], [0.464, 0.027], [0.459, -0.132]],
    box_zrim=0.063, box_zfloor=-0.036, box_zsurf=0.045,
    # tray (local frame: x along its long side); fitted pose per video from region.png
    tray_ar=0.1115, tray_br=0.0655, tray_zr=0.022, tray_zf=-0.018, tray_corner=0.015,
    tray_floor=[-0.0994, 0.1095, 0.0645, 0.0069, 0.0204],  # floor x back/front, half width, lip width, front lip width (tray frame)
    wall_th=0.002, scoop_th=0.0015,
)


# ----------------------------------------------------------------------------- kinematics
def rodr(w, th):
    w = np.asarray(w, float)
    w = w / np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    th = np.atleast_1d(th)
    s = np.sin(th)[:, None, None]
    c = np.cos(th)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def fk_all(J):
    """product of exponentials. returns hand R (N,3,3), p (N,3) and joint points (N,6,3)"""
    J = np.atleast_2d(J)
    N = len(J)
    P0 = FKP[:3]
    Rt = np.repeat(np.eye(3)[None], N, 0)
    pt = np.zeros((N, 3))
    jp = []
    for i in range(6):
        w = FKP[3 + 6 * i:6 + 6 * i]
        r = FKP[6 + 6 * i:9 + 6 * i]
        if i == 5:
            w, r = np.array([1., 0, 0]), P0
        jp.append(np.einsum('nij,j->ni', Rt, r) + pt)
        Ri = rodr(w, J[:, i])
        ti = r - np.einsum('nij,j->ni', Ri, r)
        pt = pt + np.einsum('nij,nj->ni', Rt, ti)
        Rt = Rt @ Ri
    p = np.einsum('nij,j->ni', Rt, P0) + pt
    return Rt, p, np.stack(jp, 1)


# ----------------------------------------------------------------------------- camera
def lookat(eye, target, up=(0, 0, 1)):
    eye = np.asarray(eye, float)
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, -u, f])


class Cam:
    def __init__(self, x, W=640, H=480):
        eye = np.asarray(x[0:3], float)
        Rc = lookat(eye, x[3:6])
        Rr = cv2.Rodrigues(np.array([0, 0, x[6]], float))[0]
        self.R = Rr @ Rc
        self.eye = eye
        self.t = -self.R @ eye
        self.f = float(x[7])
        self.k1 = float(x[8]) if len(x) > 8 else 0.
        self.k2 = float(x[9]) if len(x) > 9 else 0.
        self.cx, self.cy, self.W, self.H = W / 2, H / 2, W, H

    def project(self, X):
        X = np.asarray(X, float)
        Xc = X @ self.R.T + self.t
        z = Xc[..., 2]
        zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
        u = Xc[..., 0] / zs
        v = Xc[..., 1] / zs
        r2 = u * u + v * v
        s = 1 + self.k1 * r2 + self.k2 * r2 * r2
        return np.stack([self.f * u * s + self.cx, self.f * v * s + self.cy], -1), z

    def scale_at(self, X):
        """pixels per metre (radial) at points X"""
        X = np.asarray(X, float)
        Xc = X @ self.R.T + self.t
        z = Xc[..., 2]
        u = Xc[..., 0] / z
        v = Xc[..., 1] / z
        r2 = u * u + v * v
        s = 1 + self.k1 * r2 + self.k2 * r2 * r2
        return self.f * s / z

    def ray(self, uv):
        uv = np.atleast_2d(np.asarray(uv, float))
        ud = (uv[:, 0] - self.cx) / self.f
        vd = (uv[:, 1] - self.cy) / self.f
        u, v = ud.copy(), vd.copy()
        for _ in range(20):
            r2 = u * u + v * v
            s = 1 + self.k1 * r2 + self.k2 * r2 * r2
            u, v = ud / s, vd / s
        d = np.stack([u, v, np.ones_like(u)], 1) @ self.R
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def bp(self, uv, h):
        d = self.ray(uv)
        t = (h - self.eye[2]) / d[:, 2]
        return self.eye + t[:, None] * d


CAM = Cam(CAL['cam'])


# ----------------------------------------------------------------------------- geometry
def quad(a, b, c, d):
    return [a, b, c, a, c, d]


def rrect(ax, bx, rad, n=4):
    """rounded rectangle outline (local), half sizes ax, bx"""
    pts = []
    for cx, cy, a0 in [(ax - rad, bx - rad, 0), (-ax + rad, bx - rad, 90), (-ax + rad, -bx + rad, 180), (ax - rad, -bx + rad, 270)]:
        for k in range(n + 1):
            a = np.radians(a0 + 90 * k / n)
            pts.append((cx + rad * np.cos(a), cy + rad * np.sin(a)))
    return np.array(pts)


def tray_local_to_world(pose, pts2):
    cx, cy, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([cx + c * pts2[:, 0] - s * pts2[:, 1], cy + s * pts2[:, 0] + c * pts2[:, 1]], 1)


def fit_tray_pose(region, first=None):
    """fit tray (x, y, yaw) so that the projected rim matches the tray part of region.png and, when the tray
    is empty in the first frame, the visible floor matches the bright red floor pixels"""
    n, lab = cv2.connectedComponents(region.astype(np.uint8))
    comps = [(np.nonzero(lab == k)[1].mean(), k) for k in range(1, n) if (lab == k).sum() > 500]
    k = max(comps)[1]
    tm = lab == k
    ys, xs = np.nonzero(tm)
    c0 = CAM.bp(np.array([[xs.mean(), ys.mean()]]), P['tray_zr'])[0]
    outline = rrect(P['tray_ar'], P['tray_br'], P['tray_corner'])
    fl = None
    if first is not None:
        im = first.astype(int)
        f = (im[:, :, 2] > 150) & (im[:, :, 1] > 25) & (im[:, :, 1] < 90) & (im[:, :, 0] < 90) & tm
        f = cv2.morphologyEx(f.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        if f.sum() > 0.5 * tm.sum():
            fl = f
    H, W = region.shape

    def cost(pose):
        w = tray_local_to_world(pose, outline)
        uv, _ = CAM.project(np.c_[w, np.full(len(w), P['tray_zr'])])
        m = np.zeros(region.shape, np.uint8)
        cv2.fillPoly(m, [np.round(uv * 8).astype(np.int32)], 1, shift=3)
        m = m.astype(bool)
        c = 1 - (m & tm).sum() / max((m | tm).sum(), 1)
        if fl is not None:
            Wt, Ft, Lt, Ot = tray_tris(pose)
            zb = np.full((H, W), np.inf, np.float32)
            idb = np.full((H, W), -1, np.int32)
            raster_tris(CAM, np.concatenate([Wt, Lt]), zb, idb, 0)
            raster_tris(CAM, Ft, zb, idb, 100000)
            mf = idb >= 100000
            c += 1 - (mf & fl).sum() / max((mf | fl).sum(), 1)
        return c
    from scipy.optimize import minimize
    best = None
    for yaw0 in [-0.03, 0.0, 0.03]:
        x0 = np.array([c0[0], c0[1], yaw0])
        r = minimize(cost, x0, method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-5, initial_simplex=[x0, x0 + [0.008, 0, 0], x0 + [0, 0.008, 0], x0 + [0, 0, 0.03]]))
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun, tm


def tray_tris(pose):
    """tray model in world: walls (lip inner edge -> floor), floor, lip ring, outer wall"""
    ar, br, rc = P['tray_ar'], P['tray_br'], P['tray_corner']
    xb, xf, bf, lw, lwf = P['tray_floor']
    zr, zf = P['tray_zr'], P['tray_zf']
    inner = rrect(ar - (lw + lwf) / 2, br - lw, max(rc - lw, 0.003))
    inner[:, 0] += (lw - lwf) / 2
    outer = rrect(ar, br, rc)
    I = tray_local_to_world(pose, inner)
    O = tray_local_to_world(pose, outer)
    ang = np.arctan2(inner[:, 1], inner[:, 0])
    cx = (xb + xf) / 2
    d = np.stack([np.cos(ang), np.sin(ang)], 1)
    t = np.minimum(np.abs((xf - cx) / np.where(np.abs(d[:, 0]) < 1e-9, 1e-9, d[:, 0])), np.abs(bf / np.where(np.abs(d[:, 1]) < 1e-9, 1e-9, d[:, 1])))
    Fl = np.stack([cx + t * d[:, 0], t * d[:, 1]], 1)
    Fw = tray_local_to_world(pose, Fl)
    cw = tray_local_to_world(pose, np.array([[cx, 0.]]))[0]
    walls, floor, lip, outw = [], [], [], []
    n = len(I)
    for i in range(n):
        j = (i + 1) % n
        floor.append([(cw[0], cw[1], zf), (Fw[i, 0], Fw[i, 1], zf), (Fw[j, 0], Fw[j, 1], zf)])
        walls += quad((Fw[i, 0], Fw[i, 1], zf), (Fw[j, 0], Fw[j, 1], zf), (I[j, 0], I[j, 1], zr), (I[i, 0], I[i, 1], zr))
        lip += quad((I[i, 0], I[i, 1], zr), (I[j, 0], I[j, 1], zr), (O[j, 0], O[j, 1], zr), (O[i, 0], O[i, 1], zr))
        outw += quad((O[i, 0], O[i, 1], zr), (O[j, 0], O[j, 1], zr), (O[j, 0], O[j, 1], zf - 0.004), (O[i, 0], O[i, 1], zf - 0.004))
    return np.array(walls, float), np.array(floor, float), np.array(lip, float), np.array(outw, float)


def build_static(tray_pose):
    tris, th, mu, kind = [], [], [], []

    def add(ts, k, m):
        for t in np.array(ts, float).reshape(-1, 3, 3):
            tris.append(t)
            th.append(P['wall_th'])
            mu.append(m)
            kind.append(k)
    # table
    zt = P['z_table']
    add(quad((-0.2, -0.6, zt), (1.0, -0.6, zt), (1.0, 0.8, zt), (-0.2, 0.8, zt)), 0, P['muw'])
    # box: floor + 4 walls (vertical)
    R = np.array(P['box_rim'])
    zr, zf = P['box_zrim'], P['box_zfloor']
    c = [np.r_[R[i], zf] for i in range(4)]
    cu = [np.r_[R[i], zr] for i in range(4)]
    add(quad(c[0], c[1], c[2], c[3]), 1, P['muw'])
    for i in range(4):
        j = (i + 1) % 4
        add(quad(c[i], c[j], cu[j], cu[i]), 1, P['muw'])
    # tray
    W_, F_, L_, O_ = tray_tris(tray_pose)
    for T_ in (F_, W_, L_, O_):
        add(T_, 2, P['mu_tray'])
    return np.array(tris), np.array(th), np.array(mu), np.array(kind)


def scoop_tris():
    L, B, Cc, D = SC['L'], SC['B'], SC['C'], SC['D']
    return np.array([[L, B, Cc], [L, Cc, D], [L, D, B]])


def point_in_tetra(X, V):
    """X (n,3), V (4,3) -> bool inside"""
    T = np.stack([V[1] - V[0], V[2] - V[0], V[3] - V[0]], 1)
    lam = np.linalg.solve(T, (X - V[0]).T).T
    return (lam >= 0).all(1) & (lam.sum(1) <= 1)


# ----------------------------------------------------------------------------- particles
def init_particles(rng, R0, p0, region, mask_peas, tray_pose):
    r = P['r']
    s = 2.0 * r * 1.04
    Rb = np.array(P['box_rim'])
    # box local frame from corners 1 (BR) -> 2 (FR) and 1 -> 0 (BL)
    o = Rb[1]
    ex = (Rb[2] - Rb[1])
    Lx = np.linalg.norm(ex)
    ex /= Lx
    ey = (Rb[0] - Rb[1])
    Ly = np.linalg.norm(ey)
    ey /= Ly
    zf, ztop = P['box_zfloor'], P['box_zsurf'] + 0.03
    pts = []
    k = 0
    z = zf + r + 0.001
    while z < ztop:
        off = (k % 2) * s / 2
        for a in np.arange(r + 0.002 + off, Lx - r - 0.002, s):
            for b in np.arange(r + 0.002 + off, Ly - r - 0.002, s):
                q = o + a * ex + b * ey
                pts.append((q[0], q[1], z))
        z += s * 0.82
        k += 1
    X = np.array(pts)
    X[:, :2] += rng.uniform(-0.1, 0.1, (len(X), 2)) * r
    # keep the number of particles that gives the surface height box_zsurf after settling
    ntarget = int(Lx * Ly * (P['box_zsurf'] - zf) * P['phi'] / (4 / 3 * np.pi * r ** 3))
    order = np.lexsort((rng.random(len(X)), np.round(X[:, 2], 4)))
    X = X[order[:min(ntarget, len(X))]]
    # remove particles overlapping the scoop at frame 0
    V = p0 + np.array([SC['L'], SC['B'], SC['C'], SC['D']]) @ R0.T
    cen = V.mean(0)
    Vb = cen + (V - cen) * 1.15
    X = X[~point_in_tetra(X, Vb)]
    # peas already in the tray in the first frame (normally none)
    tm = region & mask_peas
    n, lab = cv2.connectedComponents(region.astype(np.uint8))
    trayreg = np.zeros_like(region)
    outline = rrect(P['tray_ar'], P['tray_br'], P['tray_corner'])
    w = tray_local_to_world(tray_pose, outline)
    uv, _ = CAM.project(np.c_[w, np.full(len(w), P['tray_zr'])])
    tmp = np.zeros(region.shape, np.uint8)
    cv2.fillPoly(tmp, [np.round(uv).astype(np.int32)], 1)
    trayreg = tmp.astype(bool) & region
    tp = tm & trayreg
    if tp.sum() > 150:
        ys, xs = np.nonzero(tp)
        Q = CAM.bp(np.stack([xs, ys], 1).astype(float), P['tray_zf'] + r)
        # one particle per disc-area of pixels on a grid
        g = np.floor(Q[:, :2] / s).astype(int)
        _, idx = np.unique(g, axis=0, return_index=True)
        Qt = Q[idx]
        Qt[:, 2] = P['tray_zf'] + r + 0.001
        X = np.vstack([X, Qt, Qt + [0.002, 0.002, s]])
    rad = r * rng.uniform(1 - P['rjit'], 1 + P['rjit'], len(X))
    m = P['rho'] * 4 / 3 * np.pi * rad ** 3
    return X, rad, m


# ----------------------------------------------------------------------------- rendering helpers
LIB = load_lib()


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def raster_tris(cam, tris_world, zbuf, idbuf=None, id0=0):
    T = np.asarray(tris_world, float).reshape(-1, 3)
    uv, z = cam.project(T)
    uvz = np.ascontiguousarray(np.c_[uv, z].reshape(-1, 9))
    LIB.render_tris(ctypes.c_int(len(uvz)), _p(uvz), ctypes.c_int(zbuf.shape[0]), ctypes.c_int(zbuf.shape[1]), _p(zbuf),
                    _p(idbuf) if idbuf is not None else None, ctypes.c_int(id0))


def raster_discs(cam, X, rad, zbuf, idbuf, id0=0, grow=1.0):
    uv, z = cam.project(X)
    pr = cam.scale_at(X) * rad * grow
    d = np.ascontiguousarray(np.c_[uv, z - rad, pr])
    LIB.render_discs(ctypes.c_int(len(d)), _p(d), ctypes.c_int(zbuf.shape[0]), ctypes.c_int(zbuf.shape[1]), _p(zbuf), _p(idbuf), ctypes.c_int(id0))
    return uv, pr


def static_occluders(tray_pose):
    """triangles that hide peas from the camera: box walls (inner+outer) and tray walls"""
    tris, th, mu, kind = build_static(tray_pose)
    sel = kind > 0
    return tris[sel]


# ----------------------------------------------------------------------------- main
def robot_occluder(Rh, ph, jp, level=1):
    """robot bodies that hide peas from the camera: gripper block and scoop handle (level 1), plus arm links (level 2)"""
    import render as rnd
    G = ph + Rh @ SC['G']
    T = [rnd.cuboid((ph + G) / 2, np.array([0.022, 0.028, 0.022]), Rh), rnd.cylinder(G, ph + Rh @ SC['B'], 0.008, 6)]
    if level >= 2:
        T.append(rnd.robot_tris(Rh, ph, jp, SC))
    if level >= 3:  # flat back of the scoop between its rim and the gripper
        w = P.get('plate_w', 1.0)
        Bw, Cw = ph + Rh @ SC['B'], ph + Rh @ SC['C']
        mid = (Bw + Cw) / 2
        T.append(np.array([[G, mid + w * (Bw - mid), mid + w * (Cw - mid)]]))
    return np.concatenate(T)


def run_sim(IN, render=False, diag=False, verbose=True, overrides=None):
    if overrides:
        overrides = dict(overrides)
        for k in ('L', 'B', 'C', 'D'):
            if k in overrides:
                SC[k] = np.array(overrides.pop(k), float)
        P.update(overrides)
    t_start = time.time()
    rob = np.load(os.path.join(IN, 'robot.npz'))
    T = np.asarray(rob['t'], float)
    J = np.asarray(rob['joints'], float)
    N = len(T)
    first = cv2.imread(os.path.join(IN, 'first.png'))
    region = cv2.imread(os.path.join(IN, 'region.png'), 0) > 127
    mpeas = cv2.imread(os.path.join(IN, 'mask_peas.png'), 0) > 127
    H, W = region.shape

    tray_pose, tray_fit, tray_reg = fit_tray_pose(region, first)
    tray_pose = np.asarray(tray_pose, float) + np.r_[P.get('tray_shift', [0, 0, 0])]
    if verbose:
        print('tray pose', np.round(tray_pose, 4), 'fit', round(tray_fit, 3), flush=True)

    rng = np.random.default_rng(12345)
    R_all, p_all, jp_all = fk_all(J)
    X, rad, m = init_particles(rng, R_all[0], p_all[0], region, mpeas, tray_pose)
    if verbose:
        print('particles', len(X), 'mass kg %.3f' % m.sum(), flush=True)
    stris, sth, smu, skind = build_static(tray_pose)
    ktris = scoop_tris()
    E = Engine(X, rad, m, stris, sth, smu, ktris, np.full(len(ktris), P['scoop_th']),
               lo=[-0.15, -0.45, P['z_table'] - 0.02], hi=[0.9, 0.75, 0.6])
    dt = P['dt']
    E.set_params(kn=P['kn'], e=P['e'], mu=P['mu'], muk=P['muk'], dt=dt, e_w=P['e_w'], coh=P.get('coh', 0.0) * 9.81 * float(np.median(m)))

    def pose12(R, p):
        out = np.zeros((len(p), 12))
        out[:, :9] = R.reshape(-1, 9)
        out[:, 9:] = p
        return out
    # settle with the scoop at its first pose
    pose0 = pose12(R_all[:1], p_all[:1])
    nset = int(0.05 / dt)
    for k in range(30):
        ps = np.repeat(pose0[:1], nset + 1, 0)
        na = E.run(nset, dt, ps)
        if na == 0 and k > 6:
            break
    if verbose:
        print('settled: surface z %.4f' % np.percentile(E.x[:, 2] + E.r, 98), flush=True)
    from scipy.interpolate import PchipInterpolator
    Jint = PchipInterpolator(T, J, axis=0) if N > 1 else None

    occl = static_occluders(tray_pose)
    sc_tris_local = ktris
    c, s_ = np.cos(tray_pose[2]), np.sin(tray_pose[2])

    def in_tray(X):
        dx = X[:, 0] - tray_pose[0]
        dy = X[:, 1] - tray_pose[1]
        lx = c * dx + s_ * dy
        ly = -s_ * dx + c * dy
        return (np.abs(lx) < P['tray_ar'] + 0.01) & (np.abs(ly) < P['tray_br'] + 0.01) & (X[:, 2] < P['tray_zr'] + 0.03) & (X[:, 2] > P['tray_zf'] - 0.01)
    Vsc = np.array([SC['L'], SC['B'], SC['C'], SC['D']])

    masks = np.zeros((N, H, W), bool)
    grams = np.zeros(N)
    D = dict(scoop_g=np.zeros(N), table_g=np.zeros(N), awake=np.zeros(N, int))
    states = [] if render else None
    t_sim = 0.
    for k in range(N):
        zbuf = np.full((H, W), np.inf, np.float32)
        idb = np.full((H, W), -1, np.int32)
        raster_tris(CAM, occl, zbuf)
        Rk, pk = R_all[k], p_all[k]
        raster_tris(CAM, pk + sc_tris_local.reshape(-1, 3) @ Rk.T, zbuf)
        if P.get('occ_robot', 3):
            raster_tris(CAM, robot_occluder(Rk, pk, jp_all[k], P.get('occ_robot', 3)), zbuf)
        raster_discs(CAM, E.x, E.r, zbuf, idb, grow=P.get('grow', 0.8))
        mk = (idb >= 0)
        if P.get('close', 0) > 0:
            kk = int(P['close'])
            mk = cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk))).astype(bool)
        masks[k] = mk & region
        grams[k] = E.m[in_tray(E.x)].sum() * 1000
        if diag:
            V = pk + Vsc @ Rk.T
            cen = V.mean(0)
            ins = point_in_tetra(E.x, cen + (V - cen) * 1.3)
            D['scoop_g'][k] = E.m[ins].sum() * 1000
            D['table_g'][k] = E.m[E.x[:, 2] < P['z_table'] + 0.012].sum() * 1000
        if render:
            states.append(E.x.astype(np.float32).copy())
        if k < N - 1:
            t0, t1 = T[k], T[k + 1]
            nsub = max(1, int(round((t1 - t0) / dt)))
            ts = np.linspace(t0, t1, nsub + 1)
            Rs, ps, _ = fk_all(Jint(ts))
            tt = time.time()
            na = E.run(nsub, (t1 - t0) / nsub, pose12(Rs, ps))
            D['awake'][k] = na
            t_sim += time.time() - tt
            if verbose and k % 50 == 0:
                print('frame', k, 'awake', na, 'tray g %.0f' % grams[k], 'elapsed %.1f' % (time.time() - t_start), flush=True)
    if verbose:
        print('done sim %.1fs total %.1fs' % (t_sim, time.time() - t_start), flush=True)
    ctx = dict(first=first, region=region, mpeas=mpeas, T=T, J=J, states=states, rad=rad, tray_pose=tray_pose)
    return masks, grams, D, ctx


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    masks, grams, D, ctx = run_sim(IN, render=render)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), peas=masks)
    np.savez_compressed(os.path.join(OUT, 'scale.npz'), grams=grams)
    if render:
        import render as rnd
        rnd.render_all(OUT, ctx, P, CAM, fk_all, SC, build_static, raster_tris, raster_discs)
        print('render done %.1fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
