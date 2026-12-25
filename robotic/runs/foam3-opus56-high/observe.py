"""Silhouettes of the box behind the robot, and the start pose from the first frame."""
import numpy as np, cv2
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot
from scene import Solid, foam_parts, foam_world, robot_parts, link_frames, cast, real_camera, W_IMG, H_IMG

FLAT = np.eye(3)
STAND = np.array([[0, 0, 1.], [0, 1, 0], [-1, 0, 0]])


class Observer:
    def __init__(s, P, cam):
        s.P, s.cam = P, cam
        s.foam = [Solid(V) for V in foam_parts(P)]
        s.rob = {k: [(l, Solid(V), n) for l, V, n in robot_parts(P, k)] for k in ('left', 'right')}

    def robot_solids(s, q, i):
        """q: side -> (n,6) joints; world solids of frame i"""
        out = []
        for side in s.rob:
            F = link_frames(s.P, side, q[side][i:i + 1])
            out += [S.world(F[l][0][0], F[l][1][0]) for l, S, n in s.rob[side]]
        return out

    def mask(s, R, p, rob, flap=0.):
        c = s.cam; so = foam_world(s.P, s.foam, R, p, flap)
        zb = np.full((c.h, c.w), 1e9, np.float32); ib = np.zeros((c.h, c.w), np.int8)
        cast(c, so, zb, ib, ids=[1] * len(so)); 
        ys = np.flatnonzero(ib.any(1)); xs = np.flatnonzero(ib.any(0))
        if not len(ys): return ib == 1
        a = np.ascontiguousarray((ib[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] == 1).astype(np.uint8)); f = np.zeros_like(a)
        cv2.drawContours(f, cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)      # wood seen through the slots counts as box
        cast(c, rob, zb, ib, ids=[2] * len(rob), roi=(xs[0], ys[0], xs[-1] + 1, ys[-1] + 1))
        m = ib == 1; r = (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1)); m[r] |= (f > 0) & (ib[r] == 0)
        return m


def pose(v, tz, W, kind):
    b = STAND if kind else FLAT
    return Rot.from_euler('z', v[2]).as_matrix() @ b, np.array([v[0], v[1], tz + (W if kind else 0)])


def fit_start(P, cam, q0, mask, image=None):
    """x, y, yaw of the box on the table (flat, or already on its narrow side) that best explains the first mask"""
    tz, W, L = P['table_z'], P['foam']['W'], P['foam']['L']
    def level(cam):
        ob = Observer(P, cam); st = int(round(W_IMG / cam.w)); M = mask[st // 2::st, st // 2::st]; rob = ob.robot_solids(q0, 0)
        def cost(v, kind):
            m = ob.mask(*pose(v, tz, W, kind), rob); return 1 - (m & M).sum() / max((m | M).sum(), 1)
        return cost, M, rob
    low = type(cam)(cam.R, cam.c, cam.f / 2, cam.cx / 2, cam.cy / 2, cam.k1, cam.k2, w=cam.w // 2, h=cam.h // 2) if cam.w >= 160 else cam
    cost0, M, _ = level(low); cost1, _, rob1 = level(cam)
    if not M.any(): return pose(np.array([.3, -.15, 0]), tz, W, 0), (1., 0, np.array([.3, -.15, 0]))
    ys, xs = np.nonzero(M); D = low.rays[int(ys.mean()), int(xs.mean())]
    cand = []
    for kind in (0, 1):                               # coarse: position from the middle of the mask, all headings
        h = tz + (.07 if kind == 0 else .16); c = (low.c + D * (h - low.c[2]) / D[2])[:2]
        mid = np.array([W / 2, L / 2]) if kind == 0 else np.array([P['foam']['H'] / 2, L / 2])
        for yaw in np.arange(-np.pi, np.pi, np.pi / 12):
            r = Rot.from_euler('z', yaw).as_matrix()[:2, :2]; v = np.r_[c - r @ mid, yaw]
            cand.append((cost0(v, kind) + (.03 if kind else 0), kind, tuple(v)))
    def nm(cost, v, kind, s, it):
        sm = np.array(v) + np.vstack([np.zeros(3), np.diag([s, s, 6 * s])])
        return minimize(cost, v, args=(kind,), method='Nelder-Mead', options=dict(initial_simplex=sm, xatol=2e-4, fatol=1e-5, maxiter=it))
    quad = {}                                         # best coarse guesses of every quarter turn (the box is almost square)
    for c in sorted(cand): quad.setdefault((c[1], int(np.floor((c[2][2] + np.pi / 4) / (np.pi / 2))) % 4), []).append(c)
    mid = []
    for (kind, _), cs in quad.items():
        for c0, _, v in cs[:2 if kind == 0 else 1]:
            r = nm(cost0, v, kind, .03, 40); mid.append((r.fun + (.02 if kind else 0), kind, tuple(r.x)))
    mid.sort(); best = None
    look = appearance(P, cam, image, rob1, mask) if image is not None else (lambda v, kind: 0.)
    for c0, kind, v in mid:
        if c0 > mid[0][0] + .06: continue
        c = c0 + (0 if c0 > mid[0][0] + .06 else look(v, kind)) + .02 * (1 - np.cos(v[2])) / 2
        if best is None or c < best[0]: best = (c, kind, v)
    v, kind = best[2], best[1]
    r = nm(cost1, v, kind, .01, 60); r = nm(cost1, r.x, kind, .004, 60)
    v = contour_refine(P, r.x, kind, q0, mask)
    return pose(v, tz, W, kind), (r.fun, kind, v)


def outline_dist(q, parts):
    """signed distance (px, + outside) of image points q to the union of the outlines of the projected convex parts"""
    best = np.full(len(q), 1e9)
    for V in parts:
        a = cv2.convexHull(V.astype(np.float32))[:, 0].astype(float); b = np.roll(a, -1, 0); e = b - a; l = np.maximum((e ** 2).sum(1), 1e-12)
        w = q[:, None] - a[None]; t = np.clip((w * e).sum(-1) / l, 0, 1); d = np.sqrt(((w - t[..., None] * e) ** 2).sum(-1).min(1))
        side = np.sign((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()); inside = ((e[None, :, 0] * w[..., 1] - e[None, :, 1] * w[..., 0]) * side >= 0).all(1)
        best = np.minimum(best, np.where(inside, -d, d))
    return best


def contour_refine(P, v, kind, q0, mask):
    """sub-pixel fit of x, y, yaw to the outline of the mask (without the stretches where the robot covers the box)"""
    cam = real_camera(P, .5); ob = Observer(P, cam); rob = ob.robot_solids(q0, 0); W, tz = P['foam']['W'], P['table_z']
    ib = np.zeros((cam.h, cam.w), np.int8); cast(cam, rob, np.full(ib.shape, 1e9, np.float32), ib, ids=[1] * len(rob))
    hid = cv2.dilate(cv2.resize((ib > 0).astype(np.uint8), (W_IMG, H_IMG), interpolation=cv2.INTER_NEAREST), np.ones((13, 13), np.uint8)) > 0
    q = np.concatenate([c[:, 0] for c in cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]])
    q = q[~hid[q[:, 1], q[:, 0]] & (q[:, 0] > 1) & (q[:, 0] < W_IMG - 2) & (q[:, 1] > 1) & (q[:, 1] < H_IMG - 2)][::4].astype(float)
    if len(q) < 25: return v
    full = real_camera(P); parts = foam_parts(P)
    def res(v):
        R, p = pose(v, tz, W, kind); return outline_dist(q, [full.project(V @ R.T + p)[0] for V in parts]) + .5       # contour pixels lie half a pixel inside
    x = np.array(v, float); h = np.array([2e-4, 2e-4, 1e-3])
    for _ in range(12):
        r = res(x); J = np.array([(res(x + np.eye(3)[i] * h[i]) - r) / h[i] for i in range(3)]).T; w = 1 / np.sqrt(1 + r * r)
        d = np.linalg.lstsq((J.T * w) @ J + 1e-6 * np.eye(3), (J.T * w) @ r, rcond=None)[0]; d *= min(1, .01 / max(np.linalg.norm(d[:2]), 1e-9)); x = x - d
        if np.abs(d).max() < 1e-5: break
    return x if np.linalg.norm(x[:2] - np.array(v)[:2]) < .03 else np.array(v)


def appearance(P, cam, image, rob, mask):
    """how badly the lit relief of a pose correlates with the picture: walls and blocks are bright, channels and holes are dark"""
    st = int(round(W_IMG / cam.w)); g = image.mean(2).astype(np.float32); g = cv2.resize(g, (cam.w, cam.h), interpolation=cv2.INTER_AREA)
    M = cv2.erode(mask[st // 2::st, st // 2::st].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; tz = P['table_z']
    ob = Observer(P, cam); hp = lambda a: a - cv2.GaussianBlur(a, (0, 0), 6)
    def f(v, kind):
        R, p = pose(v, tz, P['foam']['W'], kind); z = np.full((cam.h, cam.w), 1e9, np.float32); ib = np.zeros(z.shape, np.int8); nb = np.zeros(z.shape + (3,), np.float32)
        cast(cam, [S.world(R, p) for S in ob.foam], z, ib, nb)
        hit = z < 1e8; Z = np.where(hit, (cam.c[2] + cam.rays[..., 2] * np.where(hit, z, 0)) - tz, 0)
        rel = np.clip(Z / .06, 0, 1).astype(np.float32) * np.where(nb[..., 2] > .5, 1, .5); a = hp(rel)[M]; b = hp(g)[M]
        a = a - a.mean(); b = b - b.mean(); return .15 * (1 - float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9)))
    return f
