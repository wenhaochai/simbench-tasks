"""Start state from the first frame: where the box stands on the table (x, y, yaw).

The box is flat on the table and the door is closed.  Two things are seen in the first frame:
the outline of the blue lower drawer and the given mask of the upper door.  The three numbers are
fitted so that the edges of both model quadrilaterals lie on the edges seen.
"""
import numpy as np, cv2
from scipy.optimize import least_squares
from kin import rod


def blue_mask(im):
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = ((h[..., 0] > 85) & (h[..., 0] < 112) & (h[..., 1] > 80) & (h[..., 2] > 105)).astype(np.uint8)
    m[:, 420:] = 0
    n, l, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    m = (l == 1 + st[1:, 4].argmax()).astype(np.uint8)
    c, _ = cv2.findContours(m, 0, 2)
    f = np.zeros_like(m)
    cv2.drawContours(f, c, -1, 1, -1)
    return f


def contour(m):
    c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(c, key=len)[:, 0].astype(float) if c else np.zeros((0, 2))


def pose_to_q(x, y, yaw, z=0.0006):
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
    return np.r_[cv2.Rodrigues(R)[0].ravel(), x, y, z]


def assign(cam, X, pts, th):
    """contour points -> nearest edge (TL-BL, BL-BR, BR-TR, part of TR-TL) of a projected quad"""
    Q = cam.project(X)
    d = []
    for e in range(4):
        a, b = Q[e], Q[(e + 1) % 4]
        u = b - a
        L = np.linalg.norm(u) + 1e-9
        u = u / L
        t = (pts - a) @ u / L
        dist = np.abs((pts - a) @ np.array([-u[1], u[0]]))
        ok = (t > 0.04) & (t < 0.96)
        if e == 3:   # the top edge is partly hidden by the handle
            ok = (t > 0.55) & (t < 0.95)
        d.append(np.where(ok, dist, 1e9))
    d = np.array(d)
    keep = d.min(0) < th
    return pts[keep], d.argmin(0)[keep]


def edge_res(cam, X, P, E):
    Q = cam.project(X)
    a, b = Q[E], Q[(E + 1) % 4]
    u = b - a
    u = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9)
    return (P - a)[:, 0] * (-u[:, 1]) + (P - a)[:, 1] * u[:, 0]


def quads(geo):
    y0, y1, z0, z1 = geo['y0'], geo['y1'], geo['z0'], geo['z1']
    b0, b1, c0, c1 = geo['blue']
    door = np.array([(geo['xf'], y0, z1), (geo['xf'], y0, z0), (geo['xf'], y1, z0), (geo['xf'], y1, z1)])
    blue = np.array([(0, b0, c1), (0, b0, c0), (0, b1, c0), (0, b1, c1)])
    return door, blue


def fit_pose(cam, geo, nominal, first, mask_door):
    """nominal: (x, y, yaw). Returns box pose q = (rotvec, translation) and a quality report"""
    door, blue = quads(geo)
    pts_d = contour(mask_door)
    bm = blue_mask(first)
    pts_b = contour(bm) if bm is not None and bm.sum() > 1500 else np.zeros((0, 2))

    def world(p, X):
        q = pose_to_q(*p)
        return X @ rod(q[:3]).T + q[3:]

    def silhouette_iou(p):
        m = np.zeros(mask_door.shape, np.uint8)
        cv2.fillConvexPoly(m, np.round(cam.project(world(p, door)) * 8).astype(np.int32), 1, 8, 3)
        return (m & mask_door.astype(np.uint8)).sum() / max((m | mask_door.astype(np.uint8)).sum(), 1)

    nominal = np.asarray(nominal, float)
    # coarse search on the door mask, so that a box that stands elsewhere is still found
    best = (silhouette_iou(nominal), nominal)
    for dx in np.arange(-0.06, 0.0601, 0.012):
        for dy in np.arange(-0.06, 0.0601, 0.012):
            for dw in np.arange(-0.35, 0.351, 0.07):
                p = nominal + [dx, dy, dw]
                s = silhouette_iou(p)
                if s > best[0]:
                    best = (s, p)
    starts = [best[1], nominal]
    results = []
    for p0 in starts:
        p = p0.copy()
        for th in (30, 18, 10, 6, 4, 3, 3):
            sets = []
            for X, pts, w in ((door, pts_d, 1.0), (blue, pts_b, 1.0)):
                if len(pts) < 20:
                    continue
                P, E = assign(cam, world(p, X), pts, th)
                if len(P) > 10:
                    sets.append((X, P, E, w * np.sqrt(150 / len(P))))
            if not sets:
                break

            def res(z):
                r = [edge_res(cam, world(z, X), P, E) * w for X, P, E, w in sets]
                return np.r_[np.concatenate(r), (z - nominal) / np.array([0.08, 0.08, 0.6])]

            p = least_squares(res, p, loss='soft_l1', f_scale=1.5, max_nfev=40, x_scale=[0.01, 0.01, 0.05]).x
        res_all = []
        for X, pts in ((door, pts_d), (blue, pts_b)):
            if len(pts) < 20:
                continue
            P, E = assign(cam, world(p, X), pts, 12)
            res_all.append(np.minimum(np.abs(edge_res(cam, world(p, X), P, E)), 6).mean() + 6 * (1 - len(P) / len(pts)))
        results.append((np.mean(res_all) if res_all else 1e9, p))
    score, p = min(results, key=lambda r: r[0])
    return pose_to_q(*p), dict(pose=p.tolist(), edge_error_px=float(score), door_iou=float(silhouette_iou(p)))
