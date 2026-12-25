"""Start state: the table positions of the three upside-down cups from the first frame's cup mask."""
import numpy as np
import cv2
from scipy.optimize import least_squares


def outline(cam, verts):
    uv, _ = cam.project(verts)
    h = cv2.convexHull(uv.astype(np.float32), returnPoints=False)[:, 0]
    return uv[h]


def signed_distance(pts, poly):
    """signed distance of points to a convex polygon (negative inside)"""
    a, e = poly, np.roll(poly, -1, 0) - poly
    w = pts[:, None, :] - a[None]
    t = np.clip((w * e[None]).sum(2) / np.maximum((e * e).sum(1), 1e-12), 0, 1)
    d = np.sqrt(((w - t[..., None] * e[None]) ** 2).sum(2)).min(1)
    cr = e[None, :, 0] * w[..., 1] - e[None, :, 1] * w[..., 0]
    inside = np.all(cr > 0, 1) | np.all(cr < 0, 1)
    return np.where(inside, -d, d)


def _table_point(cam, u, v, z):
    d = cam.R.T @ np.array([(u - cam.cx) / cam.f, (v - cam.cy) / cam.f, 1.0])
    return (cam.pos + (z - cam.pos[2]) / d[2] * d)[:2]


def fit_cups(cam, cups, cfg, mask, hidden):
    """mask: visible cups; hidden: pixels covered by the robot (no information there)"""
    zt, H, R = cfg['table_z'], cfg['cup']['height'], cfg['cup']['rim_r']
    half = lambda xy: cups.v + [xy[0], xy[1], zt]
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.array([[0.27, 0.12], [0.35, 0.08], [0.35, 0.17]])
    corners = np.array([_table_point(cam, u, v, zt + H / 2) for u in (xs.min(), xs.max()) for v in (ys.min(), ys.max())])
    lo, hi = corners.min(0), corners.max(0)
    # 1) coarse search on a half resolution image: place cups one by one, then re-place each in turn
    small = cv2.resize(mask.astype(np.uint8), (cam.w // 2, cam.h // 2), interpolation=cv2.INTER_NEAREST).astype(bool)
    known = ~cv2.resize(hidden.astype(np.uint8), (cam.w // 2, cam.h // 2), interpolation=cv2.INTER_NEAREST).astype(bool)
    grid = [(x, y) for x in np.arange(lo[0], hi[0] + 1e-9, 0.006) for y in np.arange(lo[1], hi[1] + 1e-9, 0.006)]
    stamps = []
    for xy in grid:
        uv = outline(cam, half(xy))
        m = np.zeros(small.shape, np.uint8)
        cv2.fillConvexPoly(m, np.round(((uv + 0.5) / 2 - 0.5) * 16).astype(np.int32), 1, 8, 4)
        stamps.append(np.flatnonzero(m.ravel() & known.ravel()))
    flat = small.ravel()
    chosen = [None, None, None]
    for _ in range(4):
        for i in range(3):
            covered = np.zeros(flat.shape, bool)
            others = [j for j in range(3) if j != i and chosen[j] is not None]
            for j in others:
                covered[stamps[chosen[j]]] = True
            score = np.full(len(grid), -1e9)
            for k, s in enumerate(stamps):
                if any(np.hypot(*np.subtract(grid[k], grid[chosen[j]])) < 1.9 * R for j in others):
                    continue
                inside = flat[s]
                score[k] = (inside & ~covered[s]).sum() - 1.0 * (~inside).sum() + 0.05 * inside.sum()
            chosen[i] = int(np.argmax(score))
    x0 = np.array([grid[k] for k in chosen]).ravel()
    # 2) refine: the mask boundary lies on the union of the outlines, the outlines do not leave the mask
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = np.concatenate([c[:, 0] for c in cs])[::3].astype(float)
    near_hidden = cv2.dilate(hidden.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    pts = pts[~near_hidden[pts[:, 1].astype(int), pts[:, 0].astype(int)]]
    outside = cv2.distanceTransform((~(mask | hidden)).astype(np.uint8), cv2.DIST_L2, 5).astype(float)

    def res(p):
        p = p.reshape(3, 2)
        polys = [outline(cam, half(c)) for c in p]
        r = [np.min([signed_distance(pts, q) for q in polys], 0)]
        for q in polys:
            s = np.linspace(0, len(q), 40, endpoint=False)
            qq = np.vstack([q, q[:1]])
            samp = np.stack([np.interp(s, np.arange(len(qq)), qq[:, k]) for k in (0, 1)], 1)
            u = np.clip(samp[:, 0], 0, cam.w - 1.001)
            v = np.clip(samp[:, 1], 0, cam.h - 1.001)
            i, j = u.astype(int), v.astype(int)
            fu, fv = u - i, v - j
            r.append(0.7 * ((outside[j, i] * (1 - fu) + outside[j, i + 1] * fu) * (1 - fv)
                            + (outside[j + 1, i] * (1 - fu) + outside[j + 1, i + 1] * fu) * fv))
        gap = [max(0.0, 2 * R + 0.0005 - np.linalg.norm(p[a] - p[b])) for a, b in ((0, 1), (0, 2), (1, 2))]
        r.append(np.array(gap) * 3000)
        return np.concatenate(r)

    sol = least_squares(res, x0, loss='soft_l1', f_scale=1.5, diff_step=1e-6, max_nfev=60,
                        x_scale=0.01 * np.ones(6))
    return sol.x.reshape(3, 2)
