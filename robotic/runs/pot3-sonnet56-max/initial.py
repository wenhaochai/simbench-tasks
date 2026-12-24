"""Where is the pot in the first frame?  Fits (x, y, yaw) of the pot model to mask_pot.png.

The pot stands on the stove, the counter or the sink floor; the silhouette of its convex parts is compared
with the mask (soft coverage, so that the optimiser has a gradient).
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import scene as sc


def _ring(r, z, m=32):
    th = np.arange(m) * 2 * np.pi / m
    return np.c_[r * np.cos(th), r * np.sin(th), np.full(m, z)]


def silhouette_parts():
    """convex pieces of the pot (body, band, two handles) in the pot frame"""
    p = sc.POT
    R, Rb, H = p['R'], p['Rb'], p['H']
    body = np.vstack([_ring(Rb, 0), _ring((R + Rb) / 2 + 0.3 * (R - Rb), 0.07), _ring(R, 0.2), _ring(R, H)])
    z0, z1 = p['band_z'] - p['band_h'] / 2, p['band_z'] + p['band_h'] / 2
    band = np.vstack([_ring(R + p['band_out'], z0), _ring(R + p['band_out'], z1)])
    handles = []
    for s in (1, -1):
        q = [(s * x, s * y, z) for x, w in ((R - 0.05, 1.0), (R + p['handle_len'] * 0.7, 0.85), (R + p['handle_len'], 0.5))
             for y in (-w * p['handle_half'], w * p['handle_half'])
             for z in (p['band_z'] - p['band_h'] * 0.45, p['band_z'] + p['band_h'] * 0.45)]
        handles.append(np.array(q))
    return [body, band] + handles


def _signed_distance(points, px):
    hull = cv2.convexHull(points.astype(np.float32))[:, 0].astype(float)
    d = np.roll(hull, -1, 0) - hull
    length = np.linalg.norm(d, axis=1)
    hull, d, length = hull[length > 1e-3], d[length > 1e-3], length[length > 1e-3]
    d = d / length[:, None]
    normal = np.c_[d[:, 1], -d[:, 0]]
    normal = normal * np.sign(((hull - hull.mean(0)) * normal).sum(1).mean())
    return (px @ normal.T - (hull * normal).sum(1)).max(1)


def coverage(pos, yaw, px, parts):
    R = Rotation.from_euler('z', yaw).as_matrix()
    sdf = None
    for part in parts:
        uv, _ = sc.CAMERA.project(part @ R.T + pos)
        s = _signed_distance(uv, px)
        sdf = s if sdf is None else np.minimum(sdf, s)
    return np.clip(0.5 - sdf, 0, 1)


def backproject(uv, z):
    cam = sc.CAMERA
    x, y = (uv[0] - cam.cx) / cam.fx, (uv[1] - cam.cy) / cam.fy
    xu, yu = x, y
    for _ in range(8):
        d = 1 + cam.k1 * (xu * xu + yu * yu)
        xu, yu = x / d, y / d
    ray = np.array([xu, yu, 1.0]) @ cam.R
    centre = cam.centre
    return centre + (z - centre[2]) / ray[2] * ray


def surface_height(x, y):
    a0, a1, b0, b1 = sc.STOVE
    if a0 - 0.1 <= x <= a1 + 0.1 and b0 - 0.1 <= y <= b1 + 0.1:
        return sc.Z_STOVE
    s0, s1, t0, t1 = sc.SINK
    if s0 + 0.2 <= x <= s1 - 0.2 and t0 + 0.2 <= y <= t1 - 0.2:
        return sc.Z_COUNTER - sc.SINK_DEPTH
    return sc.Z_COUNTER


def _robot_cover(px, tip, opening, turn=None):
    """pixels that the hand may hide in the first frame"""
    from raster import rasterise
    V, F, _, _ = sc.robot_mesh(tip, opening, turn)
    buf = rasterise(sc.CAMERA.scaled(1), V, F)
    hand = cv2.dilate((buf.face >= 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    return hand[px[:, 1].astype(int), px[:, 0].astype(int)] > 0


def _below_worktop():
    """(224,224) share of each pixel through which something lower than the worktop can be seen"""
    from raster import rasterise
    V, F, _, G = sc.static_mesh()
    cam = sc.CAMERA.scaled(3)
    buf = rasterise(cam, V, F)
    group = np.where(buf.face >= 0, G[np.maximum(buf.face, 0)], 0)
    seen = ~np.isin(group, (sc.G_COUNTER, sc.G_STOVE))
    return cv2.resize(seen.astype(np.float32), (cam.width, cam.height), interpolation=cv2.INTER_AREA)


def _colour_yaw(pos, mask, image, visible, weight):
    """the two wooden handles hardly change the outline when one points at the camera; their colour helps.
    Returns the yaw that best explains silhouette + wood/blue labels of the first frame."""
    from raster import rasterise
    V, F, C, _ = sc.pot_mesh()
    wood = C[:, 0] - C[:, 2] > 20
    img = image.astype(float)
    diff = img[..., 0] - img[..., 2]                       # red - blue (image is RGB)
    is_wood, is_blue = (diff > 12) & mask, (diff < -12) & mask
    best = None
    for yaw in np.arange(36) * np.pi / 36:
        v = V @ Rotation.from_euler('z', yaw).as_matrix().T + pos
        buf = rasterise(sc.CAMERA.scaled(3), v, F)
        hit = buf.face >= 0
        layer = lambda sel: cv2.resize((hit & sel).astype(np.float32), mask.shape[::-1], interpolation=cv2.INTER_AREA)
        w = wood[np.maximum(buf.face, 0)]
        sil = (np.abs(layer(True) * visible - mask) * weight).sum()
        col = (np.abs(layer(w) - is_wood) * mask).sum() + (np.abs(layer(~w) - is_blue) * mask).sum()
        score = sil + 0.3 * col
        if best is None or score < best[0]:
            best = (score, yaw)
    return best[1]


def estimate_pose(mask, robot0=None, image=None):
    """mask: (224,224) bool.  robot0: (tip position, opening[, turn]) in the first frame.
    Returns position of the base centre (scene units), yaw, and the fit's IoU."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError('mask_pot.png is empty')
    x0, x1 = max(xs.min() - 8, 0), min(xs.max() + 9, mask.shape[1])
    y0, y1 = max(ys.min() - 8, 0), min(ys.max() + 9, mask.shape[0])
    gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    px = np.c_[gx.ravel(), gy.ravel()].astype(float)
    target = mask[gy.ravel(), gx.ravel()].astype(float)
    weight = np.ones(len(px))
    if robot0 is not None:
        weight[_robot_cover(px, *robot0) & (target == 0)] = 0.0
    parts = silhouette_parts()
    centroid = (xs.mean(), ys.mean())
    below = _below_worktop()
    z_sink = sc.Z_COUNTER - sc.SINK_DEPTH
    results = []
    for z in (sc.Z_STOVE, sc.Z_COUNTER, z_sink):
        start = backproject(centroid, z + 0.55 * sc.POT['H'])[:2]
        # on the sink floor the pot is lower than the worktop, which therefore hides part of it
        visible = below if z == z_sink else np.ones_like(below)
        seen = visible[gy.ravel(), gx.ravel()]
        res = lambda q: (coverage(np.array([q[0], q[1], z]), q[2], px, parts) * seen - target) * weight
        # coarse search over yaw (the two handles make it periodic with pi), then refine the best ones
        coarse = []
        for yaw in np.arange(12) * np.pi / 12:
            coarse.append((np.abs(res((*start, yaw))).sum(), yaw))
        fits = []
        for _, yaw in sorted(coarse)[:4]:
            fit = least_squares(res, [start[0], start[1], yaw], diff_step=[2e-3, 2e-3, 5e-3], loss='soft_l1',
                                f_scale=0.5, max_nfev=40)
            fits.append(fit)
        best = min(fits, key=lambda f: f.cost)
        results.append((best.cost, z, best.x))
    # the surface under the fitted centre has to be the one assumed in the fit
    consistent = [r for r in results if abs(surface_height(r[2][0], r[2][1]) - r[1]) < 1e-6]
    cost, z, q = min(consistent or results, key=lambda r: r[0])
    pos = np.array([q[0], q[1], z])
    visible = below if z == z_sink else np.ones_like(below)
    seen = visible[gy.ravel(), gx.ravel()]
    if image is not None:
        near = np.ones(mask.shape)
        near[gy.ravel(), gx.ravel()] = weight
        q[2] = _colour_yaw(pos, mask, image, visible, near)
        res = lambda p: (coverage(np.array([p[0], p[1], z]), q[2], px, parts) * seen - target) * weight
        q[:2] = least_squares(res, q[:2], diff_step=2e-3, loss='soft_l1', f_scale=0.5, max_nfev=30).x
        pos = np.array([q[0], q[1], z])
    cov = coverage(pos, q[2], px, parts) * seen > 0.5
    iou = (cov & (target > 0)).sum() / max((cov | (target > 0)).sum(), 1)
    return pos, float(q[2] % np.pi), float(iou)
