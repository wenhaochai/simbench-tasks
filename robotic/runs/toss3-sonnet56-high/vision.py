"""Start state from the first frame: poses of the red cube (from its mask) and of the black cube (found by colour)."""
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from raycast import box


def contour_points(mask, keep=None):
    up = cv2.resize(mask.astype(np.uint8) * 255, None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
    cs, _ = cv2.findContours((up > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.zeros((0, 2))
    p = (max(cs, key=cv2.contourArea)[:, 0, :] + 0.5) / 4 - 0.5
    p = p[::max(1, len(p) // 90)]
    H, W = mask.shape
    ok = (p[:, 0] > 1) & (p[:, 0] < W - 2) & (p[:, 1] > 1) & (p[:, 1] < H - 2)
    if keep is not None:
        ij = np.clip(np.round(p[:, ::-1]).astype(int), 0, [H - 1, W - 1])
        ok &= keep[ij[:, 0], ij[:, 1]]
    return p[ok]


def poly_distance(pts, hull):
    """Signed distance of points to a convex polygon (negative inside)."""
    a = hull; ab = np.roll(hull, -1, 0) - a
    ap = pts[:, None, :] - a[None]
    t = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    d = np.linalg.norm(ap - t[..., None] * ab, axis=-1).min(1)
    cr = ab[None, :, 0] * ap[..., 1] - ab[None, :, 1] * ap[..., 0]
    inside = (cr > 0).all(1) | (cr < 0).all(1)
    return np.where(inside, -d, d)


CORNERS = np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)])


def cube_outline(cam, edge, pos, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    P = CORNERS * edge @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + pos
    uv = cam.project(P)
    # take the hull's vertex indices only: casting the points themselves to float32 would swamp the
    # finite-difference gradients of the fit
    return uv[cv2.convexHull(uv.astype(np.float32), returnPoints=False)[:, 0]]


def on_plane(cam, uv, z):
    x, y = int(np.clip(round(uv[0]), 0, cam.W - 1)), int(np.clip(round(uv[1]), 0, cam.H - 1))
    d = cam.rays[y, x]
    return cam.pos + (z - cam.pos[2]) / d[2] * d


def fit_cube_pose(cam, pts, edge, table_z, area_px=None):
    """(x, y, yaw) of a cube resting on the table whose outline passes through the contour points."""
    z = table_z + edge / 2
    centre = (pts.min(0) + pts.max(0)) / 2
    p0 = on_plane(cam, centre, z)
    best = None
    for yaw in np.linspace(-np.pi / 4, np.pi / 4, 7):
        def res(q):
            return poly_distance(pts, cube_outline(cam, edge, np.array([q[0], q[1], z]), q[2]))
        sol = least_squares(res, [p0[0], p0[1], yaw], loss='soft_l1', x_scale=[.01, .01, .2], max_nfev=40)
        if best is None or sol.cost < best.cost:
            best = sol
    x, y, yaw = best.x
    return np.array([x, y, (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4]), float(np.sqrt(np.mean(best.fun ** 2)))


def find_black_cube(img_rgb, robot_mask, red_mask):
    """Mask of the black cube in the first frame, or None."""
    v = img_rgb.max(-1)
    dark = (v < 60).astype(np.uint8)
    dark[:300] = 0                              # the cube stands on the table, below the far edge
    block = cv2.dilate((robot_mask | red_mask).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    dark[block] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 150 or a > 9000 or a < 0.55 * w * h or h < 12 or w < 6 or w > 2.2 * h:
            continue
        if x < 40:                              # base of the arm and cables at the left border
            continue
        if best is None or a > st[best][4]:
            best = i
    if best is None:
        return None
    m = (lab == best).astype(np.uint8)
    return cv2.morphologyEx(cv2.copyMakeBorder(m, 8, 8, 8, 8, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE,
                            np.ones((7, 7), np.uint8))[8:-8, 8:-8] > 0
