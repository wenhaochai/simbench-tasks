"""Start state from the first frame: pose (x, y, yaw) of the mug tree and of the mug on the table."""
import numpy as np
import cv2
from camera import Camera, raster, W, H
import meshes

import scene

TABLE_Z = scene.REF_Z  # height at which the first frame is analysed (see scene.py)
CAM = Camera()


def pose_matrix(x, y, yaw, z=TABLE_Z):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = [x, y, z]
    return T


def fill_holes(m):
    q = np.pad(m.astype(np.uint8), 1)
    cv2.floodFill(q, None, (0, 0), 2)
    return q[1:-1, 1:-1] != 2


def coverage(V, F, roi, scale=2):
    """Coverage in [0,1] of a mesh inside the pixel window roi."""
    x0, y0, x1, y1 = roi
    w, h = x1 - x0, y1 - y0
    Xc = CAM.to_cam(V)
    uv = (CAM.project_cam(Xc) - [x0, y0]) * scale
    ids, _ = raster(uv[F], Xc[F][:, :, 2], int(w * scale), int(h * scale))
    m = (ids >= 0).astype(np.float32)
    if scale == 1:
        return m
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)


def descend(f, x, steps, shrink=0.5, rounds=6):
    """Coordinate descent with shrinking steps."""
    x = np.array(x, float)
    best = f(x)
    steps = np.array(steps, float)
    for _ in range(rounds):
        improved = True
        n = 0
        while improved and n < 8:
            improved = False
            n += 1
            for i in range(len(x)):
                for s in (1, -1):
                    y = x.copy()
                    y[i] += s * steps[i]
                    v = f(y)
                    if v < best - 1e-9:
                        best, x, improved = v, y, True
                        break
        steps *= shrink
    return x, best


def wood_mask(bgr):
    h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = ((h[..., 0] >= 10) & (h[..., 0] <= 36) & (h[..., 1] > 45) & (h[..., 2] > 125)).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def detect_tree(bgr, verbose=False):
    wood = wood_mask(bgr)
    n, lab, st, _ = cv2.connectedComponentsWithStats(wood)
    if n < 2:
        return np.array([-0.639, -0.076, 0.039]), 0.0
    big = 1 + int(np.argmax(st[1:, 4]))
    bx, by, bw, bh = st[big, :4]
    blob = lab == big
    ys, xs = np.nonzero(blob)
    low = ys >= ys.max() - 1
    corner = CAM.on_plane([[xs[low].mean() + 0.5, ys.max() + 1.0]], TABLE_Z + scene.tree_dims(TABLE_Z)['thick'])[0]
    roi = (max(bx - 60, 0), max(by - 40, 0), min(bx + bw + 60, W), min(by + bh + 40, H))
    x0, y0, x1, y1 = roi
    target = wood[y0:y1, x0:x1].astype(np.float32)
    V, F = meshes.merge([vf for _, vf in meshes.tree_parts(scene.tree_dims(TABLE_Z))])

    def cost(p, scale=1):
        T = pose_matrix(*p)
        r = coverage(V @ T[:3, :3].T + T[:3, 3], F, roi, scale)
        return float(np.abs(r - target).sum() / max(target.sum(), 1))

    cands = []
    half = scene.tree_dims(TABLE_Z)['plate'] / 2
    for yaw in np.radians(np.arange(-180, 180, 7.5)):
        T = pose_matrix(0, 0, yaw)
        corners = np.array([[i * half, j * half, 0] for i in (-1, 1) for j in (-1, 1)]) @ T[:3, :3].T
        uv = CAM.project(corners + corner)
        k = int(np.argmax(uv[:, 1]))  # the corner that would be lowest in the image
        c = corner[:2] - corners[k, :2]
        cands.append((cost((c[0], c[1], yaw)), (c[0], c[1], yaw)))
    cands.sort(key=lambda t: t[0])
    best = None
    for _, p in cands[:4]:
        q, v = descend(cost, p, [0.012, 0.012, 0.08], rounds=5)
        if best is None or v < best[1]:
            best = (q, v)
    p = best[0]

    # sub-pixel refinement: match the outline of the model to the image edges
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (0, 0), 0.7)
    edges = cv2.Canny(gray.astype(np.uint8), 30, 80)
    dist = np.minimum(cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5), 4.0)

    def chamfer(q):
        T = pose_matrix(*q)
        r = coverage(V @ T[:3, :3].T + T[:3, 3], F, roi, 2) > 0.5
        outline = r & ~cv2.erode(r.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if not outline.any():
            return 10.0
        return float(dist[y0:y1, x0:x1][outline].mean()) + 1.5 * cost(q, 1)

    # the square plate looks the same after a quarter turn: only the pegs decide, so try all four
    turns = []
    for k in range(4):
        q = np.array([p[0], p[1], (p[2] + k * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi])
        q, v = descend(chamfer, q, [0.004, 0.004, 0.02], rounds=4)
        turns.append((v, k, q))
    p = min(turns, key=lambda t: (t[0], t[1]))[2]
    if verbose:
        print('tree', p.round(4), 'mismatch', round(cost(p), 3))
    return p, cost(p)


def mug_mesh_world(p, n=28):
    V, F = meshes.mug_mesh(scene.mug_dims(TABLE_Z), n=n)
    T = pose_matrix(*p)
    return V @ T[:3, :3].T + T[:3, 3], F


def detect_mug(mask, verbose=False):
    """Fit (x, y, yaw) of the upright mug to the mask of the first frame."""
    m = mask > 0
    ys, xs = np.nonzero(m)
    roi = (max(xs.min() - 20, 0), max(ys.min() - 20, 0), min(xs.max() + 21, W), min(ys.max() + 21, H))
    x0, y0, x1, y1 = roi
    target = m[y0:y1, x0:x1].astype(np.float32)
    c = CAM.on_plane([[xs.mean() + 0.5, ys.mean() + 0.5]], TABLE_Z + scene.mug_dims(TABLE_Z)['H'] / 2)[0]
    V0, F = meshes.mug_mesh(scene.mug_dims(TABLE_Z), n=20)

    def cost(p, V=V0, F=F, scale=2):
        T = pose_matrix(*p)
        x = V @ T[:3, :3].T + T[:3, 3]
        x0_, y0_ = roi[0], roi[1]
        r = coverage(x, F, roi, scale)
        r = fill_holes(r >= 0.5).astype(np.float32) * 0.5 + r * 0.5
        return float(np.abs(r - target).sum() / target.sum())

    cands = []
    for yaw in np.linspace(-np.pi, np.pi, 25)[:-1]:
        q, v = descend(lambda xy: cost((xy[0], xy[1], yaw), scale=1), c[:2], [0.008, 0.008], rounds=2)
        cands.append((v, (q[0], q[1], yaw)))
    cands.sort(key=lambda t: t[0])
    V1, F1 = meshes.mug_mesh(scene.mug_dims(TABLE_Z), n=36)
    best = None
    for _, p in cands[:3]:
        q, v = descend(lambda p: cost(p, V1, F1, 4), p, [0.004, 0.004, 0.08], rounds=6)
        if best is None or v < best[1]:
            best = (q, v)
    if verbose:
        print('mug', best[0].round(4), 'mismatch', round(best[1], 3))
    return best[0], best[1]
