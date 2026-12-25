"""Calibrated scene: camera, block, table and silhouette rasteriser.

World frame: (x, y) are the table coordinates of robot.npz['tip']; z is up and z = 0 is the
bottom of the stick. All numbers were fitted once on the three dev examples.
"""
import cv2
import numpy as np

# pinhole camera: focal length (px at 320x240), rotation vector, translation, radial k1
F = 298.89440
RVEC = np.array([1.799600, 1.833900, -0.676000])
TVEC = np.array([0.090800, -0.380500, 1.272000])
K1 = 0.004600
CX, CY = 159.5, 119.5
R = cv2.Rodrigues(RVEC)[0]
CAM_POS = -R.T @ TVEC

# T block (metres): bar L1 x W1, stem L2 x W2, height H; table surface at z = ZT
L1, W1, L2, W2, HEIGHT, ZT = 0.16045, 0.04249, 0.11791, 0.04246, 0.03227, -0.00789

# geometric centroid of the outline, measured from the lower edge of the bar
YC = (L1 * W1 * W1 / 2 - L2 * W2 * L2 / 2) / (L1 * W1 + L2 * W2)

# outline, body frame (origin at the centroid), counter-clockwise starting at the bar
OUTLINE = np.array([[-L1 / 2, 0], [-W2 / 2, 0], [-W2 / 2, -L2], [W2 / 2, -L2],
                    [W2 / 2, 0], [L1 / 2, 0], [L1 / 2, W1], [-L1 / 2, W1]]) - [0, YC]


def project(X):
    """World points (N, 3) -> pixel coordinates (N, 2) in the recorded camera."""
    Xc = X @ R.T + TVEC
    xn = Xc[:, :2] / Xc[:, 2:3]
    r2 = (xn ** 2).sum(1, keepdims=True)
    return F * xn * (1 + K1 * r2) + [CX, CY]


def backproject(uv, z):
    """Pixels (N, 2) -> world (x, y) on the plane at height z."""
    d = np.c_[(uv - [CX, CY]) / F, np.ones(len(uv))] @ R
    return CAM_POS[:2] + d[:, :2] * ((z - CAM_POS[2]) / d[:, 2:3])


def outline_world(pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return OUTLINE @ np.array([[c, s], [-s, c]]) + pose[:2]


def block_vertices(pose):
    """(16, 3): 8 bottom then 8 top vertices."""
    q = outline_world(pose)
    return np.vstack([np.c_[q, np.full(8, ZT)], np.c_[q, np.full(8, ZT + HEIGHT)]])


def coverage(pose, roi=(0, 0, 320, 240), S=8):
    """Fraction of each pixel covered by the full silhouette of the block at `pose`."""
    x0, y0, x1, y1 = roi
    uv = (project(block_vertices(pose)) - [x0, y0] + 0.5) * S - 0.5
    img = np.zeros(((y1 - y0) * S, (x1 - x0) * S), np.uint8)
    bot, top = uv[:8], uv[8:]
    polys = [bot, top] + [np.array([bot[i], bot[(i + 1) % 8], top[(i + 1) % 8], top[i]])
                          for i in range(8)]
    for p in polys:
        p = np.clip(p, -4000, 8000)
        cv2.fillPoly(img, [np.round(p * 16).astype(np.int32)], 255, 8, 4)
    return cv2.resize(img, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) / 255.0


def silhouette(pose):
    """bool (240, 320): full silhouette of the block, ignoring occlusion."""
    V = block_vertices(pose)
    if (V @ R.T + TVEC)[:, 2].min() < 0.05:          # knocked behind the camera
        return np.zeros((240, 320), bool)
    uv = project(V)
    lo = np.floor(uv.min(0)).astype(int) - 2
    hi = np.ceil(uv.max(0)).astype(int) + 3
    x0, y0 = max(lo[0], 0), max(lo[1], 0)
    x1, y1 = min(hi[0], 320), min(hi[1], 240)
    out = np.zeros((240, 320), bool)
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = coverage(pose, (x0, y0, x1, y1)) > 0.5
    return out


def _seg_dist(pts, a, b):
    e = b - a
    w = pts[:, None, :] - a
    t = np.clip((w * e).sum(2) / np.maximum((e * e).sum(1), 1e-12), 0, 1)
    return np.sqrt(((w - e * t[..., None]) ** 2).sum(2))


_FACES = [list(range(8)), list(range(8, 16))] + \
         [[i, (i + 1) % 8, 8 + (i + 1) % 8, 8 + i] for i in range(8)]
_EA = np.array([f[k] for f in _FACES for k in range(len(f))])
_EB = np.array([f[(k + 1) % len(f)] for f in _FACES for k in range(len(f))])
_FS = np.cumsum([0] + [len(f) for f in _FACES])[:-1]


def _signed_dist(pose, pts):
    """Signed pixel distance of image points to the projected block (negative inside)."""
    V = project(block_vertices(pose))
    a, b = V[_EA], V[_EB]
    d = _seg_dist(pts, a, b)
    e = b - a
    cross = (a[:, 1] > pts[:, None, 1]) != (b[:, 1] > pts[:, None, 1])
    with np.errstate(divide='ignore', invalid='ignore'):
        xi = a[:, 0] + e[:, 0] * (pts[:, None, 1] - a[:, 1]) / e[:, 1]
    inside = np.add.reduceat(cross & (pts[:, None, 0] < xi), _FS, axis=1) % 2 == 1
    dm = np.minimum.reduceat(d, _FS, axis=1)
    return np.where(inside, -dm, dm).min(1)


def fit_pose(mask):
    """Start state: the pose (x, y, angle) whose silhouette matches the first-frame mask."""
    from scipy.optimize import least_squares
    mask = mask > 0 if mask.ndim == 2 else mask[..., 0] > 0
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        raise ValueError('mask_T.png is (almost) empty: cannot find the block')
    pad = 10
    roi = (max(xs.min() - pad, 0), max(ys.min() - pad, 0),
           min(xs.max() + pad, 320), min(ys.max() + pad, 240))
    M = mask[roi[1]:roi[3], roi[0]:roi[2]].astype(float)
    mm = np.pad(mask, 1)
    by, bx = np.nonzero(mm[1:-1, 1:] != mm[1:-1, :-1])
    pts = [np.c_[bx - 0.5, by]]
    by, bx = np.nonzero(mm[1:, 1:-1] != mm[:-1, 1:-1])
    pts.append(np.c_[bx, by - 0.5])
    pts = np.vstack(pts).astype(float)
    pts = pts[::max(1, len(pts) // 160)]

    centre = backproject(np.array([[xs.mean(), ys.mean()]]), ZT + HEIGHT)[0]
    cands = [np.r_[centre, a] for a in np.arange(24) * np.pi / 12]
    cands.sort(key=lambda p: ((coverage(p, roi, 4) - M) ** 2).sum())

    def res(p):
        e = _signed_dist(p, pts)
        return np.sign(e) * np.sqrt(2 * (np.sqrt(1 + e * e) - 1))   # soft-L1

    best, score = None, -1.0
    for c in cands[:6]:
        p = least_squares(res, c, x_scale=[.01, .01, .1], diff_step=1e-7, method='lm',
                          max_nfev=200).x
        cov = coverage(p, roi) > 0.5
        iou = (cov & (M > 0)).sum() / max((cov | (M > 0)).sum(), 1)
        if iou > score:
            best, score = p, iou
    return best, score
