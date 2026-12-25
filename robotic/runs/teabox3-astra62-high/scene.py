import cv2
import numpy as np
from scipy.optimize import least_squares
from pathlib import Path
from geometry import arm, project, image_rays, UP
with np.load(Path(__file__).with_name('model.npz')) as model:
    P = model['arm']
    BOX = model['box']
    LAGS = model['lags']
    GAIN = model['gain']
    FLEX = model['flex']
    IMPRINT = model['imprint']
W, H, FLOOR, LOW, HIGH, RIM = BOX
DEPTH = 0.095
THICK = 0.00525
# Pivot is set back from the drawer front, inside the two side walls.
PIVOT = np.array([-0.0056, 0, LOW + 0.0083])


def table_back_edges():
    rays = image_rays([[0, 338], [285, 319], [639, 380]], P)
    return rays * (FLOOR / rays[:, 2:])


def front(x, low, high, margin=RIM):
    return np.array([[x, -W / 2 + margin, low], [x, W / 2 - margin, low], [x, W / 2 - margin, high], [x, -W / 2 + margin, high]])
DOOR = front(-0.001, LOW, HIGH)
BLUE = front(-0.001, 0.01, LOW - 0.009)


def ordered(mask):
    contours = cv2.findContours(mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    c = cv2.convexHull(max(contours, key=cv2.contourArea))
    q = cv2.approxPolyDP(c, 2.2, True)[:, 0, :]
    lo = q[q[:, 0] <= q[:, 0].min() + 7]
    hi = q[q[:, 0] >= q[:, 0].max() - 7]
    return np.array([lo[lo[:, 1].argmax()], hi[hi[:, 1].argmax()], hi[hi[:, 1].argmin()], lo[lo[:, 1].argmin()]])


def basis(pose):
    x, y, r = pose
    c, s = (np.cos(r), np.sin(r))
    return (np.array([x, y, FLOOR]), np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]))


def initialize(image, mask):
    door = ordered(mask)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (84, 68, 58), (110, 255, 255))
    blue[:int(door[0, 1]) + 4] = 0
    blue[:, max(0, door[:, 0].max() + 28):] = 0
    blue[blue.shape[0] - 60:] = 0
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((3, 3), 'uint8'))
    pts = DOOR.copy()
    obs = door.copy()
    # The far upper corner is frequently cut off in the annotation by the loop.
    weight = np.array([[1.0, 0.7], [1.0, 0.55], [0.8, 0.4], [0.8, 0.65]])
    if cv2.countNonZero(blue) > 100:
        bq = ordered(blue)
        if bq[0, 1] - bq[3, 1] > 45:
            pts = np.r_[pts, BLUE]
            obs = np.r_[obs, bq]
            weight = np.r_[weight, np.ones((4, 2))]

    def error(p):
        O, M = basis(p)
        return ((project(pts @ M.T + O, P) - obs) * weight).ravel()
    fit = least_squares(error, [-0.12, 0.43, 0.03], x_scale=[0.1, 0.2, 0.3], loss='soft_l1', f_scale=2)
    O, M = basis(fit.x)
    top = project(front(0, 0, H, 0) @ M.T + O, P)[3]
    xc, yc = np.int32(np.rint(top))
    wood = (image[:, :, 2].astype(float) - image[:, :, 0] > 3) & (image[:, :, 1] > 40)
    bounds = []
    for u in range(max(0, xc - 21), min(640, xc + 22)):
        yy = np.flatnonzero(wood[:, u] & (abs(np.arange(480) - yc) < 39))
        if yy.size:
            bounds.append((u, yy.min()))
    topobs = top[1]
    tw = 0.0
    if len(bounds) > 25 and yc > 5:
        xx, yy = np.array(bounds).T
        opts = []
        for v in xx[7:-7]:
            dx = xx - v
            B = np.stack([dx * 0 + 1, np.minimum(dx, 0), np.maximum(dx, 0)], 1)
            pars = np.linalg.lstsq(B, yy, rcond=None)[0]
            opts.append((np.mean(abs(B @ pars - yy)), pars[0]))
        cost, yt = min(opts)
        topobs = yt
        tw = 2.5 if cost < 2.7 else 0.0
    heights = np.linspace(door[2, 1] + 10, door[0, 1] - 9, 5).astype(int).clip(0, 479)
    xedge = []
    for y in heights:
        cut = np.flatnonzero(mask[y])
        xedge.append([cut.min(), cut.max()] if len(cut) else [0, 0])
    xedge = np.array(xedge)
    ok = xedge[:, 1] > xedge[:, 0]

    def refined(p):
        O, M = basis(p)
        uv = project(front(0, LOW, HIGH) @ M.T + O, P)
        right = project(DOOR @ M.T + O, P)
        edges = []
        for A, B in [[uv[0], uv[3]], [right[1], right[2]]]:
            edges.append(A[0] + (heights - A[1]) * (B[0] - A[0]) / (B[1] - A[1]))
        ytop = project(front(0, 0, H, 0)[3] @ M.T + O, P)[1]
        return np.r_[error(p) * 0.7, (np.array(edges).T - xedge)[ok].flatten() * 1.6, (ytop - topobs) * tw]
    return basis(least_squares(refined, fit.x, x_scale=[0.1, 0.2, 0.3], loss='soft_l1', f_scale=2).x)


def robot(q, scale=1.0):
    center = np.array([40, 110, 65, 100, -60, 10])
    q = (q - center) * GAIN + center
    q[..., 4] *= -1
    a, b, c = np.moveaxis(np.deg2rad(q[..., 1:4]), -1, 0)
    b = a - b
    c = b - c
    q[..., 1] += FLEX[0] * (0.95 * np.cos(a) + 0.54 * np.cos(b) + 0.18 * np.cos(c))
    q[..., 2] += FLEX[1] * (np.cos(b) + 0.39 * np.cos(c))
    q[..., 3] += FLEX[2] * np.cos(c)
    a, e, w, A, B, D, N, S, T, hub = arm(q, P)
    g = np.deg2rad(q[..., 5]) * P[23] + P[24]
    u = np.cos(g)[..., None] * D + np.sin(g)[..., None] * N
    pivot = A - P[25] * u
    u0 = np.cos(P[24]) * D + np.sin(P[24]) * N
    v0 = -np.sin(P[24]) * D + np.cos(P[24]) * N
    return (a * scale, e * scale, w * scale, A * scale, B * scale, D, N, S, T, hub * scale, pivot * scale, u, u0, v0)


def pose_from_lower_panel(lower):
    corners = ordered(lower)
    # Intersect rays through the bottom corners with their known elevation.
    ray = image_rays(corners[:2], P)
    corners3 = ray * ((FLOOR + BLUE[0, 2]) / ray[:, 2:])
    across = corners3[1] - corners3[0]
    guess = [*corners3.mean(0)[:2], np.arctan2(across[0], across[1])]

    def error(p):
        o, m = basis(p)
        return (project(BLUE @ m.T + o, P) - corners).ravel()

    fit = least_squares(error, guess, loss='soft_l1', f_scale=2., x_scale=[.1, .2, .3])
    return basis(fit.x)


def initial_scene(image, mask):
    """Estimate cabinet placement and the initial tray angle from the supplied still."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower = cv2.inRange(hsv, (84, 77, 92), (110, 255, 255))
    lower[420:] = 0
    # Anchor the alternative pose estimate to the fixed lower front when the tray is ajar.
    ys, xs = np.where(mask)
    if not len(xs):
        origin, axes = pose_from_lower_panel(lower) if cv2.countNonZero(lower) >= 250 else basis([-.12, .43, .03])
        return origin, axes, 0.
    origin, axes = initialize(image, mask)
    lower[:max(0, int(np.percentile(ys, 97)) - 3)] = 0
    lower[:, min(640, xs.max() + 45):] = 0
    lower = cv2.morphologyEx(lower, cv2.MORPH_CLOSE, np.ones((3, 3), 'uint8'))
    target = mask[::3, ::3]

    def overlap(o, m, theta):
        face = opened(DOOR, theta) @ m.T + o
        uv = np.rint(project(face, P) / 3).astype('int32')
        predicted = np.zeros(target.shape, 'uint8')
        cv2.fillConvexPoly(predicted, uv, 1)
        return np.count_nonzero(predicted & target) / max(1, np.count_nonzero(predicted | target))
    closed = overlap(origin, axes, 0.0)
    if closed > 0.8 or cv2.countNonZero(lower) < 250:
        return (origin, axes, 0.0)
    o, m = pose_from_lower_panel(lower)
    angles = np.linspace(0.0, 1.04, 61)
    overlaps = [overlap(o, m, a) for a in angles]
    best = np.argmax(overlaps)
    if angles[best] > 0.12 and overlaps[best] > max(0.71, closed + 0.1, overlaps[0] + 0.12):
        return (o, m, float(angles[best]))
    return (origin, axes, 0.0)


def opened(points, theta):
    c, s = (np.cos(theta), np.sin(theta))
    rotation = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return (points - PIVOT) @ rotation.T + PIVOT
