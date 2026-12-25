import numpy as np
import cv2
from scipy.optimize import minimize
from geometry import CAM
# Counter and hob top elevations, in tracker length units.
COUNTER = 1.035
HOB = 0.024
HEIGHT = 0.568
RADIUS = 0.595
N = 64
phi = np.arange(N) * (2 * np.pi / N)
CIRCLE = np.stack([np.cos(phi), np.sin(phi)], 1)
# Radii and elevations of the spun body, lip, inner wall and bottom.
PROFILE = np.array([
    [0.81, 0],
    [0.91, 0.046],
    [0.947, 0.15],
    [0.98, 0.73],
    [1, 0.79],
    [1, 1],
    [0.958, 1],
    [0.935, 0.78],
    [0.888, 0.14],
    [0.8, 0.07],
])

def handle(r, h, theta):
    # Two short flattened ears at the band, rounded at their outer ends.
    ring = np.array([
        [0.956, -0.236],
        [1.15, -0.213],
        [1.244, -0.125],
        [1.26, 0],
        [1.244, 0.125],
        [1.15, 0.213],
        [0.956, 0.236],
    ])
    base = ring @ np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]) * r
    return np.array([np.column_stack([base, np.full(len(base), z * h)]) for z in [0.78, 0.956]])

def hull(points):
    return cv2.convexHull(np.int32(np.rint(points * 16)))

def fit_pot(first, mask):
    y, x = np.where(mask)
    if not len(x):
        return (np.array([1.5, 2.25, COUNTER + HOB]), RADIUS, HEIGHT, 0.0)
    cy = y.max() * 0.2 + y.min() * 0.8
    cx = (x.max() + x.min()) * 0.5
    # The stove sits slightly above the wooden counter.
    on_hob = cv2.pointPolygonTest(
        np.float32([[15, 94], [77, 101], [111, 73], [56, 67]]),
        (float(cx), float(y.max() - 4)),
        False,
    ) >= 0
    z = COUNTER + HOB * on_hob
    blue = first[:, :, 0].astype(float) > first[:, :, 2].astype(float) * 1.035
    # At the top of this upright pot, the blue interior meets a pale metal band.
    top = np.zeros_like(mask)
    top[:round(cy + 5)] = True
    target = blue & mask & top
    roi = (slice(max(0, y.min() - 5), min(224, y.max() + 6)), slice(max(0, x.min() - 9), min(224, x.max() + 10)))
    offset = np.array([roi[1].start, roi[0].start])
    target = target[roi]
    truth = mask[roi]
    shape = truth.shape
    top_clip = top[roi]
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    r, h = (RADIUS, HEIGHT)
    rings = np.empty((5, N, 3))
    rings[:, :, :2] = CIRCLE[None] * (PROFILE[:5, 0, None, None] * r)
    rings[:, :, 2] = PROFILE[:5, 1, None] * h
    rim = np.column_stack([r * CIRCLE, np.full(N, h)])
    scale = 3
    shape_hi = tuple((k * scale for k in shape))

    def matte(polygons):
        canvas = np.zeros(shape_hi, np.uint8)
        for polygon in polygons:
            cv2.fillConvexPoly(canvas, scale * polygon + (scale - 1) * 8, 255, cv2.LINE_AA, 4)
        return cv2.resize(canvas, (shape[1], shape[0]), interpolation=cv2.INTER_AREA) / 255.0

    def evaluate(params):
        u, v, angle = params
        pos = CAM.hit([u, v], z + h)
        pos[2] = z
        rr = CAM.project(rim + pos) - offset
        outlines = [hull(np.concatenate([(CAM.project(rings + pos) - offset).reshape(-1, 2), rr]))]
        for a in [angle, angle + np.pi]:
            outlines.append(hull((CAM.project(handle(r, h, a) + pos) - offset).reshape(-1, 2)))
        im = matte(outlines)
        inside = matte([hull(rr)])
        # The face of a metal ear makes a local highlight on the front band. Its
        # horizontal contrast resolves yaw when the ears lie within the outer contour.
        direction = np.array([np.cos(angle), np.sin(angle)])
        forward = CAM.center[:2] - pos[:2]
        if np.dot(direction, forward) < 0:
            direction = -direction
        spot = CAM.project(pos + np.r_[1.22 * r * direction, 0.86 * h])
        du = abs(spot[0] - u)
        fac = np.clip(1 - (du / (r * 29)) ** 4, 0, 1)
        sample = cv2.getRectSubPix(gray, (17, 3), tuple(spot.astype(float))).mean(0)
        contrast = sample[6:11].mean() - 0.5 * (sample[:4].mean() + sample[-4:].mean())
        return np.abs(im - truth).sum() + 0.68 * (np.abs(inside - target) * top_clip).sum() - 1.05 * fac * np.clip(contrast, -15, 42)
    # Screen-space parameters keep the optimization well conditioned even near the horizon.
    start = np.array([cx, cy, 0.0])
    options = [start + [0, 0, a] for a in np.linspace(0, np.pi, 18, endpoint=False)]
    best = None
    for guess in sorted(options, key=evaluate)[:4]:
        steps = [0.75, 0.55, 0.115]
        simplex = guess + np.vstack([np.zeros(3), np.diag(steps)])
        result = minimize(
            evaluate,
            guess,
            method='Nelder-Mead',
            options={'initial_simplex': simplex, 'maxiter': 140, 'xatol': 0.001},
        )
        if best is None or result.fun < best.fun:
            best = result
    u, v, angle = best.x
    pos = CAM.hit([u, v], z + h)
    pos[2] = z
    return (pos, r, h, angle)
