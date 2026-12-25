"""Geometry in millimetres. Camera coordinates are right, down, forward."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from itertools import product
from numpy import sin, cos

class Camera:

    def __init__(self, center, axes, focal, principal=(320, 240)):
        self.center = np.array(center)
        self.axes = np.array(axes)
        self.f = focal
        self.principal = np.array(principal)

    def view(self, p):
        return (p - self.center) @ self.axes.T

    def project(self, p):
        xyz = self.view(p)
        return xyz[..., :2] * (self.f / np.maximum(xyz[..., 2:], 0.0001)) + self.principal

    def unproject(self, uv, origin, normal):
        uv = np.asarray(uv)
        direction = np.concatenate([(uv - self.principal) / self.f, np.ones(uv.shape[:-1] + (1,))], axis=-1) @ self.axes
        return self.center + direction * ((origin - self.center) @ normal / (direction @ normal))[..., None]

    @classmethod
    def calibrated(cls):
        yaw, tilt, roll = np.deg2rad([-0.324614, 2.400825, 1.790958])
        scale = 1.306144
        f = 609.568
        right = np.array([sin(yaw), -cos(yaw), 0])
        horizontal = np.array([cos(yaw), sin(yaw), 0])
        z = np.array([0, 0, 1])
        forward = horizontal * cos(tilt) - z * sin(tilt)
        down = -horizontal * sin(tilt) - z * cos(tilt)
        axes = np.stack([right * cos(roll) + down * sin(roll), down * cos(roll) - right * sin(roll), forward])
        ref = np.array([0, -220.0, 0])
        trans = np.array([131.520607 - 320, 377.471628 - 240, f]) / scale
        return cls(ref - trans @ axes, axes, f)

    @classmethod
    def look_at(cls, pos, at, f):
        forward = np.subtract(at, pos).astype(float)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        return cls(pos, np.stack([right, np.cross(forward, right), forward]), f)
CAM = Camera.calibrated()
FLOOR = 0.1117
SIZE = 29.65
CORNERS = np.array(list(product([-0.5, 0.5], repeat=3)))

def boxpoints(xy, yaw, size=SIZE, ground=FLOOR):
    return Rotation.from_euler('z', yaw).apply(CORNERS * size) + [*xy, ground + size / 2]

def fit_cube(mask, size=SIZE, ground=FLOOR, vary_size=False, occluders=None):
    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    main = max(contours, key=cv2.contourArea)
    cont = main[:, 0]
    # A finger across the front face can split the visible block into components.
    if len(contours) > 1:
        center = cont.mean(axis=0)
        radius = max(30.0, 1.45 * np.ptp(cont, axis=0).max())
        nearby = [c[:, 0] for c in contours if np.linalg.norm(c[:, 0].mean(0) - center) < radius]
        cont = np.vstack(nearby)
    # Support distances measure the full silhouette, including its short diagonal edges.
    a = np.arange(120) * np.pi / 60
    directions = np.array([cos(a), sin(a)])
    obs = (cont @ directions).max(0) + 0.25
    hidden = np.zeros(len(obs), dtype=bool)
    if occluders is not None:
        support = cont @ directions
        for j, direction in enumerate(directions.T):
            points = cont[support[:, j] > support[:, j].max() - 1]
            probes = np.rint(points + 4 * direction).astype(int)
            probes = probes.clip([0, 0], [mask.shape[1] - 1, mask.shape[0] - 1])
            hidden[j] = occluders[probes[:, 1], probes[:, 0]].mean() > 0.65
    xy = CAM.unproject(cont.mean(0), np.array([0, 0, ground + size / 2]), np.array([0, 0, 1]))[:2]
    clipped = []
    for axis, limit, sign in [(0, 0, 1), (0, 639, -1), (1, 0, 1), (1, 479, -1)]:
        if np.any(cont[:, axis] == limit):
            clipped.append((axis, limit, sign))
    pairs = np.array([(i, j) for i in range(8) for j in range(i)])

    def residual(p):
        side = p[3] if vary_size else size
        uv = CAM.project(boxpoints(p[:2], p[2], side, ground))
        if clipped:
            hits = [uv]
            a, b = (uv[pairs[:, 0]], uv[pairs[:, 1]])
            for axis, limit, sign in clipped:
                crossing = (a[:, axis] - limit) * (b[:, axis] - limit) < 0
                if crossing.any():
                    A, B = (a[crossing], b[crossing])
                    t = (limit - A[:, axis]) / (B[:, axis] - A[:, axis])
                    hits.append(A + t[:, None] * (B - A))
            uv = np.vstack(hits)
            for axis, limit, sign in clipped:
                uv = uv[(uv[:, axis] - limit) * sign >= -1e-06]
            if not len(uv):
                return np.full(len(obs) + int(vary_size), 1000.0)
        error = (uv @ directions).max(0) - obs
        if np.any(hidden):
            # A support hidden by foreground material only gives a lower bound.
            error[hidden] = np.minimum(error[hidden], 0) + 0.1 * np.maximum(error[hidden], 0)
        if clipped and vary_size:
            error = np.r_[error, (side - size) * 1.6]
        return error
    best = None
    for angle in [-0.65, -0.2, 0.2, 0.65]:
        p = np.r_[xy, angle, size] if vary_size else np.r_[xy, angle]
        r = least_squares(residual, p, loss='soft_l1', f_scale=1.3)
        if best is None or r.cost < best.cost:
            best = r
    return best.x

def obstacle(image, ground=FLOOR, red=None):
    # Keep the whole dark silhouette, even when the top is above the board's far edge.
    dark = np.uint8(image.max(2) < 62)
    if red is not None:
        dark[red] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    candidates = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        clipped = x == 0 or x + w == image.shape[1]
        if h < 11 or w < (3 if clipped else 7) or area < (55 if clipped else 115):
            continue
        if w > 103 or h > 92 or y + h < 299 - 0.026 * (x + w / 2) or (area < 0.4 * w * h):
            continue
        region = labels == index
        patch = image[region].astype(float)
        if np.median(np.ptp(patch, axis=1)) > 20:
            continue
        ring = cv2.dilate(region.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~region
        if red is not None:
            ring &= ~cv2.dilate(red.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        surround = image[ring].astype(float)
        saturation = np.mean(np.ptp(surround, axis=1) > 48) if len(surround) else 0.0
        if saturation < 0.36:
            candidates.append((index, saturation))
    best = None
    for index, saturation in candidates:
        mask = labels == index
        pose = fit_cube(mask, 19.5, ground, True, occluders=red)
        if not 12 <= pose[3] <= 30:
            continue
        points = CAM.project(boxpoints(pose[:2], pose[2], pose[3], ground))
        coverage = np.zeros_like(dark)
        cv2.fillConvexPoly(coverage, cv2.convexHull(np.rint(points).astype(np.int32)), 1)
        if red is not None:
            coverage[red] = 0
        score = np.count_nonzero(coverage & mask) / max(1, np.count_nonzero(coverage | mask))
        score -= 0.12 * saturation + 0.008 * abs(pose[3] - 19.5)
        if score > 0.67 and (best is None or score > best[0]):
            best = (score, pose, mask)
    return best[1:] if best is not None else (None, None)

def foreground_material(frame, red):
    b, g, r = frame.astype(np.float32).transpose(2, 0, 1)
    dark = frame.max(2) < 63
    colored = (b > 1.23 * r + 5) & (b > 1.12 * g + 4) | (r > 1.48 * g + 5) & (r > 1.4 * b + 4)
    return (dark | colored) & ~red

def sample_joints(robot, times, lag=1.33, smooth=0.55):
    t = np.array(robot['t'])
    values = np.column_stack([robot['joints'], robot['gripper']])
    if len(t) == 1:
        return np.broadcast_to(values, (len(times), 6)).copy()
    if smooth > 0:
        values = gaussian_filter1d(values, smooth, axis=0, mode='nearest')
    spline = CubicSpline(t, values)
    delays = np.array([0.067, 0.204, 0.038, -0.002, -0.151, 0.0]) / 30
    return np.column_stack([spline(np.clip(times - lag / 30 - delay, t[0], t[-1]))[:, i] for i, delay in enumerate(delays)])
