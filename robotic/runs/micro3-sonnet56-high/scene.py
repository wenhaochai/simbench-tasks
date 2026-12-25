"""The calibrated scene: camera, door geometry and the pose of the oven fitted to the first frame."""
import json
import os

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from raster import Camera, hull_mesh
from robot import Arms

HERE = os.path.dirname(os.path.abspath(__file__))


def _clip_x(poly, a, b):
    """Part of a convex polygon (x, z) with a <= x <= b."""
    pts = list(poly)
    for lim, sign in ((a, 1.0), (b, -1.0)):
        out = []
        for i, u in enumerate(pts):
            v = pts[(i + 1) % len(pts)]
            iu, iv = sign * (u[0] - lim) >= 0, sign * (v[0] - lim) >= 0
            if iu:
                out.append(u)
            if iu != iv:
                out.append(u + (lim - u[0]) / (v[0] - u[0]) * (v - u))
        pts = out
    return np.array(pts)


class Scene:
    def __init__(self):
        with open(os.path.join(HERE, 'calib.json')) as f:
            c = self.c = json.load(f)
        self.cam = Camera(Rot.from_rotvec(c['cam_rotvec']).as_matrix(), c['cam_t'],
                          c['f'], c['cx'], c['cy'], c['k1'])
        self.arms = Arms(c)
        d = c['door']
        self.outline = np.array(d['outline'])          # front face of the door, (x, z)
        self.door = d
        lo, hi = self.outline.min(0), self.outline.max(0)
        self.geo = dict(hx=d['hx'], hy=d['hy'], td=d['latch_depth'],
                        bounds=(lo[0], hi[0], lo[1], hi[1]))
        self.slices = [_clip_x(self.outline, a, b) for a, b in zip(d['knots'][:-1], d['knots'][1:])]
        self.window = np.array(d['window_outline']) if 'window_outline' in d else None
        self.window_depth = c['window'][4]
        self.button = c['button']
        poses = np.array(c['poses'])
        self.table_z = float(poses[:, 3].mean())       # the table is the same in every run
        self.pose0 = poses[:, :3].mean(0)              # typical (yaw, x, y)

    # ------------------------------------------------------------ oven pose
    def mw_transform(self, pose):
        """pose = (yaw, x, y) of the front bottom left corner.  world = R @ local + t."""
        yaw, x, y = pose
        to_world = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)   # local x = right, y = into the oven
        tilt = self.c['table_tilt']
        R = Rot.from_euler('xyz', [tilt[0], tilt[1], yaw]).as_matrix() @ to_world
        return R, np.array([x, y, self.table_z])

    def world(self, pose, local):
        R, t = self.mw_transform(pose)
        return np.asarray(local, float) @ R.T + t

    def fit_pose(self, mask, window=None):
        """Place the oven so that the outline of its closed door matches the first-frame mask, and
        the outline of the dark window matches the one seen in the first frame."""
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            return self.pose0.copy()
        parts = [(max(cs, key=cv2.contourArea)[:, 0].astype(float), self.outline, 0.0, 1.0)]
        if window is not None and self.window is not None:
            parts.append((window, self.window, self.window_depth, 2.0))
        data = []
        for cnt, poly, depth, weight in parts:
            cnt = cnt[::max(1, len(cnt) // 250)]
            P = np.vstack([poly, poly[:1]])                     # samples along the model outline
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            u = np.linspace(0, s[-1], 240, endpoint=False)
            O = np.stack([np.interp(u, s, P[:, 0]), np.full_like(u, depth), np.interp(u, s, P[:, 1])], 1)
            data.append((cnt, O, weight))

        def res(pose):
            out = []
            for cnt, O, weight in data:
                uv = self.cam.project(self.world(pose, O))
                ab = np.roll(uv, -1, 0) - uv
                w = cnt[:, None] - uv[None]
                k = np.clip((w * ab).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-9), 0, 1)
                d1 = np.sqrt(((w - k[..., None] * ab) ** 2).sum(-1).min(1))        # image -> model
                d2 = np.sqrt(((uv[:, None] - cnt[None]) ** 2).sum(-1).min(1))      # model -> image
                out += [d1 * weight, d2 * weight * 0.7]
            return np.concatenate(out)

        best = None
        for dx, dy in ((0, 0), (.03, 0), (-.03, 0), (0, .03), (0, -.03)):
            sol = least_squares(res, self.pose0 + [0, dx, dy], loss='cauchy', f_scale=2.0,
                                x_scale=[.05, .02, .02], max_nfev=60)
            if best is None or sol.cost < best.cost:
                best = sol
        return best.x

    # ------------------------------------------------------------ door
    # The door is a slightly curved wedge: its front and back face depths vary along the width
    # (piecewise linear between the knots), so it is built from convex slices.
    def door_local(self, P, theta):
        """Door-closed coordinates (oven frame) -> oven frame at hinge angle theta."""
        d = self.door
        c, s = np.cos(-theta), np.sin(-theta)
        qx, qy = P[:, 0] - d['hx'], P[:, 1] - d['hy']
        return np.stack([d['hx'] + c * qx - s * qy, d['hy'] + s * qx + c * qy, P[:, 2]], 1)

    def door_prisms(self, theta):
        """Vertices (oven frame) of the convex slices of the door at hinge angle theta."""
        d, h = self.door, self.outline
        x1, z0, z1 = h[:, 0].max(), h[:, 1].min(), h[:, 1].max()
        out = []
        for poly in self.slices:
            faces = []
            for back, depth in enumerate((d['front'], d['back'])):
                px, pz = poly[:, 0], poly[:, 1]
                if back:        # the back face is bevelled
                    px = np.minimum(px, x1 - d['bevel_side'])
                    pz = np.clip(pz, z0 + d['bevel_bottom'], z1 - d['bevel_top'])
                faces.append(np.stack([px, np.interp(px, d['knots'], depth), pz], 1))
            out.append(self.door_local(np.concatenate(faces), theta))
        return out

    def door_silhouette(self, pose, theta, cam=None):
        cam = cam or self.cam
        out = np.zeros((cam.h, cam.w), np.uint8)
        for P in self.door_prisms(theta):
            uv = cam.project(self.world(pose, P))
            cv2.fillConvexPoly(out, cv2.convexHull((uv * 16).astype(np.int32)), 1, 8, 4)
        return out > 0

    def door_triangles(self, pose, theta):
        return np.concatenate([hull_mesh(self.world(pose, P)) for P in self.door_prisms(theta)])


def window_contour(first, mask):
    """Outline of the dark window of the closed door in the first frame (sub-pixel), or None."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 1000:
        return None
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    up = 4
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
    roi = cv2.resize(gray, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8))[y0:y1, x0:x1]
    inner = cv2.resize(inner, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
    if not inner.any():
        return None
    lo, hi = np.percentile(roi[inner > 0], [5, 70])
    dark = ((roi < (lo + hi) / 2) & (inner > 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, 4]))
    cs, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    area = cv2.contourArea(c)
    # accept only a solid, convex, window-sized blob
    if not 0.15 < area / (mask.sum() * up * up) < 0.55 or cv2.contourArea(cv2.convexHull(c)) > 1.08 * area:
        return None
    return (c[:, 0] + 0.5) / up - 0.5 + [x0, y0]
