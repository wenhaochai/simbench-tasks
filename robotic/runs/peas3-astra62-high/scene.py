from pathlib import Path
import ctypes
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
# Camera and scoop vertices jointly fitted by multiview reprojection of tool landmarks.
CAM_POS = np.array([0.64782, 0.22313, 0.40309])
CAM_ROT = Rotation.from_rotvec([1.975714, 1.974691, -0.466029]).as_matrix()
FOCAL = 383.47
CENTER = np.array([305.94, 236.17])
TOOL = np.array([[-0.0177, 0.0034, -0.0372], [0.0356, -0.0595, -0.035], [0.034, 0.0638, -0.0344], [0.1527, 0.0034, -0.0323], [0.039, 0.001, -0.094]])
TABLE = -0.047

def project(points):
    q = (points - CAM_POS) @ CAM_ROT.T
    return CENTER + q[..., :2] / q[..., 2:] * FOCAL

def unproject(uv, z):
    uv = np.asarray(uv)
    ray = np.concatenate([(uv - CENTER) / FOCAL, np.ones((*uv.shape[:-1], 1))], axis=-1) @ CAM_ROT
    return CAM_POS + ray * ((z - CAM_POS[2]) / ray[..., 2:])

def axis(a, k):
    return Rotation.from_rotvec(a[..., None] * np.eye(3)[k]).as_matrix()

def kinematics(j):
    yaw = axis(j[:, 0], 2)
    p2 = yaw @ axis(j[:, 1], 1)
    p3 = yaw @ axis(j[:, 1] - j[:, 2], 1)
    p4 = yaw @ axis(j[:, 1] - j[:, 2] - j[:, 3], 1)
    p5 = p4 @ axis(-j[:, 4], 2)
    p6 = p5 @ axis(j[:, 5], 0)
    shoulder = np.array([0, 0, 0.104]) + yaw @ np.array([0.02, 0, 0])
    elbow = shoulder + p2 @ np.array([-0.264, 0, 0])
    wrist = elbow + p3 @ np.array([0.245, 0, 0.06])
    roll = wrist + p4 @ np.array([0.074, 0, 0])
    return (p6, [shoulder, elbow, wrist, roll])

class Container:

    def __init__(self, rim, ztop, zfloor, inset, rounding):
        flat = unproject(rim, ztop)[:, :2]
        self.center = flat.mean(0)
        forward = flat[2:].mean(0) - flat[:2].mean(0)
        self.axis = forward / np.linalg.norm(forward)
        self.side = np.array([-self.axis[1], self.axis[0]])
        self.half = np.array([np.ptp(flat @ self.axis), np.ptp(flat @ self.side)]) * 0.5
        self.ztop = ztop
        self.floor = zfloor
        self.inset = inset
        self.rounding = rounding

    def loop(self, z, extra=0):
        frac = np.clip((self.ztop - z) / (self.ztop - self.floor), 0, 1)
        a, b = self.half - self.inset * frac + extra
        r = self.rounding
        pts = []
        for sx, sy, start in [(1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)]:
            for theta in np.linspace(start, start + 90, 4) * np.pi / 180:
                pts.append(self.center + ((a - r) * sx + r * np.cos(theta)) * self.axis + ((b - r) * sy + r * np.sin(theta)) * self.side)
        return np.column_stack([pts, np.full(len(pts), z)])

    def physics(self):
        return [*self.center, *self.axis, *self.half, self.ztop, self.floor, self.inset, self.rounding]

def tray_rim(im, region):
    b, g, r = np.moveaxis(im.astype(float), 2, 0)
    red = (r > 2.3 * g) & (r > 2.1 * b) & (r > 48)
    _, x = np.nonzero(region[:, 200:])
    cx = int(np.median(x)) + 200 if len(x) else 313
    ys, xs = np.mgrid[:480, :640]
    red &= (abs(xs - cx) < 82) & (ys > 45) & (ys < 280)
    cols = np.arange(cx - 27, cx + 28, 2)
    back = []
    front = []
    for x in cols:
        # Discontinuities across the back rim and the near lip of the open tray.
        line = cv2.GaussianBlur(r[:, x:x + 1], (1, 5), 1).ravel()
        b0 = np.argmin(np.diff(line[65:107])) + 66
        y0 = np.argmin(np.diff(line[195:240])) + 196
        back.append(b0)
        front.append(y0)
    by, fy = (np.median(back), np.median(front))
    ls = []
    rs = []
    rows = np.arange(by + 29, fy - 27, 2).astype(int)
    for y in rows:
        xx = np.flatnonzero(red[y])
        ls.append(xx[0] if len(xx) else cx - 55)
        rs.append(xx[-1] if len(xx) else cx + 55)

    def edge(vals):
        p = np.polyfit(rows, vals, 1)
        good = np.abs(np.polyval(p, rows) - vals) < 2.5
        return np.polyfit(rows[good], np.asarray(vals)[good], 1) if good.sum() > 4 else p
    l, h = (edge(ls), edge(rs))
    slope = np.clip(np.polyfit(cols, front, 1)[0], -0.1, 0.1)
    slopeb = np.clip(np.polyfit(cols, back, 1)[0], -0.1, 0.1)
    corners = []
    for yy, k, s, offset in [(by, l, slopeb, 2), (by, h, slopeb, -2), (fy, h, slope, -2), (fy, l, slope, 2)]:
        x = np.polyval(k, yy) + offset
        corners.append([x, yy + s * (x - cx)])
    return corners

class Scene:

    def __init__(self, folder):
        folder = Path(folder)
        self.first = cv2.imread(str(folder / 'first.png'))
        self.region = cv2.imread(str(folder / 'region.png'), 0) > 0
        self.mask = cv2.imread(str(folder / 'mask_peas.png'), 0) > 0
        data = np.load(folder / 'robot.npz')
        self.joints = data['joints']
        self.hand = data['hand']
        self.t = data['t']
        self.rot, self.links = kinematics(self.joints)
        self.scoop = self.hand[:, None, :] + TOOL @ self.rot.transpose(0, 2, 1)
        yy, xx = np.where(self.region[:, :200])
        shift = float(xx.min() - 9) if len(xx) else 0
        rim = np.array([[40.0, 50], [169.0, 54], [115.0, 225], [-41.0, 220]]) + [shift, 0]
        self.box = Container(rim, 0.071, -0.039, 0.002, 0.004)
        self.tray = Container(tray_rim(self.first, self.region), 0.035, -0.018, 0.0025, 0.012)

    def bed_edges(self):
        v = self.box
        b, g, r = self.first.transpose(2, 0, 1).astype(float)
        variation = cv2.blur(r * r, (5, 5)) - cv2.blur(r, (5, 5)) ** 2
        grain = (r > g + 18) & (g > b + 13) & (r > 75) & (variation > 65)
        exclude = np.zeros((480, 640), np.uint8)
        cv2.fillConvexPoly(exclude, cv2.convexHull(np.int32(project(self.scoop[0]))), 1)
        exclude = cv2.dilate(exclude, np.ones((9, 9), np.uint8))
        edges = []
        for direction, lateral, hx, hy in [(v.axis, v.side, *v.half), (v.side, v.axis, *v.half[::-1])]:
            zs = np.arange(0.061, 0.0001, -0.001)
            insets = v.inset * (v.ztop - zs) / (v.ztop - v.floor)
            t = np.linspace(-0.82, 0.82, 51)
            xy = v.center - (hx - insets)[:, None, None] * direction + (hy - insets)[:, None, None] * t[None, :, None] * lateral
            uv = np.rint(project(np.dstack([xy, np.broadcast_to(zs[:, None], xy.shape[:2])]))).astype(int)
            x, y = uv.transpose(2, 0, 1)
            valid = (x > 1) & (x < 638) & (y > 1) & (y < 478)
            x = x.clip(0, 639)
            y = y.clip(0, 479)
            hit = valid & grain[y, x]
            use = hit.any(0) & ~exclude[y, x].any(0)
            sample = zs[hit.argmax(0)][use]
            edges.append(np.clip(np.median(sample), 0.008, 0.052) if len(sample) >= 4 else 0.03)
        return edges

    def seeds(self, radius, level):
        rng = np.random.default_rng(801)
        P = []
        radii = []
        back, left = self.bed_edges()
        for vessel, tray in [(self.box, False), (self.tray, True)]:
            visible_bed = self.mask[:, 200:] if tray else self.mask[:, :200]
            if not visible_bed.any():
                continue
            # Jittered hexagonal layers, settled under gravity before recording frame zero.
            r = radius
            a, b = vessel.half - vessel.inset * 0.75
            z = vessel.floor + r
            layer = 0
            while z <= (vessel.floor + 2.8 * r if tray else level + 0.024):
                yy = np.arange(-b + r, b - r * 0.6, np.sqrt(3) * r * 1.04) + layer % 2 * r * 0.45
                for row, dy in enumerate(yy):
                    xx = np.arange(-a + r, a - r * 0.7, 2 * r * 1.04) + (row + layer) % 2 * r
                    xy = vessel.center + xx[:, None] * vessel.axis + dy * vessel.side
                    xyz = np.column_stack([xy, np.full(len(xy), z)])
                    xyz += rng.uniform(-0.16 * r, 0.16 * r, xyz.shape)
                    # Infer the edge heights from the initial photograph. Seed a
                    # shallow mound between them, allowing settling of the packing.
                    local = (xyz[:, :2] - vessel.center) @ np.array([vessel.axis, vessel.side]).T
                    h = vessel.half - vessel.inset * np.clip((vessel.ztop - z) / (vessel.ztop - vessel.floor), 0, 1)
                    q = np.abs(local) - (h - vessel.rounding)
                    sd = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0) - vessel.rounding
                    allowed = sd < -0.88 * r
                    if not tray:
                        u, w = np.clip(local / vessel.half, -1, 1).T
                        mound = (1 - u * u) * (1 - w * w)
                        edge = 0.5 * (left + back) + 0.45 * (back - left) * (-u + w)
                        ceiling = level + (edge - 0.03) + 0.01 * mound
                        allowed &= xyz[:, 2] < ceiling + rng.uniform(-r * 0.5, r * 0.5, len(xyz))
                    xyz = xyz[allowed]
                    if tray:
                        uv = np.rint(project(xyz)).astype(int)
                        xyz = xyz[self.mask[uv[:, 1].clip(0, 479), uv[:, 0].clip(0, 639)]]
                    P.extend(xyz)
                    radii.extend(rng.uniform(0.87 * r, 1.11 * r, len(xyz)))
                z += 1.64 * r * 1.02
                layer += 1
        return (np.array(P, dtype=np.float32).reshape(-1, 3), np.array(radii, dtype=np.float32))

    def run(self, sub=22, radius=0.00355, level=0.039, material=(0.27, 0.17, 0.13, 0.36)):
        p, r = self.seeds(radius, level)
        self.rad = r
        self.mass = 4 * np.pi / 3 * 1320000.0 * r ** 3
        F = len(self.t)
        N = len(r)
        out = np.empty((F, N, 3), np.float32)
        if not N:
            return out
        lib = ctypes.CDLL(str(Path(__file__).resolve().with_name('grains.so')))
        ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
        I = ctypes.c_int
        fl = ctypes.c_float
        lib.simulate.argtypes = [I, I, ptr, ptr, ptr, ptr, I, I, np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS'), ptr, fl, ptr, ptr]
        lib.simulate.restype = None
        fixed = np.float32([self.box.physics(), self.tray.physics()])
        steps = np.maximum(1, np.rint(np.diff(self.t) * 10 * sub).astype(int))
        offset = np.int32(np.r_[0, np.cumsum(steps)])
        sample = np.arange(offset[-1] + 1)
        frame = np.interp(sample, offset, np.arange(F))
        if F > 1:
            rot = Slerp(np.arange(F), Rotation.from_matrix(self.rot[:F]))(frame).as_matrix()
            hand = np.column_stack([np.interp(frame, np.arange(F), self.hand[:F, j]) for j in range(3)])
            swept = hand[:, None, :] + TOOL @ rot.transpose(0, 2, 1)
        else:
            hand = self.hand[:1]
            rot = self.rot[:1]
            swept = self.scoop[:1]
        swept = np.concatenate([swept, hand[:, None, :], rot.transpose(0, 2, 1)], axis=1)
        lib.simulate(N, F, p, r, np.ascontiguousarray(swept, dtype=np.float32), fixed, len(fixed), sub, offset, self.t.astype('f'), TABLE, np.float32(material), out)
        return out

    def grams(self, positions):
        q = positions[:, :, :2] - self.tray.center
        inside = (abs(q @ self.tray.axis) < self.tray.half[0]) & (abs(q @ self.tray.side) < self.tray.half[1]) & (positions[:, :, 2] < self.tray.ztop) & (positions[:, :, 2] > self.tray.floor - 0.002)
        return inside @ self.mass
