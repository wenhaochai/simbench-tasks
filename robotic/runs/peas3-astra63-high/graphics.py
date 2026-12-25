from pathlib import Path
import ctypes as ct
import cv2, numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).parent
lib = ct.CDLL(str(ROOT / 'raster.so'))
lib.draw.restype = None


def lookat(eye, at, f):

    def norm(x):
        return x / np.linalg.norm(x)
    d = norm(np.subtract(at, eye))
    right = norm(np.cross(d, [0, 0, 1]))
    down = np.cross(d, right)
    return np.r_[eye, right, down, d, f, 319.5, 239.5, 0]

el = np.radians(64.24)
CAM = np.r_[656.55, 236.0, 411.2, 0, 1, 0, np.sin(el), 0, -np.cos(el), -np.cos(el), 0, -np.sin(el), 398.2, 323, 243, -0.015]
NOV = lookat([690, 878, 551], [226, 79, 128], 688.0)

class Mesh:

    def __init__(self):
        self.parts = []

    def tris(self, faces, rgb, mat=4):
        a = np.asarray(faces).reshape(-1, 9)
        b = np.empty((len(a), 13))
        b[:, :9] = a
        b[:, 9:12] = rgb
        b[:, 12] = mat
        self.parts.append(b)

    def array(self):
        return np.concatenate(self.parts).astype(np.float32)

    def quad(self, pts, rgb, mat=4):
        self.tris(np.array(pts)[[0, 1, 2, 2, 3, 0]], rgb, mat)

    def box(self, center, dims, rgb, mat=4, rot=None):
        v = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]) * dims * 0.5
        if rot is not None:
            v = v @ rot.T
        v = v + center
        self.tris(v[[0, 1, 2, 2, 3, 0, 4, 5, 6, 6, 7, 4, 0, 1, 5, 5, 4, 0, 1, 2, 6, 6, 5, 1, 2, 3, 7, 7, 6, 2, 3, 0, 4, 4, 7, 3]], rgb, mat)

    def bridge(self, a, b, rgb, mat=4, ends=False):
        n = len(a)
        i = np.arange(n)
        j = (i + 1) % n
        self.tris(np.stack([a, b])[[0, 1, 1, 0, 0, 1], np.array([i, i, j, i, j, j]).T], rgb, mat)
        if ends:
            for v in (a, b):
                self.tris(np.stack([v, v[j], np.broadcast_to(v.mean(0), v.shape)], axis=1), rgb, mat)

    def rod(self, a, b, r, rgb, mat=4, n=12, r2=None):
        d = np.subtract(b, a)
        d = d / np.linalg.norm(d)
        u = np.cross(d, [0, 1, 0] if abs(d[1]) < 0.8 else [0, 0, 1])
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        t = np.arange(n)[:, None] * (2 * np.pi / n)
        e = np.cos(t) * u + np.sin(t) * v
        self.bridge(a + e * r, b + e * (r2 or r), rgb, mat, True)

    def wire(self, path, r, rgb, mat=4):
        for a, b in zip(path, path[1:]):
            self.rod(a, b, r, rgb, mat, 6)


def roundrect(x, y, z, hx, hy, cr, angle=0, n=7):
    t = np.linspace(0, np.pi / 2, n) + np.arange(4)[:, None] * np.pi / 2
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * np.array([hx - cr, hy - cr])
    p = np.zeros((4 * n, 3))
    p[:, :2] = np.repeat(corners, n, axis=0) + np.column_stack((np.cos(t.ravel()), np.sin(t.ravel()))) * cr
    return p @ Rotation.from_euler('z', angle).as_matrix().T + [x, y, z]


def bins(vs, yaw):
    mesh = Mesh()
    for j, (x, y, hx, hy, base, top) in enumerate(vs):
        if j:
            wall = (180, 25, 21)
            edge = (222, 44, 35)
            floor = (194, 47, 36)
            angle = yaw
            cr = 15
            hx += 1
            hy += 0.5
            xx, yy = (hx + 5, hy + 3.5)
            mat = 11
        else:
            wall = (227, 209, 195)
            edge = (243, 224, 213)
            floor = wall
            angle = -0.022
            cr = 7
            xx, yy = (hx + 5, hy + 5)
            mat = 5
        bottom = roundrect(x, y, base, hx, hy, cr, angle)
        rim = roundrect(x, y, top, xx, yy, cr, angle)
        outer = roundrect(x, y, top, xx + 2.6, yy + 2.6, cr + 2.6, angle)
        low = roundrect(x, y, base - 3, hx + 4, hy + 4, cr, angle)
        mesh.bridge(bottom, rim, wall, mat)
        mesh.bridge(rim, outer, edge, mat)
        mesh.bridge(outer, low, wall, 13)
        mesh.tris(np.stack([low, np.roll(low, 1, axis=0), np.broadcast_to([x, y, base - 3], low.shape)], axis=1), wall, 11)
        mesh.tris(np.stack([bottom, np.roll(bottom, 1, axis=0), np.broadcast_to([x, y, base], bottom.shape)], axis=1), floor, mat)
        if j:
            # openings molded into the bin handles
            for side in (-1, 1):
                mesh.wire([[x + side * xx, y - 12, top - 3], [x + side * (xx + 17), y - 11, top - 3], [x + side * (xx + 17), y + 11, top - 3], [x + side * xx, y + 12, top - 3]], 3.5, wall, 11)
        else:
            # Label fixed to the side of the storage bin, visible from the side camera
            u = np.array([1.0, -0.022, 0])
            z = np.array([0.0, 0.0, 1.0])
            v = np.array([0.022, 1.0, 0.0])
            loc = np.array([x - 26, y + hy + 6.65, 7.0])
            basis = np.stack([u, v, z], axis=1)
            mesh.box(loc, [65, 1.8, 42], (78, 71, 64), 13, basis)
            mesh.box(loc + v * 1.1 - u * 5, [40, 0.8, 27], (204, 191, 171), 13, basis)
            for k in range(11):
                mesh.box(loc + v * 1.68 + u * (k * 3 - 20), [1.1 + k % 3 * 0.42, 0.4, 16], (51, 48, 41), 13, basis)
            for k in range(4):
                mesh.box(loc + v * 1.4 + u * 22 + z * (k * 6 - 9), [8, 0.4, 2], (178, 161, 138), 13, basis)
            for side in (-1, 1):
                X = x + side * (xx - 3)
                r = Rotation.from_euler('z', angle).as_matrix()
                pt = np.array([X, y, top - 20])
                mesh.box(pt, [2, 52, 15], (134, 109, 89), 5, r)
                mesh.rod(pt + [0, -22, 0], pt + [0, 22, 0], 7, (175, 149, 122), 5, 10)
                pt[0] += side * 5
                mesh.rod(pt + [0, -22, 0], pt + [0, 22, 0], 7, (75, 61, 54), 13, 10)
    return mesh.array()


def ladle(shape):
    mesh = Mesh()
    rim = shape[[0, 1, 3, 2, 0]]
    low = shape[4]
    for a, b in zip(rim, rim[1:]):
        normal = np.cross(a - low, b - low)
        normal /= np.linalg.norm(normal)
        f = np.stack([low, a, b])
        mesh.tris(f + normal * 0.84, (46, 52, 54), 2)
        mesh.tris(f - normal * 0.84, (32, 37, 38), 2)
        mesh.rod(a, b, 1.42, (55, 61, 60), 2, 7)
        mesh.rod(a, low, 1, (39, 43, 45), 2, 6)
    return mesh.array()


def transform(mesh, pose):
    a = mesh.copy()
    a[:, :9] = (mesh[:, :9].reshape(-1, 3, 3) @ pose[1:] + pose[0]).reshape(-1, 9)
    return a


def yaw_angle(frame, region):
    y, x = np.where(region[:, 200:])
    v = y.min()
    b, g, r = cv2.split(frame.astype(np.float32))
    red = (r > 2.5 * g) & (r > 2.5 * b) & (r > 64)

    def center(rows):
        vals = []
        for row in rows:
            xs = np.where(red[row, 225:396])[0]
            if len(xs) > 60:
                vals.append(0.5 * (xs.min() + xs.max()))
        return np.median(vals) if vals else np.nan
    y1 = center(range(v + 17, v + 37))
    y2 = center(range(v + 99, v + 119))
    return np.nan_to_num(np.clip((y2 - y1 + 1.6) * 0.009, -0.12, 0.12))


def draw(geometry, p, rad, col, mode=0, photo=None, ss=1):
    cam = (NOV if mode == 2 else CAM).copy()
    cam[12:15] *= ss
    cam[13:15] += (ss - 1) / 2
    w, h = (640 * ss, 480 * ss)
    out = np.empty((h, w, 3) if mode else (h, w), np.uint8)
    args = [np.ascontiguousarray(a, np.float32) for a in [cam, geometry, p, rad, col]]
    a, b, c, d, e = [ct.c_void_p(t.ctypes.data) for t in args]
    lib.draw(w, h, a, len(geometry), b, len(p), c, d, e, ct.c_void_p(out.ctypes.data), mode, ct.c_void_p(photo.ctypes.data) if photo is not None else None)
    return out


def labels(p, r, poses, vs, shape, frame, region, initial):
    """Depth-test the grains, then close small gaps within semantically solid piles."""
    stationary = bins(vs, yaw_angle(frame, region))
    tool = np.vstack([ladle(shape), gripper()])
    col = np.zeros((len(r), 3), np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    out = np.empty((len(p), 480, 640), bool)
    for idx, (x, t) in enumerate(zip(p, poses)):
        geo = np.concatenate([stationary, transform(tool, t)])
        visible = draw(geo, x, r, col)
        m = cv2.morphologyEx(cv2.medianBlur(visible, 5), cv2.MORPH_CLOSE, kernel)
        out[idx] = (cv2.medianBlur(m, 3) != 0) & region
    out[0] = initial & region
    return out

black = (25, 27, 29)
Dark = (42, 46, 48)
Metal = (159, 166, 170)
ivory = (223, 219, 209)


def gripper():
    mesh = Mesh()
    mesh.rod([-173, 0, 0], [-135, 0, 0], 30, black, 4, 24)
    mesh.rod([-136, 0, 0], [-128, 0, 0], 29, Metal, 3, 24)
    mesh.box([-108, 0, 0], [45, 78, 46], black)
    mesh.box([-110, 0, 20], [44, 65, 10], Dark)
    for side in (-1, 1):
        mesh.box([-65, side * 31, 0], [48, 16, 38], black)
        mesh.box([-72, side * 39, 0], [23, 4, 29], Dark)
        mesh.box([-66, side * 18, 0], [41, 14, 39], ivory)
        for i in [-79, -54]:
            mesh.rod([i, side * 39, 0], [i, side * 42, 0], 4, (138, 142, 145), 3, 8)
        for x in [-94, -120]:
            for z in [-14, 14]:
                mesh.rod([x, side * 39, z], [x, side * 40, z], 2.7, Metal, 3, 6)
    mesh.box([-65, 0, 0], [41, 30, 34], ivory)
    mesh.box([-45, 1, -10], [28, 22, 37], ivory, 4, Rotation.from_euler('y', -0.49).as_matrix())
    mesh.box([-28, 1, -30], [25, 27, 17], ivory)
    for s in [-1, 1]:
        mesh.rod([-28, s * 7, -21], [-28, s * 7, -16], 4.2, Metal, 3, 8)
        mesh.rod([-28, s * 7, -16], [-28, s * 7, -15], 2, Dark, 4, 6)
    return mesh.array()


def base_scene(vs):
    mesh = Mesh()
    # Plywood work surface and extrusion frame
    mesh.box([328, 155, -59], [612, 966, 24], (218, 177, 146), 10)
    for x in [0, 657]:
        mesh.box([x, 150, -35], [52, 1250, 60], Metal, 12)
        for offset in [-19, 0, 19]:
            mesh.box([x + offset, 150, -4], [5, 1250, 3], (47, 53, 58), 12)
        mesh.box([x + 26, 150, -29], [1, 1250, 8], Dark, 12)
    for y in [-335, 644]:
        mesh.box([328, y, -72], [665, 38, 36], (99, 105, 111), 12)
    mesh.box([0, 0, 0], [102, 174, 11], black, 12)
    mesh.rod([0, 0, 4], [0, 0, 31], 50, Dark, 12, 36)
    mesh.rod([0, 0, 30], [0, 0, 44], 45, black, 12, 36)
    for u in (-1, 1):
        for v in (-1, 1):
            mesh.rod([36 * u, 70 * v, 5], [36 * u, 70 * v, 12], 6, Metal, 12, 7)
    x, y = vs[1, :2]
    mesh.box([x, y, -31], [150, 100, 32], (57, 61, 65), 12)
    mesh.box([x, y, -17], [166, 113, 6], Metal, 12)
    # Relay and scale electronics
    mesh.box([351, 493, 1], [172, 113, 96], (153, 115, 75), 12)
    mesh.box([351, 493, 52], [177, 114, 6], (188, 154, 120), 12)
    mesh.box([280, 459, 59], [14, 98, 7], (138, 104, 68), 12)
    for t in [135, 539]:
        mesh.rod([t, 521, -47], [t, 521, -22], 91, (31, 33, 32), 12, 40)
        mesh.rod([t, 521, -22], [t, 521, -21], 11, (167, 136, 109), 12, 24)
    for j in range(3):
        mesh.wire([[x + 17 + j * 7, y + 49, -39], [x + 10 + j * 8, 340, -44], [x - 30 + j * 9, 405, -44], [335, 464, -33]], 1, (64, 55, 45), 12)
    mesh.wire([[425, 462, -25], [464, 473, -40], [487, 557, -39], [470, 667, -31]], 4, black, 12)
    # The surface rests on the frame, with channels along the extrusions.
    for yy in [-233, 480]:
        mesh.box([0, yy, -179], [48, 48, 295], Metal, 12)
        mesh.box([25, yy, -179], [3, 12, 290], Dark, 12)
    mesh.box([200, 0, -385], [3500, 3500, 20], (65, 70, 71), 12)
    return mesh.array()


def linkage(q, pose):
    mesh = Mesh()
    a, b, c, d, e, f = q
    base = Rotation.from_euler('z', a).as_matrix()
    shoulder = base @ [20.0, 0.0, 104.0]
    j2 = base @ Rotation.from_euler('y', b).as_matrix()
    elbow = shoulder + j2 @ [-264, 0, 0]
    j3 = base @ Rotation.from_euler('y', b - c).as_matrix()
    wrist = elbow + j3 @ [245, 0, 60]
    j4 = base @ Rotation.from_euler('y', b - c - d).as_matrix()
    end = wrist + j4 @ [74, 0, 0]
    mesh.box(base @ [10, 0, 69], [69, 67, 66], black, 4, base)
    mesh.rod([0, 0, 44], [0, 0, 51], 45, Metal, 3, 24)
    for joint, radius, width, ax in [(shoulder, 41, 98, base[:, 1]), (elbow, 39, 91, base[:, 1]), (wrist, 33, 80, base[:, 1]), (end, 29, 64, j4[:, 2])]:
        start = joint - ax * (width / 2)
        stop = joint + ax * (width / 2)
        mesh.rod(start, stop, radius, black, 4, 24)
        for tip, sg in [(start, -1), (stop, 1)]:
            mesh.rod(tip, tip + ax * (sg * 2), radius * 0.84, Metal, 3, 24)
            mesh.rod(tip + ax * (sg * 2), tip + ax * (sg * 5), radius * 0.72, Dark, 4, 24)
            mesh.rod(tip + ax * (sg * 5), tip + ax * (sg * 6), radius * 0.32, black, 4, 16)
    for pos, stop, r, off in [(shoulder, elbow, 29, -21), (elbow, wrist, 25, 22), (wrist, end, 21, 0)]:
        side = base[:, 1]
        u = pos + side * off
        v = stop + side * off
        mesh.rod(u, v, r, Dark, 4, 10, r * 0.82)
        mesh.rod(0.82 * u + 0.18 * v, 0.19 * u + 0.81 * v, r * 0.998, (83, 87, 88), 4, 10, r * 0.87)
        mesh.rod(u - side * (r * 0.88), v - side * (r * 0.72), 6, black, 4, 8)
    # Joint cable and protective sleeve
    spline = [elbow + base @ [-12, 37, 6], elbow + base @ [2, 53, 36], wrist + base @ [-35, 47, 53], wrist + base @ [5, 42, 42], end + j4 @ [3, 26, 26], pose[0] + [-113, 11, 27] @ pose[1:]]
    from scipy.interpolate import CubicSpline
    mesh.wire(CubicSpline(np.arange(6), spline)(np.linspace(0, 5, 22)), 3.7, (23, 24, 24))
    mesh.wire([elbow + base @ [0, 10, 34], wrist + base @ [0, 18, 28], end + j4 @ [6, 10, 24], pose[0] + [-115, 0, 32] @ pose[1:]], 4, black)
    return mesh.array()


def background(img, ss):
    # Extend the parts of the stationary backdrop hidden by the tool on frame 0.
    photo = img.copy()
    photo[:42, 23:122] = cv2.resize(img[:42, 249:349], (99, 42))
    photo[:42, 122:182] = img[:42, 182:242]
    photo[42:62, 36:155] = cv2.resize(img[42:62, 278:366], (119, 20))
    photo[62:120, 28:150] = [104, 128, 153]
    photo[42:65, 23:63] = img[42:65, 201:241]
    photo[41:56, 37:158] = cv2.resize(img[41:56, 310:390], (121, 15))
    photo[19:43, 25:150] = cv2.resize(img[19:43, 246:366], (125, 24))
    return cv2.resize(photo, (640 * ss, 480 * ss), interpolation=cv2.INTER_LINEAR)


class Renderer:

    def __init__(self, vs, shape, img, region, r, ss=2):
        self.ss = ss
        self.photo = background(img, ss)
        self.rad = r
        self.base = np.vstack([base_scene(vs), bins(vs, yaw_angle(img, region))])
        self.scoop = np.vstack([ladle(shape), gripper()])
        rng = np.random.default_rng(217)
        self.colors = np.array([229.0, 163.0, 109.0]) + rng.normal(0.0, [2.0, 3.0, 7.0], (len(r), 3)) + rng.normal(0.0, 11.0, (len(r), 1))

    def frame(self, p, t, q, mode):
        structure = np.vstack([self.base, transform(self.scoop, t), linkage(q, t)])
        im = draw(structure, p, self.rad, self.colors, mode, self.photo, self.ss)
        if self.ss != 1:
            im = cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(im, (3, 3), 0.5 if mode == 1 else 0.44)

