"""Geometry shared by physics and renderer: camera, xArm7 + LEAP hand kinematics, robot shapes, box pose fit."""
import json, os
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
CAL = json.load(open(os.path.join(HERE, 'calib.json')))
H2 = np.pi / 2


def T(p=(0, 0, 0), rot=None):
    M = np.eye(4)
    if rot is not None:
        M[:3, :3] = rot
    M[:3, 3] = p
    return M


def rv(v):
    return R.from_rotvec(v).as_matrix()


def quat(w, x, y, z):
    return R.from_quat([x, y, z, w]).as_matrix()


# ---------------------------------------------------------------- camera
class Camera:
    """pinhole with one radial term; t of a ray = depth along the optical axis"""

    def __init__(self, f, rvec, tvec, cx, cy, k1, W=640, Hh=480):
        self.f, self.cx, self.cy, self.k1, self.W, self.H = f, cx, cy, k1, W, Hh
        self.Rm, self.t = R.from_rotvec(rvec).as_matrix(), np.array(tvec, float)
        self.C = -self.Rm.T @ self.t
        u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(Hh, dtype=float))
        xd, yd = (u - cx) / f, (v - cy) / f
        x, y = xd.copy(), yd.copy()
        for _ in range(8):
            s = 1 + k1 * (x * x + y * y)
            x, y = xd / s, yd / s
        self.D = np.stack([x, y, np.ones_like(x)], -1) @ self.Rm  # world directions

    @staticmethod
    def calibrated():
        c = CAL['cam']
        return Camera(c[0], c[1:4], c[4:7], CAL['pp'][0], CAL['pp'][1], CAL['pp'][2])

    @staticmethod
    def look_at(pos, target, f, W=640, Hh=480):
        pos = np.array(pos, float)
        fw = np.array(target, float) - pos
        fw /= np.linalg.norm(fw)
        right = np.cross(fw, [0, 0, 1])
        right /= np.linalg.norm(right)
        Rm = np.stack([right, np.cross(fw, right), fw])
        return Camera(f, R.from_matrix(Rm).as_rotvec(), -Rm @ pos, W / 2 - .5, Hh / 2 - .5, 0, W, Hh)

    def project(self, P):
        X = np.asarray(P) @ self.Rm.T + self.t
        u = X[..., :2] / np.maximum(X[..., 2:], 1e-3)
        r2 = (u ** 2).sum(-1, keepdims=True)
        return self.f * u * (1 + self.k1 * np.minimum(r2, 1.5)) + [self.cx, self.cy]


# ---------------------------------------------------------------- arm (public xArm7 model)
XARM = [((0, 0, .267), (0, 0, 0)), ((0, 0, 0), (-H2, 0, 0)), ((0, -.293, 0), (H2, 0, 0)), ((.0525, 0, 0), (H2, 0, 0)),
        ((.0775, -.3425, 0), (H2, 0, 0)), ((0, 0, 0), (H2, 0, 0)), ((.076, .097, 0), (-H2, 0, 0))]
ARM_BASE_Z = 0.12
_XARM_T = [T(p, R.from_euler('xyz', r).as_matrix()) for p, r in XARM]


def arm_fk(q):
    """link frames: [base, link1..link7]; link7 is the flange"""
    M = T((0, 0, ARM_BASE_Z))
    out = [M]
    for A, a in zip(_XARM_T, q):
        c, s = np.cos(a), np.sin(a)
        Z = np.eye(4)
        Z[0, 0] = Z[1, 1] = c
        Z[0, 1], Z[1, 0] = -s, s
        M = M @ A @ Z
        out.append(M)
    return out


# ---------------------------------------------------------------- LEAP right hand (public URDF, thumb frames fitted)
# palm frame: +x along the fingers, +y to the thumb side, +z back of the hand
# body: name, parent, position, rotation, joint axis, index in fingers[16], sign
def _hand_bodies(th):
    B = []
    mcp = [(-.007, .023, -.0187), (-.0071, -.0224, -.0187), (-.0071, -.0678, -.0187)]
    for f, n in enumerate(('if', 'mf', 'rf')):
        k = 4 * f
        B += [(n + '_mcp', 'palm', mcp[f], np.eye(3), (0, 1, 0), k + 1, 1),
              (n + '_rot', n + '_mcp', (.0381, -.0145, .0122), np.eye(3), (0, 0, -1), k, 1),
              (n + '_pip', n + '_rot', (.015, .0143, -.013), np.eye(3), (0, 1, 0), k + 2, 1),
              (n + '_dip', n + '_pip', (.0361, 0, 0), np.eye(3), (0, 1, 0), k + 3, 1)]
    B += [('th_cmc', 'palm', tuple(np.array((-.0693, -.0012, -.0216)) + th[3:6]), rv(th[6:9]) @ quat(.707107, 0, .707107, 0), (0, 0, -1), 12, 1),
          ('th_axl', 'th_cmc', (0, .0143, -.013), quat(.5, .5, -.5, .5), (0, 0, -1), 13, -1),
          ('th_mcp', 'th_axl', (0, .0145, -.017), quat(.5, -.5, .5, .5) @ rv((0, H2, 0)), (0, 0, -1), 14, 1),
          ('th_ipl', 'th_mcp', (0, .0466, .0002), quat(0, 0, 0, 1) @ rv((-H2, 0, 0)), (0, 0, -1), 15, 1)]
    return B


BLACK, DARK, TIP = (34, 34, 36), (52, 52, 56), (222, 232, 234)  # BGR
WHITE, SILVER, PLATE = (236, 236, 236), (178, 176, 172), (132, 130, 128)


def box_g(body, half, pos=(0, 0, 0), color=BLACK, rot=None, col=True):
    return dict(body=body, type='box', size=np.array(half, float), pos=np.array(pos, float),
                rot=np.eye(3) if rot is None else rot, color=color, col=col)


def rod(body, a, b, r, color, kind='capsule', col=True):
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    L = np.linalg.norm(d)
    z = d / L
    x = np.cross([0, 1, 0] if abs(z[1]) < .9 else [1, 0, 0], z)
    x /= np.linalg.norm(x)
    return dict(body=body, type=kind, size=np.array([r, L / 2]), pos=(a + b) / 2,
                rot=np.stack([x, np.cross(z, x), z], 1), color=color, col=col)


class Hand:
    def __init__(self, mount=None, ex=None, th=None, tip_r=0.013, palm_t=0.0155, slim=1.0, lift=0.0):
        mount = np.array(CAL['mount'] if mount is None else mount)
        ex = np.array(CAL['ex'] if ex is None else ex)
        th = np.array(CAL['th'] if th is None else th)
        self.M = T(mount[3:], rv(mount[:3]))  # palm in flange frame
        self.bodies = _hand_bodies(th)
        g = [box_g('palm', (.043, .053, palm_t), (-.052, -.022, -.0035 - palm_t)),
             box_g('palm', (.017, .016, .014), (-.072, .012, -.022)),
             rod('palm', *[(np.linalg.inv(self.M) @ [0, 0, z, 1])[:3] for z in (0, .03)], .037, DARK, 'cyl')]
        for n in ('if', 'mf', 'rf'):
            g += [box_g(n + '_mcp', (.019, .0135, .0155), (.018, -.006, .005), DARK),
                  box_g(n + '_rot', (.0135, .0135, .0135), (.007, .007, -.006)),
                  box_g(n + '_pip', (.0185, .0135, .0165), (.018, 0, -.001), DARK),
                  box_g(n + '_dip', (.009, .0135, .015), (-.001, 0, 0)),
                  rod(n + '_dip', (.010, 0, 0), (ex[0] + .011, ex[1], ex[2]), tip_r, TIP)]
        tip = th[:3]
        g += [box_g('th_cmc', (.0135, .014, .0135), (0, .007, -.006), DARK),
              box_g('th_axl', (.0135, .014, .0155), (0, .007, -.0085)),
              box_g('th_mcp', (.0135, .022, .0145), (0, .022, 0), DARK),
              box_g('th_ipl', (.0125, .0135, .013), (0, -.002, 0)),
              rod('th_ipl', tip * .45, tip * 1.12, tip_r, TIP)]
        for x in g:
            if x['type'] == 'box' and x['body'] != 'palm':
                x['size'] = x['size'] * [1, slim, slim]
                if x['body'][:2] != 'th':  # trim the palm side of the finger servos
                    x['size'] = x['size'] - [0, 0, lift / 2]
                    x['pos'] = x['pos'] + [0, 0, lift / 2]
        self.geoms = g

    @staticmethod
    def from_params(P):
        return Hand(tip_r=P['tip_r'], palm_t=P.get('palm_t', .0155), slim=P.get('slim', 1.0), lift=P.get('lift', 0.0))

    def frames(self, flange, q):
        F = {'palm': flange @ self.M}
        for name, par, p, rot, axis, i, sg in self.bodies:
            c, s = np.cos(sg * q[i]), np.sin(sg * q[i])
            x, y, z = axis
            K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            A = np.eye(4)
            A[:3, :3] = rot @ (np.eye(3) + s * K + (1 - c) * K @ K)
            A[:3, 3] = p
            F[name] = F[par] @ A
        return F


def arm_geoms():
    """shapes of the xArm7 covers (measured on the video), body = link index (0 = fixed base)"""
    def mod(b, z0, z1, r, col=WHITE, xy=(0, 0)):  # joint module: a drum on the joint axis
        return rod(b, (xy[0], xy[1], z0), (xy[0], xy[1], z1), r, col, 'cyl')

    def tube(b, pts, r):  # curved cover
        return [rod(b, p, q, r, WHITE) for p, q in zip(pts[:-1], pts[1:])]

    g = [box_g(0, (.075, .085, .004), (0, 0, .002), PLATE),
         mod(0, 0, .03, .066, SILVER), mod(0, .02, .15, .057, SILVER), mod(0, .15, .2, .06),
         mod(1, -.09, -.01, .06), *tube(1, [(0, 0, -.03), (0, 0, .0)], .062),
         mod(2, -.06, .075, .058), *tube(2, [(0, -.02, .065), (0, -.09, .08), (0, -.19, .075), (0, -.265, .035), (0, -.29, 0)], .043),
         mod(3, -.085, .035, .05), mod(3, -.04, -.018, .052, SILVER), *tube(3, [(0, 0, 0), (.0525, 0, 0)], .048),
         mod(4, -.035, .115, .052, WHITE, (.012, 0)), mod(4, .045, .068, .054, SILVER, (.012, 0)),
         *tube(4, [(.015, -.02, .085), (.05, -.1, .09), (.075, -.2, .06), (.0775, -.29, .012), (.0775, -.34, 0)], .04),
         mod(5, -.06, .06, .046), mod(5, -.005, .016, .047, SILVER),
         mod(6, -.072, .058, .046), *tube(6, [(0, 0, 0), (.065, .012, 0), (.076, .09, 0)], .042),
         mod(7, -.07, -.032, .044), mod(7, -.032, 0, .045, SILVER)]
    return g


# ---------------------------------------------------------------- robot log
class Motion:
    """recorded robot motion, linear in time between the samples"""

    def __init__(self, path):
        z = np.load(path)
        self.t = np.asarray(z['t'], float) - float(z['t'][0])
        self.joints = np.asarray(z['joints'], float)
        self.fingers = np.asarray(z['fingers'], float)

    def at(self, tau):
        tau = np.atleast_1d(tau)
        interp = lambda A: np.stack([np.interp(tau, self.t, A[:, i]) for i in range(A.shape[1])], 1)
        return interp(self.joints), interp(self.fingers)


# ---------------------------------------------------------------- box pose from a mask
UP = [[0, 1, 2], [1, 2, 0], [2, 0, 1]]  # axis order (x, y, vertical) for the 3 ways the box can rest


def box_corners(dims, pose, up, zt):
    d = np.array(dims)[UP[up]]
    x, y, yaw = pose
    L = np.array([(sx * d[0] / 2, sy * d[1] / 2, sz * d[2]) for sx in (-1, 1) for sy in (-1, 1) for sz in (0, 1)])
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([x + c * L[:, 0] - s * L[:, 1], y + s * L[:, 0] + c * L[:, 1], zt + L[:, 2]], 1)


def fit_box(mask, cam, dims, zt):
    """rest pose (x, y, yaw, up) of the box whose silhouette matches the mask"""
    cs = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    cont = max(cs, key=cv2.contourArea)[:, 0].astype(float)
    cont = cont[::max(1, len(cont) // 90)]

    def res(q, up):
        uv = cam.project(box_corners(dims, q, up, zt))
        P = uv[cv2.convexHull(uv.astype(np.float32), returnPoints=False)[:, 0]]
        A, AB = P, np.roll(P, -1, 0) - P
        t = np.clip(((cont[:, None] - A) * AB).sum(2) / ((AB ** 2).sum(1) + 1e-9), 0, 1)
        d1 = np.linalg.norm(cont[:, None] - (A + t[..., None] * AB), axis=2).min(1)
        S = np.concatenate([a + ab * np.linspace(0, 1, 6, endpoint=False)[:, None] for a, ab in zip(A, AB)])
        d2 = np.sqrt(((S[:, None] - cont[None]) ** 2).sum(2).min(1))
        return np.r_[np.pad(d1, (0, 190 - len(d1))), 0.7 * np.pad(d2, (0, 48 - len(d2)))[:48]]

    def back(uv, z):
        x, y = (uv - [cam.cx, cam.cy]) / cam.f
        d = cam.Rm.T @ [x, y, 1]
        return cam.C + (z - cam.C[2]) / d[2] * d

    ys, xs = np.nonzero(mask)
    best = None
    for up in range(3):
        p = back(np.array([xs.mean(), ys.mean()]), zt + dims[UP[up][2]] / 2)
        for yaw in np.arange(0, np.pi, np.pi / 6):
            s = least_squares(res, [p[0], p[1], yaw], args=(up,), loss='soft_l1', f_scale=2, max_nfev=7, x_scale=[.02, .02, .2])
            cost = s.cost * (1.0 if up == 0 else 1.25)  # the usual face wins ties
            if best is None or cost < best[0]:
                best = (cost, up, s.x)
    s = least_squares(res, best[2], args=(best[1],), loss='soft_l1', f_scale=2, max_nfev=50, x_scale=[.02, .02, .2])
    return s.x, best[1]
