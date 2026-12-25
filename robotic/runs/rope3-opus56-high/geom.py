"""Camera model, SO-100 kinematics and silhouette rasteriser (numpy + opencv only)."""
import json, os
import numpy as np, cv2
from scipy.spatial.transform import Rotation as R
HERE = os.path.dirname(os.path.abspath(__file__))
CAL = json.load(open(os.path.join(HERE, 'calib.json')))
W, H = 640, 480
TABLE = CAL['table']

class Camera:
    def __init__(s, f, k1, k2, Rc, t):
        s.f, s.k1, s.k2, s.R, s.t = f, k1, k2, Rc, t
        s.C = -Rc.T @ t
    def cam(s, X): return np.asarray(X) @ s.R.T + s.t
    def proj(s, X):
        Y = s.cam(X); z = np.maximum(Y[..., 2:], .02); q = Y[..., :2] / z
        r = np.minimum((q ** 2).sum(-1, keepdims=True), 1.6)
        return q * (1 + s.k1 * r + s.k2 * r * r) * s.f + [W / 2, H / 2]
    def rays(s, uv):
        d = (np.atleast_2d(uv).astype(float) - [W / 2, H / 2]) / s.f; u = d.copy()
        for _ in range(15):
            r = (u ** 2).sum(-1, keepdims=True); u = d / (1 + s.k1 * r + s.k2 * r * r)
        return np.c_[u, np.ones(len(u))] @ s.R
    def unproj(s, uv, z):
        r = s.rays(uv); return s.C + r * ((z - s.C[2]) / r[:, 2])[:, None]

_c = CAL['cam']
CAM = Camera(_c[0], _c[1], _c[2], R.from_rotvec(_c[3:6]).as_matrix(), np.array(_c[6:9]))

def paper_corners(z=None):
    x, y, a = CAL['paper']; c, s = np.cos(a), np.sin(a); P = np.array([[0, 0], [10.5, 0], [10.5, -8], [0, -8]]) * .0254
    return np.c_[x + c * P[:, 0] - s * P[:, 1], y + s * P[:, 0] + c * P[:, 1], np.full(4, TABLE if z is None else z)]

# ---- public SO-100 kinematics
_s = np.sqrt(.5)
LINK_POS = np.array([[0, -.0452, .0165], [0, .1025, .0306], [0, .11257, .028], [0, .0052, .1349], [0, -.0601, 0]])
LINK_QUAT = np.array([[_s, _s, 0, 0], [_s, _s, 0, 0], [_s, -_s, 0, 0], [_s, -_s, 0, 0], [_s, 0, _s, 0]])  # wxyz
LINK_AXIS = np.array([[0, 1, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0]], float)
JSIGN = np.array([-1, -1, 1, 1, 1.])
PIVOT = np.array([CAL['pivot'][0], CAL['pivot'][1], 0.])

def joint_angles(joints, gripper):
    """recorded motion -> 6 model angles (rad)"""
    a = np.radians(np.asarray(joints) * JSIGN + CAL['joff'])
    return np.c_[a, np.radians(CAL['g0'] + CAL['g1'] * np.asarray(gripper))]

def fk(q):
    """6 angles -> list of 7 4x4 frames: base, 5 links, moving jaw"""
    M = np.eye(4); out = [M]
    for i in range(5):
        A = np.eye(4); A[:3, :3] = R.from_quat(LINK_QUAT[i][[1, 2, 3, 0]]).as_matrix() @ R.from_rotvec(LINK_AXIS[i] * q[i]).as_matrix(); A[:3, 3] = LINK_POS[i]
        M = M @ A; out.append(M)
    A = np.eye(4); A[:3, :3] = np.diag([-1, 1, -1.]) @ R.from_rotvec([0, 0, q[5]]).as_matrix(); A[:3, 3] = PIVOT
    out.append(M @ A); return out

def jaw_sections():
    p = np.array(CAL['jaw']) * 1e-3
    def v(p, ys):
        return np.array([[[xi, y, zf], [xo, y, zf], [xi, y, zb], [xo, y, zb]] for (xi, xo, zf, zb), y in zip(p.reshape(3, 4), ys)])
    return v(p[:12], (-.045, -.08, p[24])), v(p[12:24], (-.015, -.05, p[25]))

# ---- rope description (metres, s = arc length from end A)
def rope_radius(s, G):
    """silhouette radius along the rope: plain rope, 4 knots, 2 frayed tufts"""
    r = np.full(np.shape(s), G['r'])
    for c, h, k in zip(G['knot_s'], G['knot_h'], G['knot_r']):
        u = np.clip(1 - ((s - c) / h) ** 2, 0, None); r = np.maximum(r, G['r'] + (k - G['r']) * np.sqrt(u))
    r = np.where(s < G['tuft'][0], np.maximum(r, G['tuft_r'][0]), r)
    r = np.where(s > G['L'] - G['tuft'][1], np.maximum(r, G['tuft_r'][1]), r)
    return r

def draw_tube(im, X, rad, cam=CAM, o=(0, 0), val=1):
    """silhouette of a tube with centre line X (n,3) and radii rad"""
    Y = cam.cam(X); ok = Y[:, 2] > .03; u = cam.proj(X) - o
    pr = np.maximum(rad * cam.f / np.maximum(Y[:, 2], .03) * (1 + cam.k1 * ((Y[:, :2] / np.maximum(Y[:, 2:], .03)) ** 2).sum(1).clip(0, 1)), .5)
    c = np.round(u * 8).astype(int); rr = np.round(pr * 8).astype(int)
    d = np.diff(u, axis=0); n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]
    for i in range(len(X)):
        if ok[i] and abs(c[i]).max() < 30000: cv2.circle(im, (int(c[i, 0]), int(c[i, 1])), int(rr[i]), val, -1, 8, 3)
        if i + 1 < len(X) and ok[i] and ok[i + 1]:
            q = np.array([u[i] + n[i] * pr[i], u[i + 1] + n[i] * pr[i + 1], u[i + 1] - n[i] * pr[i + 1], u[i] - n[i] * pr[i]])
            if abs(q).max() < 4000: cv2.fillConvexPoly(im, np.round(q * 8).astype(np.int32), val, 8, 3)

def hex_points(G):
    a = np.arange(6) * np.pi / 3; ro = G['bead_af'] / 2 / np.cos(np.pi / 6); h = G['bead_h'] / 2
    ring = np.stack([0 * a, np.cos(a), np.sin(a)], 1)      # axis = local x
    return np.concatenate([ring * ro + [h, 0, 0], ring * ro - [h, 0, 0]])

def draw_hull(im, P, cam=CAM, o=(0, 0), val=1):
    if (cam.cam(P)[:, 2] < .03).any(): return
    u = cv2.convexHull((cam.proj(P) - o).astype(np.float32)).reshape(-1, 2)
    if abs(u).max() < 4000: cv2.fillConvexPoly(im, np.round(u * 8).astype(np.int32), val, 8, 3)
