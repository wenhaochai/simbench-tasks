"""Scene constants and geometry: camera, table, hand model, racket. All fitted on dev/ (see NOTES.md)."""
import numpy as np, cv2
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Ro

# ---- camera (pinhole, fixed), in the robot frame: rotvec, position, focal length
CAM_X = np.array([0.094133, 0.106026, -0.079229, 0.356465, 0.037815, 1.472868, 607.927694])
TABLE_Z = 0.9864
BALL_R = 0.0295

def _base(p):
    f = np.array([np.cos(p), 0, -np.sin(p)]); r = np.array([0, -1., 0])
    return np.stack([r, np.cross(f, r), f])

CAM_R = Ro.from_rotvec(CAM_X[:3]).as_matrix() @ _base(0.9)   # world -> camera (x right, y down, z forward)
CAM_C = CAM_X[3:6]
CAM_F = CAM_X[6]
CAM_P = np.array([320., 240.])

def project(X):
    q = (np.asarray(X) - CAM_C) @ CAM_R.T
    return CAM_F * q[..., :2] / q[..., 2:] + CAM_P

def ray(uv):
    """unit direction(s) in the world of pixel(s) uv"""
    uv = np.asarray(uv, float)
    d = np.concatenate([(uv - CAM_P) / CAM_F, np.ones(uv.shape[:-1] + (1,))], -1) @ CAM_R
    return d / np.linalg.norm(d, axis=-1, keepdims=True)

def on_plane(uv, z):
    d = ray(uv)
    return CAM_C + d * ((z - CAM_C[2]) / d[..., 2:])

# ---- hand model, in the frame of the recorded wrist pose (z: along the open fingers, x: palm side)
KNUCKLE = np.array([-0.003, -0.041, 0.059])     # index finger of the right hand
A0, L1, L2 = 1.543, 0.0504, 0.052
THUMB_TIP = np.array([0.092, -0.048, 0.045]); THUMB_Q = np.array([1.17, 0.90])
THUMB_J = np.array([[-0.008, 0.002], [-0.006, 0.004], [-0.032, 0.007]])
THUMB_BASE = np.array([0.022, -0.035, 0.030])

def tilt_left(P, p):
    """fitted correction of the left-hand geometry: shear and turn of the knuckle line in the palm plane, offset"""
    P = np.array(P, float)
    P[:, 2] += p['lsh'] * (P[:, 1] - 0.01)
    c, s = np.cos(p['lrot']), np.sin(p['lrot'])
    mid = np.array([0.02, 0.01, 0.04])
    P = (P - mid) @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) + mid
    return P + [p['lx'], p['ly'], p['lz']]

def hand_segments(q, left, p):
    """[(start, end, radius)] x10 in the wrist frame; q: the 12 recorded finger angles"""
    my = np.array([1, -1 if left else 1, 1.]); S = []
    d = lambda a: np.array([np.cos(a), 0, np.sin(a)])
    for k in range(4):
        q1, q2 = q[4 + 2 * k], q[5 + 2 * k]
        base = KNUCKLE + [0, 0.020 * k, -[0, 0, 0.002, 0.008][k]]
        m = base + L1 * d(A0 - q1); t = m + L2 * d(A0 - q1 - q2)
        S.append((base * my, m * my, 0.0095 + p['pad'])); S.append((m * my, t * my, 0.0085 + p['pad']))
    tip = THUMB_TIP + THUMB_J @ (np.asarray(q[:2]) - THUMB_Q)
    tip = tip + (np.array([p['ltx'], -p['lty'], p['ltz']]) if left else np.array([p['tx'], p['ty'], p['tz']]))
    mid = THUMB_BASE + 0.55 * (tip - THUMB_BASE) + np.array([0.012, -0.012, -0.008])
    S.append((THUMB_BASE * my, mid * my, 0.012)); S.append((mid * my, tip * my, 0.009 + p['pad']))
    if left:
        S = [(*tilt_left(np.array([a, b]), p), r + p['lpad']) for a, b, r in S]
    else:
        o = np.array([p['rx'], p['ry'], p['rz']])
        S = [(a + o, b + o, r) for a, b, r in S]
    return S

# ---- racket, body frame: origin at the centre of the head, +x to the end of the handle
RIM_R = 0.119          # centre line of the rim
COLLAR, END = 0.205, 0.31

def fit_racket(img):
    """(x, y, yaw) of the racket lying on the table, from the first frame"""
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((h[..., 0] > 95) & (h[..., 0] < 115) & (h[..., 1] > 40) & (h[..., 2] > 110)).astype(np.uint8)
    d = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5).astype(np.float32)
    th = np.linspace(0, 2 * np.pi, 90)
    ring = np.c_[0.119 * np.cos(th), 0.119 * np.sin(th), 0 * th]
    neck = np.vstack([np.linspace([0.108 * np.cos(a), 0.108 * np.sin(a), 0], [0.2, 0.008 * np.sign(a), 0], 20) for a in (0.45, -0.45)])
    T = np.vstack([ring, neck])
    def cost(v):
        c, s = np.cos(v[2]), np.sin(v[2])
        uv = project(T @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [v[0], v[1], TABLE_Z + 0.011]).astype(np.float32)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < 639) & (uv[:, 1] >= 0) & (uv[:, 1] < 479)
        if not ok.any():
            return 40.
        val = cv2.remap(d, uv[None, :, 0], uv[None, :, 1], 1)[0]
        return np.minimum(val, 20)[ok].mean() + 20 * (~ok[:90]).mean()
    res = []
    for x0, y0 in ((0.69, 0.2), (0.66, 0.15), (0.72, 0.23)):
        for a in (1.45, 1.75):
            s = np.array([x0, y0, a])
            res.append(minimize(cost, s, method='Nelder-Mead', options={
                'initial_simplex': [s, s + [0.03, 0, 0], s + [0, 0.03, 0], s + [0, 0, 0.2]], 'xatol': 1e-4, 'maxiter': 400}))
    best = min(res, key=lambda r: r.fun)
    return best.x if best.fun < 6 else np.array([0.695, 0.204, 1.6])

def fit_ball(mask):
    c, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not c:
        return np.array([0.69, -0.07, TABLE_Z + BALL_R])
    (u, v), _ = cv2.minEnclosingCircle(cv2.convexHull(max(c, key=cv2.contourArea)))
    return on_plane([u, v], TABLE_Z + BALL_R)
