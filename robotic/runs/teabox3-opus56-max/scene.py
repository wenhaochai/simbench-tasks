"""Geometry of the scene: camera, Moss arm kinematics, tea box; first-frame pose fit; silhouettes.
World frame: robot base at the origin, z up, table top at z=0, metres.  Box frame: origin at the bottom front
centre of the box, x out of the front (towards the robot), y towards the far side, z up."""
import json, os
import numpy as np, cv2
D = np.pi / 180
HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(HERE, 'calib.json')))
Q, B, S_TIP, J_TIP = C['cam_arm'], C['box'], np.array(C['static_tip']), np.array(C['jaw_tip'])

def rx(a):
    c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c.item() if hasattr(c, 'item') else c]])
def ry(a):
    a = np.asarray(a, float); c, s, z = np.cos(a), np.sin(a), np.zeros_like(a); o = z + 1
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)
def rz(a):
    a = np.asarray(a, float); c, s, z = np.cos(a), np.sin(a), np.zeros_like(a); o = z + 1
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)

class Camera:
    """pin-hole camera with one radial term"""
    def __init__(s, R, c, f, k1=0., wh=(640, 480)):
        s.R, s.c, s.f, s.k1, s.wh = np.asarray(R, float), np.asarray(c, float), float(f), float(k1), wh
    @staticmethod
    def real():
        q = Q; Bm = np.array([[-1., 0, 0], [0, 0, -1.], [0, -1., 0]])
        return Camera(rx(q['pitch']) @ rz(q['roll']) @ Bm @ rz(q['yaw']), [q['cx'], q['cy'], q['cz']], q['f'], q['k1'])
    @staticmethod
    def look(eye, at, f, wh=(640, 480)):
        z = np.subtract(at, eye).astype(float); z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x)
        return Camera(np.stack([x, np.cross(z, x), z]), eye, f, 0., wh)
    def cam(s, X): return (np.asarray(X, float) - s.c) @ s.R.T
    def proj_cam(s, Y):
        z = np.maximum(Y[..., 2], 1e-3); u, v = Y[..., 0] / z, Y[..., 1] / z; d = 1 + s.k1 * np.minimum(u * u + v * v, 1.2)
        return np.stack([s.wh[0] / 2 + s.f * u * d, s.wh[1] / 2 + s.f * v * d], -1)
    def project(s, X): return s.proj_cam(s.cam(X))

# ---------------------------------------------------------------- robot
def interp_joints(t, J, G, tq):
    """recorded motion at the times tq; the video lags the joint log by a constant delay (fitted)"""
    from scipy.interpolate import PchipInterpolator
    tq = np.clip(np.asarray(tq) + Q['dt'], t[0], t[-1])
    if len(t) < 2: return np.repeat(J[:1], len(tq), 0), np.repeat(G[:1], len(tq))
    return PchipInterpolator(t, J, axis=0)(tq), PchipInterpolator(t, G)(tq)
def arm_frames(J, G):
    """poses (R (n,3,3), p (n,3)) of base, pan, upper arm, forearm, wrist, gripper body, jaw"""
    q = Q; n = len(J); L = [(np.repeat(np.eye(3)[None], n, 0), np.zeros((n, 3)))]
    Rp = rz(-J[:, 0] * D); p1 = np.repeat(np.array([[0, 0, q['h1']]]), n, 0) + Rp[:, :, 0] * q['a1']; L.append((Rp, p1))
    t1 = -(J[:, 1] - 90 + q['o1']) * D; t2 = t1 + (J[:, 2] + q['o2']) * D; t3 = t2 + (J[:, 3] + q['o3']) * D
    xe = q['L1'] * np.sin(t1); xw = xe + q['L2'] * np.sin(t2); xh = xw + .09 * np.sin(t3); g = 9.81    # the joints sag under the weight of the arm
    s1 = q['c1g'] * g * (.09 * xe * .5 + .09 * xe + .14 * xw + .2 * xh) * D; s2 = s1 + q['c2g'] * g * (.14 * (xw - xe) + .2 * (xh - xe)) * D; s3 = s2 + q['c3g'] * g * .2 * (xh - xw) * D
    R1 = Rp @ ry(t1 + s1); L.append((R1, p1)); p2 = p1 + R1[:, :, 2] * q['L1']
    R2 = Rp @ ry(t2 + s2); L.append((R2, p2)); p3 = p2 + R2[:, :, 2] * q['L2']
    R3 = Rp @ ry(t3 + s3); L.append((R3, p3)); p4 = p3 + R3[:, :, 0] * q['a3'] + R3[:, :, 1] * q['c3']
    R4 = R3 @ rz((J[:, 4] + q['o4']) * D); L.append((R4, p4))
    L.append((R4 @ ry(q['kg'] * G * D), p4 + R4[:, :, 0] * q['gx'] + R4[:, :, 2] * q['gz'])); return L

# ---------------------------------------------------------------- box
def box_R(th): return np.array([[-np.cos(th), np.sin(th), 0], [-np.sin(th), -np.cos(th), 0], [0, 0, 1.]])
def panel_outline(n=5):
    """outline of the door panel in (y, z above the hinge), round upper corners"""
    b = B; r = b['rc']; y0, y1, zt, zb = b['yn'], b['yf'], b['zt'] - b['hz'], b['zb'] - b['hz']; a = np.linspace(0, np.pi / 2, n)
    P = [(y0, zb)] + [(y0 + r - r * np.cos(t), zt - r + r * np.sin(t)) for t in a] + [(y1 - r + r * np.sin(t), zt - r + r * np.cos(t)) for t in a] + [(y1, zb)]
    return np.array(P)
def door_points(phi):
    """front and back outline of the door panel in the box frame at opening angle phi (rad)"""
    b = B; P = panel_outline(); R = ry(phi); h = np.array([b['hx'], 0, b['hz']])
    f = np.c_[np.full(len(P), b['fx'] - b['hx']), P]; k = f - np.array([b['tk'], 0, 0]); return f @ R.T + h, k @ R.T + h

def subdiv(P, k=6):
    P = np.asarray(P, float); N = np.roll(P, -1, 0); a = np.linspace(0, 1, k, endpoint=False)[None, :, None]
    return (P[:, None] * (1 - a) + N[:, None] * a).reshape(-1, 3)
SH = 4
def fill(img, cam, P, val, k=6):
    """draw a planar polygon (world points)"""
    Y = cam.cam(subdiv(P, k))
    if (Y[:, 2] < .02).any():
        Y = Y[Y[:, 2] >= .02]
        if len(Y) < 3: return
    cv2.fillPoly(img, [np.round((np.clip(cam.proj_cam(Y), -2000, 3000)) * 2 ** SH).astype(np.int32)], val, cv2.LINE_8, SH)
def hull_fill(img, cam, P, val):
    Y = cam.cam(P); Y = Y[Y[:, 2] > .02]
    if len(Y) < 3: return
    h = cv2.convexHull(np.clip(cam.proj_cam(Y), -2000, 3000).astype(np.float32)); cv2.fillPoly(img, [np.round(h * 2 ** SH).astype(np.int32)], val, cv2.LINE_8, SH)
def clip_front(P, eps=-6e-4):
    """part of a polygon (box frame) in front of the box front; what is behind is hidden by the frame of the box"""
    P = np.asarray(P, float); out = []; n = len(P)
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]; ia, ib = a[0] >= eps, b[0] >= eps
        if ia: out.append(a)
        if ia != ib: out.append(a + (b - a) * (eps - a[0]) / (b[0] - a[0]))
    return np.array(out)
def panel_mask(cam, R, p, phi, shape=(480, 640)):
    """silhouette of the door panel (a thin prism) without the robot and the strap"""
    m = np.zeros(shape, np.uint8); f, k = door_points(phi); n = len(f)
    faces = [f, k] + [np.array([f[i], f[(i + 1) % n], k[(i + 1) % n], k[i]]) for i in range(n)]
    for F in faces:
        F = clip_front(F)
        if len(F) >= 3: fill(m, cam, F @ R.T + p, 1, 6 if len(F) > 5 else 3)
    return m

# ---------------------------------------------------------------- gripper solids (fitted to the silhouettes)
def _rect(cx, cy, hx, hy, z): return np.array([[cx - hx, cy - hy, z], [cx + hx, cy - hy, z], [cx + hx, cy + hy, z], [cx - hx, cy + hy, z]])
def _octa(cx, cy, hx, hy, z): a = np.arange(8) * np.pi / 4; return np.c_[cx + hx * np.cos(a) * 1.08, cy + hy * np.sin(a) * 1.08, np.full(8, z)]
def gripper_pieces():
    """convex pieces of the gripper: (link, points); link 5 = gripper body with the fixed finger, 6 = jaw"""
    v = np.array(C['gripper_shape'])
    def fing(p):
        a, b = _octa(p[0], p[1], p[3] * .45, p[4] * .45, p[2]), _octa(p[0], p[1], p[3], p[4], p[2] - .008); m = _octa(p[5], p[6], p[8], p[9], p[7]); return [np.r_[a, b, m], np.r_[m, _rect(p[10], p[6], p[12], p[13], p[11])]]
    box = lambda q: np.r_[_rect(q[0], q[1], abs(q[2]), abs(q[3]), q[4]), _rect(q[0], q[1], abs(q[2]), abs(q[3]), q[5])]
    return [(5, P) for P in fing(v[:14])] + [(6, P) for P in fing(v[14:28])] + [(5, box(v[28:34])), (6, box(v[34:40])), (5, box(v[40:46]))]
GRIP = gripper_pieces()
_bx = lambda lo, hi: np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
ARM_BOXES = [(1, _bx((-.0125, -.022, -.05), (.0125, .0225, .0125))), (2, _bx((-.0125, -.022, -.0125), (.0125, .0225, Q['L1'] + .0125))), (3, _bx((-.0125, -.022, -.0125), (.0125, .0225, Q['L2'] + .0125))), (4, _bx((-.045, -.022, -.0125), (.0125, .0225, .0125))), (5, _bx((-.016, -.016, -.03), (.016, .016, 0)))]
def strap_pts(o, f):
    l, w = o['strap_len'], o['strap_w']; th = [(.0015, .004), (.004, .0055), (.005, .002)]; P = []
    for (p, R), (a, b) in zip(o['strap'][f], th): P.append(np.array([[0, -w, -a], [0, w, -a], [0, w, a], [0, -w, a], [l, -w, -b], [l, w, -b], [l, w, b], [l, -w, b]]) @ R.T + p)
    return P
def door_mask(cam, o, f, L, shape=(480, 640)):
    """visible part of the door panel in frame f of a run o; L = arm poses at the frames"""
    m = panel_mask(cam, o['R'][f], o['p'][f], o['phi'][f], shape)
    for P in strap_pts(o, f): hull_fill(m, cam, P, 0)
    for l, P in GRIP + ARM_BOXES: hull_fill(m, cam, P @ L[l][0][f].T + L[l][1][f], 0)
    return m > 0

# ---------------------------------------------------------------- start pose of the box from the first frame
def blue_corners(im, cut=.42):
    """corners TN TF BF BN of the blue lower door by line fits to its colour edges"""
    hs = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); m = ((hs[..., 0] > 84) & (hs[..., 0] < 106) & (hs[..., 1] > 110) & (hs[..., 2] > 90)).astype(np.uint8); m[385:] = 0
    n, l, s, _ = cv2.connectedComponentsWithStats(m); m = cv2.morphologyEx((l == 1 + s[1:, 4].argmax()).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); ys, xs = np.nonzero(m); x0, x1 = np.percentile(xs, [1, 99])
    b = cv2.GaussianBlur(im[..., 0].astype(float) - im[..., 2].astype(float), (0, 0), .7); E = dict(T=[], B=[], L=[], R=[])
    def sub(line, i, sg):
        r = np.arange(max(i - 5, 0), min(i + 6, len(line))); g = np.gradient(line[r]) * sg; j = int(g.argmax()); a = slice(max(j - 1, 0), j + 2); w = np.clip(g[a], 0, None); return (r[a] * w).sum() / max(w.sum(), 1e-6)
    e0 = int(min(6, max(2, .15 * (x1 - x0))))                        # smaller margins when the door is seen nearly edge-on
    for x in range(int(x0) + e0, int(x1) - e0 + 1):
        c = np.nonzero(m[:, x])[0]
        if len(c): E['T'] += [(x, sub(b[:, x], c[0], 1))] * int(x < x0 + cut * (x1 - x0)); E['B'].append((x, sub(b[:, x], c[-1], -1)))
    for y in range(int(np.percentile(ys, 12)), int(np.percentile(ys, 80))):
        c = np.nonzero(m[y])[0]
        if len(c): E['L'].append((y, sub(b[y], c[0], 1))); E['R'].append((y, sub(b[y], c[-1], -1)))
    fit = {}; bad = 0
    for k, p in E.items():
        p = np.array(p); ok = np.ones(len(p), bool)
        for _ in range(6): c = np.polyfit(p[ok, 0], p[ok, 1], 1); r = np.abs(np.polyval(c, p[:, 0]) - p[:, 1]); ok = r < max(1., 2 * np.median(r[ok]))
        fit[k] = c; bad = max(bad, np.median(r[ok]))
    X = lambda h, v: ((v[0] * h[1] + v[1]) / (1 - h[0] * v[0]), (h[0] * v[1] + h[1]) / (1 - h[0] * v[0]))
    return np.array([X(fit['T'], fit['L']), X(fit['T'], fit['R']), X(fit['B'], fit['R']), X(fit['B'], fit['L'])]), bad
def fit_pose(first, mask):
    """box position and yaw on the table: the outline of the door mask and the corners of the blue door"""
    from scipy.optimize import least_squares
    b = B; cam = Camera.real(); w, h, z0 = b['w'], b['h'], b['z0']; K = np.array([[0, -w / 2, z0 + h], [0, w / 2, z0 + h], [0, w / 2, z0], [0, -w / 2, z0]]); m = (mask > 127).astype(np.uint8)
    sd = (cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)).astype(np.float32); a = np.linspace(.06, .94, 24); y0, y1, zb, zt = b['yn'], b['yf'], b['zb'], b['zt']
    near = np.c_[y0 + 0 * a, zb + (zt - zb) * a]; far = np.c_[y1 + 0 * a, zb + (zt - zb) * a * .85]; bot = np.c_[y0 + (y1 - y0) * a, zb + 0 * a]; top = np.c_[y0 + (y1 - y0) * a[:9], zt + 0 * a[:9]]; E = np.concatenate([near, far, bot, top]); E = np.c_[np.zeros(len(E)), E]
    try:
        q, bad = blue_corners(first)
        if bad > 1.2: print('blue door edges unclear, mask only'); q = None
    except Exception as e: print('blue door not usable, mask only:', e); q = None
    def res(s):
        R = box_R(s[2]); p = np.array([s[0], s[1], 0]); uv = cam.project(E @ R.T + p).astype(np.float32)[None]; d = cv2.remap(sd, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
        r = [np.clip(d - .5, -80, 80) / np.sqrt(len(E)) * 2]
        if q is not None: r.append(((cam.project(K @ R.T + p) - q) * np.array([[1], [.5], [.8], [1]])).ravel() / np.sqrt(8) * 1.5)
        return np.concatenate(r)
    g = np.array(C['pose_guess']); best = None                      # coarse search around the usual place, then refinement
    grid = np.array([g + [dx, dy, da] for dx in np.arange(-.08, .081, .02) for dy in np.arange(-.08, .081, .02) for da in (-.3, -.15, 0, .15, .3)]); c = np.array([np.sum(np.abs(res(x))) for x in grid])
    for x in grid[np.argsort(c)[:2]]:
        s = least_squares(res, x, x_scale=[.01, .01, .05], loss='soft_l1', max_nfev=40)
        if best is None or s.cost < best.cost - 1e-9: best = s
    return best.x, best.cost
