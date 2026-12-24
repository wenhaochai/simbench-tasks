"""Geometry, camera and the software z-buffer (numpy/OpenCV only, no GPU).

Frames
  world   : robot base frame of robot.npz, unit 0.1 m
  counter : origin on the counter top, z = counter normal (up), metres. All physics runs here.
  tool    : origin at the closed finger tips, x = front/back, y = finger opening direction, z = approach
  pot     : origin at the centre of the pot bottom, z up, handles along +-x
All constants in scene.json were fitted once to the three example videos (see NOTES.md).
"""
import json, os
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
SC = json.load(open(os.path.join(HERE, 'scene.json')))
W_O = np.array(SC['world_origin']); W_R = np.array(SC['world_R'])
CAM_F = SC['cam_f']; CAM_C = np.array(SC['cam_c']); CAM_R = np.array(SC['cam_R']); CAM_T = np.array(SC['cam_t'])
STOVE = np.array(SC['stove']); SINK = np.array(SC['sink'])      # x0 x1 y0 y1
Y_BACK, Y_FRONT = SC['back'], SC['front']
STOVE_H = 0.002

# pot profile, metres
POT = dict(H=.0576, r0=.0505, foot=0.0495, r1=.0560, z1=.008, r2=.0572, rr=.0602, rt=.0590, zb0=.0140, zb1=.002,
           hl=0.01451, hw=0.02049, hz0=.0118, hz1=0.002117, wall=.0032)
# finger tips (tool origin) relative to the recorded position, robot frame, unit 0.1 m
TIP_OFF = np.array([.303, .7545, -1.3216])


def world2counter(p):
    return (np.asarray(p) - W_O) @ W_R * 0.1


# The videos fix the gripper's distance from the camera only to 1-3 cm. The remainder (metres, along the camera ray, linear in x)
# was fitted so that the simulated fingers meet the pot where the real ones do: D0, D1 (per metre), then a side offset, a height offset and a yaw.
TOOL = dict(D0=0.01828, D1=0.04217, OX=-0.001829, OZ=0.0008685, YAW=-0.02232, SX=.0105, SZ=.0050)


def tool_point(p):
    """recorded gripper position -> closed finger tips in the counter frame"""
    c = world2counter(np.asarray(p) + TIP_OFF); cam = -CAM_R.T @ CAM_T; ray = c - cam
    d = TOOL['D0'] + TOOL['D1'] * np.clip(c[..., :1], -.2, .3)
    e = np.maximum(c[..., :1] + .08, 0)                       # calibration error that grows towards the sink (seen on the gripper housing)
    return c - ray / ray[..., 1:2] * d + np.array([TOOL['OX'], 0, TOOL['OZ']]) + e * np.array([TOOL['SX'], 0, -TOOL['SZ']])


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def project(X, R=CAM_R, T=CAM_T, f=CAM_F, c=CAM_C):
    Xc = X @ R.T + T
    return f * Xc[:, :2] / Xc[:, 2:3] + c, Xc[:, 2]


# ---------------------------------------------------------------- pot silhouette (fast, for the start pose)
_a = np.linspace(0, 2 * np.pi, 33)[:-1]
_circ = np.stack([np.cos(_a), np.sin(_a), 0 * _a], 1)


def pot_hulls(s=POT):
    H = s['H']; z = lambda h: np.array([0, 0, h])
    A = np.vstack([_circ * s['r0'], _circ * s['r1'] + z(s['z1']), _circ * s['r2'] + z(H - s['zb0'])])
    B = np.vstack([_circ * s['rr'] + z(H - s['zb0']), _circ * s['rr'] + z(H - s['zb1']), _circ * s['rt'] + z(H)])
    hs = [np.array([(g * (s['rr'] + dx), y, q) for dx, w in ((-.012, 1), (s['hl'] * .6, 1), (s['hl'], .7))
                    for y in (-s['hw'] * w, s['hw'] * w) for q in (H - s['hz0'], H - s['hz1'])]) for g in (1, -1)]
    return [A, B] + hs


def silhouette(R, c, Q=4, hulls=pot_hulls()):
    m = np.zeros((224 * Q, 224 * Q), np.uint8)
    for q in hulls:
        u = project(q @ R.T + c)[0]
        cv2.fillConvexPoly(m, cv2.convexHull((((u + .5) * Q - .5) * 16).round().astype(np.int32)), 1, shift=4)
    return m


def on_stove(x, y):
    r = POT['r0']
    return STOVE[0] - r < x < STOVE[1] + r and STOVE[2] - r < y < STOVE[3] + r


# ---------------------------------------------------------------- meshes
def revolve(prof, n=48, color=None):
    """prof: list of (r, z); returns vertices, faces"""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); V = []; F = []
    for r, z in prof:
        V.append(np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], 1))
    for k in range(len(prof) - 1):
        for i in range(n):
            j = (i + 1) % n; p, q, r_, s = k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i
            F += [(p, q, r_), (p, r_, s)]
    return np.vstack(V), np.array(F)


def hull_mesh(P):
    from scipy.spatial import ConvexHull
    P = np.asarray(P, float); h = ConvexHull(P); c = P[h.vertices].mean(0); F = []
    for s, e in zip(h.simplices, h.equations):
        n = np.cross(P[s[1]] - P[s[0]], P[s[2]] - P[s[0]])
        F.append(s if n @ e[:3] > 0 else s[::-1])
    return P, np.array(F)


def box_mesh(lo, hi):
    lo, hi = np.array(lo, float), np.array(hi, float)
    return hull_mesh([(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


BLUE, TAN, INNER, BLACK, WHITE, SILVER, PAD = range(7)


def pot_mesh(n=48, s=POT):
    """list of (vertices, faces, material) in the pot frame"""
    H, w = s['H'], s['wall']
    out = [(*revolve([(0, .0), (s['r0'], 0), (s['r1'], s['z1']), (s['r2'], H - s['zb0'])], n), BLUE),
           (*revolve([(s['r2'], H - s['zb0']), (s['rr'], H - s['zb0']), (s['rr'], H - s['zb1'])], n), TAN),
           (*revolve([(s['rr'], H - s['zb1']), (s['rt'], H), (s['rt'] - .8 * w, H), (s['r2'] - w, H - s['zb0']), (s['r1'] - w, s['z1'] + .003), (s['r0'] - w, .003), (0, .003)], n), INNER)]
    for g in (1, -1):
        P = [(g * (s['rr'] + dx), y, q) for dx, k in ((-.0028, 1), (s['hl'] * .6, 1), (s['hl'], .7))
             for y in (-s['hw'] * k, s['hw'] * k) for q in (H - s['hz0'], H - s['hz1'])]
        out.append((*hull_mesh(P), TAN))
    return out


# ---------------------------------------------------------------- gripper (xArm parallel gripper)
def half_gap(opening):
    """opening of robot.npz (1 = 100 pulses) -> half the free width between the pads, metres (linkage of the xArm gripper)"""
    th = (850. - np.clip(np.asarray(opening, float) * 100., 0, 850)) / 1000.
    f = lambda t: .035 + .035465 * np.cos(t) - .042039 * np.sin(t)
    return 1.06 * (f(th) - f(.85))      # 1.06: seen in the videos


# finger boxes in the tool frame for the +y finger; y measured from the pad plane (min corner, max corner)
FINGER = [((-0.01422, 0., -.070), (0.01247, 0.004362, -.0025)), ((-.0085, .0002, -.070), (.0085, .0085, -.034))]     # thin plate with the pad, thicker neck above it
TIP_R, TIP_Z = 0.001287, 0.0009732   # rounded end: radius, lowest point


# ---------------------------------------------------------------- z-buffer
class ZBuf:
    def __init__(self, S=224, ss=2, R=CAM_R, T=CAM_T, f=CAM_F, c=CAM_C):
        self.n = S * ss; self.ss = ss; self.R, self.T, self.f, self.c = R, T, f * ss, (np.asarray(c) + .5) * ss - .5
        self.z = np.full((self.n, self.n), np.inf); self.id = np.full((self.n, self.n), -1, np.int32)
        self.nrm = np.zeros((self.n, self.n, 3), np.float32)

    def draw(self, V, F, ident):
        """V in counter frame"""
        Xc = V @ self.R.T + self.T; Z = Xc[:, 2]
        if (Z < .05).any():
            keep = (Z[F] > .05).all(1); F = F[keep]
        if not len(F): return
        U = self.f * Xc[:, :2] / np.maximum(Z, .05)[:, None] + self.c; iz = 1. / np.maximum(Z, .05); n = self.n
        N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        T = U[F]; lo = np.ceil(T.min(1)).astype(int); hi = np.floor(T.max(1)).astype(int)
        ar = (T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 1, 1] - T[:, 0, 1]) * (T[:, 2, 0] - T[:, 0, 0])
        ok = np.nonzero((hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < n) & (lo[:, 1] < n) & (np.abs(ar) > 1e-9) & (hi >= lo).all(1))[0]
        IZ = iz[F]
        for k in ok:
            x0, y0 = max(lo[k, 0], 0), max(lo[k, 1], 0); x1, y1 = min(hi[k, 0], n - 1), min(hi[k, 1], n - 1)
            if x1 < x0 or y1 < y0: continue
            a, b, c = T[k]; X = np.arange(x0, x1 + 1)[None, :]; Y = np.arange(y0, y1 + 1)[:, None]
            w1 = ((X - a[0]) * (c[1] - a[1]) - (Y - a[1]) * (c[0] - a[0])) / ar[k]
            w2 = ((b[0] - a[0]) * (Y - a[1]) - (b[1] - a[1]) * (X - a[0])) / ar[k]
            w0 = 1 - w1 - w2
            z = 1. / np.maximum(w0 * IZ[k, 0] + w1 * IZ[k, 1] + w2 * IZ[k, 2], 1e-9)
            s = np.s_[y0:y1 + 1, x0:x1 + 1]; m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (z < self.z[s])
            if m.any():
                self.z[s][m] = z[m]; self.id[s][m] = ident; self.nrm[s][m] = N[k]


_pix = {}


def counter_depth(S, ss, R=CAM_R, T=CAM_T, f=CAM_F, c=CAM_C):
    """depth of the counter top (with the sink opening left out) along every pixel ray"""
    key = (S, ss)
    if key not in _pix:
        n = S * ss; u = (np.arange(n) + .5) / ss - .5; X, Y = np.meshgrid(u, u)
        d = np.stack([(X - c[0]) / f, (Y - c[1]) / f, np.ones_like(X)], -1); dw = d @ R; cam = -R.T @ T
        lam = -cam[2] / np.where(dw[..., 2] < -1e-6, dw[..., 2], np.nan); P = cam + lam[..., None] * dw
        inside = (P[..., 1] > Y_FRONT) & (P[..., 1] < Y_BACK)
        z = np.where(inside & ~sink_open(P[..., 0], P[..., 1]), lam, np.inf); z[~np.isfinite(z)] = np.inf
        # cabinet front below the counter edge
        lam2 = (Y_FRONT - cam[1]) / np.maximum(dw[..., 1], 1e-6); P2 = cam + lam2[..., None] * dw
        z = np.where((P2[..., 2] < 0), np.minimum(z, lam2), z)
        _pix[key] = z
    return _pix[key]


SINK_RC = .032  # corner radius of the opening


def sink_open(x, y, r=SINK_RC):
    cx, cy = (SINK[0] + SINK[1]) / 2, (SINK[2] + SINK[3]) / 2; hx, hy = (SINK[1] - SINK[0]) / 2 - r, (SINK[3] - SINK[2]) / 2 - r
    qx, qy = np.abs(x - cx) - hx, np.abs(y - cy) - hy
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) < r
