"""Scene model: calibrated camera, block and gripper geometry, MuJoCo physics, z-buffer rasteriser.
Lengths are robot units (about 0.1 m), time in seconds."""
import numpy as np, mujoco, cv2
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize

# pinhole camera fitted to the gripper screws tracked in the three dev videos (median error 0.4 px)
CAM_R = R.from_rotvec([2.04264431, 0.02641287, -0.01777407]).as_matrix()
CAM_t = np.array([-4.23995918, 0.08085718, 11.45747975])
FOCAL = 424.51
CENTRE = -CAM_R.T @ CAM_t

# fitted parameters (see NOTES.md)
PAR = dict(
    zc=0.147,         # height of the block centre at rest
    r=0.206, h=0.460,   # hexagonal prism: circumradius and height
    tip=-0.047,       # finger tip height relative to the gripper position
    plen=0.504,       # finger length
    py=0.228,         # half depth of a finger pad
    pyo=-0.024,       # finger offset in depth
    pxo=-0.041,       # finger offset sideways
    pt=0.075,         # finger thickness
    squeeze=0.028,     # the finger servo aims this far inside the recorded opening (per finger)
    force=6.35,       # force limit of a finger, in block weights
    mu_table=0.39, mu_finger=1.07, tors=0.018,
    lag=-0.061,      # video time minus robot time, s
    dx=0.053, dy=-0.026,  # shift of the gripper relative to the camera calibration
    ts=0.002,        # physics time step, s
)

def project(X):
    Xc = X @ CAM_R.T + CAM_t
    return FOCAL * Xc[..., :2] / Xc[..., 2:] + 112, Xc[..., 2]

# ---------------- geometry ----------------
def prism(r, h, n=6):
    a = np.arange(n) * 2 * np.pi / n
    ring = np.c_[r * np.cos(a), r * np.sin(a)]
    V = np.r_[np.c_[ring, np.full(n, -h / 2)], np.c_[ring, np.full(n, h / 2)]]
    F = []
    for i in range(n):
        j = (i + 1) % n
        F.append([i, j, j + n, i + n])
    F.append(list(range(n - 1, -1, -1)))
    F.append(list(range(n, 2 * n)))
    return V, F

def box(lo, hi):
    V = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])], float)
    F = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
    return V, F

def finger_boxes(P, side, gap):
    """Finger pad in gripper coordinates. side = -1 or +1; gap = distance between the inner faces."""
    x0, x1 = side * gap / 2, side * (gap / 2 + P['pt'])
    y, o = P['py'], P['pyo']
    return box((min(x0, x1) + P['pxo'], o - y, P['tip']), (max(x0, x1) + P['pxo'], o + y, P['tip'] + P['plen']))

# gripper body parts that can touch the block: (low corner, high corner)
BODY = [((-0.50, -0.07, 0.62), (0.52, 0.42, 1.66)),   # white housing
        ((-0.46, -0.04, 0.44), (0.50, 0.30, 0.62))]   # black finger carriage

# ---------------- robot motion ----------------
class Motion:
    def __init__(self, t, state, P):
        self.t = np.asarray(t, float) + P['lag']
        self.pos = state[:, :3].astype(float) + [P['dx'], P['dy'], 0]
        # orientation: roll, pitch, yaw in units of 100 degrees; used relative to the first frame,
        # which is the pose the camera and gripper shape were calibrated in
        rot = R.from_euler('xyz', state[:, 3:6] * 100.0, degrees=True)
        rel = rot * rot[0].inv()
        q = rel.as_quat()
        for i in range(1, len(q)):
            if q[i] @ q[i - 1] < 0: q[i] = -q[i]
        self.q = q
        # angular velocity of each interval, expressed in the gripper frame (as MuJoCo wants it)
        self.w = np.array([(R.from_quat(q[i]).inv() * R.from_quat(q[i + 1])).as_rotvec() / max(self.t[i + 1] - self.t[i], 1e-6)
                           for i in range(len(q) - 1)])
        self.gap = np.clip(state[:, 6] * 0.1, 0.0, 0.85)

    def at(self, t):
        T = self.t
        i = int(np.clip(np.searchsorted(T, t, side='right') - 1, 0, len(T) - 2))
        dt = T[i + 1] - T[i]
        a = np.clip((t - T[i]) / dt, 0, 1)
        inside = T[i] <= t < T[i + 1]
        p = (1 - a) * self.pos[i] + a * self.pos[i + 1]
        v = (self.pos[i + 1] - self.pos[i]) / dt if inside else np.zeros(3)
        q = (1 - a) * self.q[i] + a * self.q[i + 1]
        q /= np.linalg.norm(q)
        w = self.w[i] if inside else np.zeros(3)
        g = (1 - a) * self.gap[i] + a * self.gap[i + 1]
        return p, v, q, w, g

# ---------------- physics ----------------
MASS = 0.05
def build(P):
    V, _ = prism(P['r'], P['h'])
    verts = ' '.join(f'{v:.5f}' for v in V.ravel())
    zt = P['zc'] - P['h'] / 2
    rob = 'contype="1" conaffinity="0"'
    fric = f'friction="{P["mu_finger"]} {P["tors"]} 0.001" priority="2" condim="4" solref="0.004 1" solimp="0.95 0.99 0.01"'
    def geom(lo, hi, extra):
        lo, hi = np.array(lo), np.array(hi)
        c, s = (lo + hi) / 2, (hi - lo) / 2
        return f'<geom type="box" pos="{c[0]} {c[1]} {c[2]}" size="{s[0]} {s[1]} {s[2]}" {rob} {extra}/>'
    fingers, act = '', ''
    for n, side in (('l', -1), ('r', 1)):
        Vb, _ = finger_boxes(P, side, 0.0)
        fingers += (f'<body name="f{n}" gravcomp="1"><joint name="j{n}" type="slide" axis="{side} 0 0" damping="0"/>'
                    f'<inertial pos="0 0 0.2" mass="{MASS}" diaginertia="0.001 0.001 0.001"/>'
                    + geom(Vb.min(0), Vb.max(0), fric) + '</body>')
        W = MASS * 98.1
        act += (f'<position joint="j{n}" kp="{400 * W:.3f}" kv="{9 * W:.3f}" '
                f'forcerange="{-P["force"] * W:.3f} {P["force"] * W:.3f}"/>')
    body = ''.join(geom(lo, hi, fric) for lo, hi in BODY)
    xml = f'''<mujoco><option timestep="{P.get("ts",0.002)}" gravity="0 0 -98.1" cone="elliptic" impratio="10" noslip_iterations="4" integrator="implicitfast"/>
    <asset><mesh name="hex" vertex="{verts}"/></asset>
    <worldbody>
      <geom name="table" type="plane" pos="0 0 {zt}" size="30 30 1" contype="2" conaffinity="0" friction="{P['mu_table']} 0.01 0.001" priority="1" condim="4" solref="0.004 1"/>
      <body name="block"><freejoint name="bj"/><geom type="mesh" mesh="hex" mass="{MASS}" contype="4" conaffinity="3" friction="0.5 0.01 0.001" condim="4"/></body>
      <body name="base" gravcomp="1"><freejoint name="gj"/><inertial pos="0 0 0.8" mass="100" diaginertia="50 50 50"/>{body}{fingers}</body>
    </worldbody><actuator>{act}</actuator></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)

def simulate(t, state, start, P=PAR):
    """start = (x, y, yaw) of the block on the table. Returns per frame: block pos, block rotation matrix,
    gripper pos, gripper rotation matrix, finger gap."""
    m = build(P); d = mujoco.MjData(m)
    mot = Motion(t, state, P)
    p, _, q, _, g = mot.at(t[0])
    d.qpos[:7] = [start[0], start[1], P['zc'], np.cos(start[2] / 2), 0, 0, np.sin(start[2] / 2)]
    d.qpos[7:10] = p; d.qpos[10:14] = q[[3, 0, 1, 2]]
    d.qpos[14:16] = g / 2
    dt = m.opt.timestep
    out = []
    now = float(t[0])
    for tk in t:
        while now < tk - 1e-9:
            p, v, q, w, g = mot.at(now)
            d.qpos[7:10] = p; d.qpos[10:14] = q[[3, 0, 1, 2]]
            d.qvel[6:9] = v; d.qvel[9:12] = w
            d.ctrl[:] = max(g / 2 - P['squeeze'], 0.0)
            mujoco.mj_step(m, d)
            now += dt
        p, _, q, _, g = mot.at(tk)
        Rb = np.zeros(9); mujoco.mju_quat2Mat(Rb, d.qpos[3:7])
        gap = float(d.qpos[14] + d.qpos[15]) if len(out) else g
        out.append((d.qpos[:3].copy(), Rb.reshape(3, 3).copy(), p, R.from_quat(q).as_matrix(), gap))
    return out

# ---------------- rasteriser ----------------
def raster(zbuf, ids, pts, depth, ident):
    """Fill a convex polygon into a z-buffer of inverse depth. pts in buffer pixels."""
    iz = 1.0 / depth
    H, W = zbuf.shape
    for k in range(1, len(pts) - 1):
        a, b, c = pts[0], pts[k], pts[k + 1]
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area) < 1e-9: continue
        x0 = max(int(min(a[0], b[0], c[0])), 0); x1 = min(int(max(a[0], b[0], c[0])) + 2, W)
        y0 = max(int(min(a[1], b[1], c[1])), 0); y1 = min(int(max(a[1], b[1], c[1])) + 2, H)
        if x1 <= x0 or y1 <= y0: continue
        X = np.arange(x0, x1)[None, :]; Y = np.arange(y0, y1)[:, None]
        w1 = ((X - a[0]) * (c[1] - a[1]) - (Y - a[1]) * (c[0] - a[0])) / area
        w2 = ((b[0] - a[0]) * (Y - a[1]) - (b[1] - a[1]) * (X - a[0])) / area
        inside = (w1 >= -1e-6) & (w2 >= -1e-6) & (w1 + w2 <= 1 + 1e-6)
        z = iz[0] + w1 * (iz[k] - iz[0]) + w2 * (iz[k + 1] - iz[0])
        sub = zbuf[y0:y1, x0:x1]
        hit = inside & (z > sub)
        sub[hit] = z[hit]
        ids[y0:y1, x0:x1][hit] = ident

def block_mask(frame, P, S=3):
    pos, Rb, gp, gR, gap = frame
    zbuf = np.zeros((224 * S, 224 * S)); ids = np.zeros((224 * S, 224 * S), np.uint8)
    V, F = prism(P['r'], P['h'])
    parts = [(V @ Rb.T + pos, F, 1)]
    robot = [finger_boxes(P, -1, gap), finger_boxes(P, 1, gap)] + [box(lo, hi) for lo, hi in BODY]
    parts += [(v @ gR.T + gp, f, 2) for v, f in robot]
    for Vw, Fs, ident in parts:
        uv, z = project(Vw)
        if (z < 0.1).any(): continue
        uv = uv * S + (S - 1) / 2
        for f in Fs: raster(zbuf, ids, uv[f], z[f], ident)
    return (ids == 1).reshape(224, S, 224, S).mean((1, 3)) >= 0.5

# ---------------- start state from the first frame ----------------
def fit_start(mask, P=PAR):
    """(x, y, yaw) of the block, standing on the table, that best covers the first-frame mask."""
    ys, xs = np.nonzero(mask)
    ray = CAM_R.T @ np.r_[(np.array([xs.mean(), ys.mean()]) - 112) / FOCAL, 1]
    X = CENTRE + ray * (P['zc'] - CENTRE[2]) / ray[2]
    V, _ = prism(P['r'], P['h'])
    S = 4
    target = np.repeat(np.repeat(mask.astype(np.float32), S, 0), S, 1)
    def loss(x):
        W = V @ R.from_euler('z', x[2]).as_matrix().T + [x[0], x[1], P['zc']]
        uv, _ = project(W)
        hull = cv2.convexHull(((uv * S + (S - 1) / 2) * 16).astype(np.int32))
        img = np.zeros(target.shape, np.uint8)
        cv2.fillConvexPoly(img, hull, 1, 8, 4)
        return float(np.abs(img - target).sum()) / S / S
    best = None
    for yaw in np.arange(6) * np.pi / 18:
        x0 = np.array([X[0], X[1], yaw])
        sim = np.vstack([x0, x0 + np.diag([0.08, 0.15, 0.15])])
        res = minimize(loss, x0, method='Nelder-Mead', options={'initial_simplex': sim, 'xatol': 1e-3, 'fatol': 0.05, 'maxiter': 300})
        if best is None or res.fun < best.fun: best = res
    return best.x
