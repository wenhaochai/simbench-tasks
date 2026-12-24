"""Scene model: arm kinematics, calibrated camera, towel start state, finger colliders,
the call into the C++ cloth solver (cloth.cpp) and the z-buffered silhouette."""
import ctypes, json, os, subprocess, tempfile
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
CAL = json.load(open(os.path.join(HERE, 'calib.json')))

# ---------------------------------------------------------------- YAM arm kinematics
# joint axes and points on them (arm base frame, zero configuration); fitted to the joints/hand
# pairs of robot.npz, which they reproduce exactly
AXIS = np.array([(0, 0, 1), (0, 1, 0), (0, -1, 0), (0, -1, 0), (0, 0, -1), (1, 0, 0)], float)
CENTRE = np.array([(0, 0, 0), (0.02, 0, 0.104), (-0.244, 0, 0.104), (0.001, 0, 0.164), (0.075, 0, 0.164), (0.245, 0, 0.164)], float)
P0 = np.array([0.245, 0, 0.164])          # hand point at zero configuration
CABLE_REST = 0.002                        # hand travel per frame below which the cable loop is drawn into the masks


def fk(q):
    """q (n,6) -> (n,7,4,4): motion of link 0..6 from the zero configuration, arm base frame."""
    q = np.atleast_2d(q)
    n = len(q)
    T = np.tile(np.eye(4), (n, 1, 1))
    out = [T]
    for j in range(6):
        w = AXIS[j]
        K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        a = q[:, j][:, None, None]
        R = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)
        M = np.tile(np.eye(4), (n, 1, 1))
        M[:, :3, :3] = R
        M[:, :3, 3] = CENTRE[j] - R @ CENTRE[j]
        T = T @ M
        out.append(T)
    return np.stack(out, 1)


def base_matrix(arm):
    x, y, yaw, z = CAL['base_' + arm]
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]], float)


def robot_at(robot, arm, frames, dt_frames=None):
    """joints and gripper opening at (fractional) video frame numbers"""
    if dt_frames is None:
        dt_frames = CAL['dt_frames']
    q = robot['joints_' + arm]
    g = robot['gripper_' + arm]
    n = len(q)
    t = np.clip(np.asarray(frames, float) + dt_frames, 0, n - 1)
    idx = np.arange(n)
    return np.stack([np.interp(t, idx, q[:, j]) for j in range(6)], 1), np.interp(t, idx, g)


# ---------------------------------------------------------------- camera
class Camera:
    """pinhole with one radial term; world: table z=0, x away from the robot, y left"""

    def __init__(self, pos, forward, down, f, cx, cy, k1, W=640, H=480):
        self.pos = np.asarray(pos, float)
        fw = np.asarray(forward, float)
        fw = fw / np.linalg.norm(fw)
        dn = np.asarray(down, float)
        dn = dn - fw * (dn @ fw)
        dn = dn / np.linalg.norm(dn)
        self.R = np.stack([np.cross(dn, fw), dn, fw])   # rows: right, down, forward
        self.f, self.cx, self.cy, self.k1, self.W, self.H = f, cx, cy, k1, W, H

    def project(self, X):
        Y = (X - self.pos) @ self.R.T
        z = Y[..., 2]
        zz = np.where(np.abs(z) < 1e-6, 1e-6, z)
        a, b = Y[..., 0] / zz, Y[..., 1] / zz
        g = 1 + self.k1 * np.minimum(a * a + b * b, 1.5)
        return np.stack([self.cx + self.f * a * g, self.cy + self.f * b * g, z], -1)

    def rays(self, uv):
        """world ray directions (unit forward component) through pixels"""
        ad = (uv[..., 0] - self.cx) / self.f
        bd = (uv[..., 1] - self.cy) / self.f
        a, b = ad.copy(), bd.copy()
        for _ in range(8):
            g = 1 + self.k1 * np.minimum(a * a + b * b, 1.5)
            a, b = ad / g, bd / g
        return a[..., None] * self.R[0] + b[..., None] * self.R[1] + self.R[2]

    def on_plane(self, uv, z):
        d = self.rays(uv)
        t = (z - self.pos[2]) / d[..., 2]
        return self.pos + t[..., None] * d


def recorded_camera():
    c = CAL['cam']
    th, ro = c['tilt'], c['roll']
    fw = np.array([np.sin(th), 0, -np.cos(th)])
    right = np.array([0, -1.0, 0])
    down = np.array([-np.cos(th), 0, -np.sin(th)])
    down = down * np.cos(ro) - right * np.sin(ro)
    return Camera([0, 0, c['h']], fw, down, c['f'], c['cx'], c['cy'], c['k1'])


# ---------------------------------------------------------------- towel start state from frame 0
def quad_corners(mask):
    """corners far-left, far-right, near-right, near-left: line fits along the four sides"""
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0].astype(float)
    hull = cv2.convexHull(c.astype(np.float32))[:, 0]
    eps = 2.0
    while True:
        q = cv2.approxPolyDP(hull, eps, True)[:, 0]
        if len(q) <= 4:
            break
        eps *= 1.15

    def extremes(q):
        s = q[:, 0] + q[:, 1]
        d = q[:, 0] - q[:, 1]
        return np.array([q[s.argmin()], q[d.argmax()], q[s.argmax()], q[d.argmin()]], float)

    corners = extremes(q)
    if len({tuple(p) for p in np.round(corners)}) < 4:
        corners = extremes(c)
    q = corners
    for _ in range(3):
        lines = []
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            L = max(np.linalg.norm(b - a), 1e-6)
            t = (b - a) / L
            nrm = np.array([-t[1], t[0]])
            u = (c - a) @ t / L
            dist = np.abs((c - a) @ nrm)
            sel = (u > 0.08) & (u < 0.92) & (dist < 5)
            if sel.sum() < 8:
                lines.append((a, t))
                continue
            vx, vy, x0, y0 = cv2.fitLine(c[sel].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            lines.append((np.array([x0, y0], float), np.array([vx, vy], float)))
        nq = []
        for i in range(4):
            (p1, v1), (p2, v2) = lines[i - 1], lines[i]
            A = np.array([v1, -v2]).T
            if abs(np.linalg.det(A)) < 0.2:
                nq.append(q[i])
                continue
            nq.append(p1 + np.linalg.solve(A, p2 - p1)[0] * v1)
        q = np.array(nq)
    return q, c


def side_curves(mask, grow):
    """four boundary curves of the towel in the image, corner to corner, pushed out by `grow` px"""
    q, c = quad_corners(mask)
    idx = [int(np.argmin(np.linalg.norm(c - p, axis=1))) for p in q]
    n = len(c)
    sides = []
    centre = c.mean(0)
    for i in range(4):
        a, b = idx[i], idx[(i + 1) % 4]
        fwd = c[np.arange(a, a + (b - a) % n + 1) % n]
        bwd = c[np.arange(a, a - (a - b) % n - 1, -1) % n]
        seg = fwd if len(fwd) <= len(bwd) else bwd
        k = 4
        pad = np.pad(seg, ((k, k), (0, 0)), mode='edge')
        seg = np.stack([np.convolve(pad[:, j], np.ones(2 * k + 1) / (2 * k + 1), 'valid') for j in range(2)], 1)
        d = np.gradient(seg, axis=0)
        d = d / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        nrm = np.stack([d[:, 1], -d[:, 0]], 1)
        sign = np.sign(((seg - centre) * nrm).sum())
        sides.append(seg + grow * sign * nrm)
    return sides


def resample(P, n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, P[:, j]) for j in range(P.shape[1])], 1)


def initial_towel(mask, z, spacing, grow=0.5):
    """particle grid (nu x nv, i: left->right, j: far->near) on the table that projects onto the mask"""
    cam = recorded_camera()
    top, right, bottom, left = [cam.on_plane(s, z) for s in side_curves(mask, grow)]
    bottom = bottom[::-1]          # left -> right
    left = left[::-1]              # far -> near
    length = lambda P: np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    W = 0.5 * (length(top) + length(bottom))
    D = 0.5 * (length(left) + length(right))
    nu = int(round(W / spacing)) + 1
    nv = int(round(D / spacing)) + 1
    T, B = resample(top, nu), resample(bottom, nu)
    L, R = resample(left, nv), resample(right, nv)
    u = np.linspace(0, 1, nu)[:, None, None]
    v = np.linspace(0, 1, nv)[None, :, None]
    c00, c10, c01, c11 = T[0], T[-1], B[0], B[-1]
    X = ((1 - v) * T[:, None] + v * B[:, None] + (1 - u) * L[None] + u * R[None]
         - ((1 - u) * (1 - v) * c00 + u * (1 - v) * c10 + (1 - u) * v * c01 + u * v * c11))
    X[..., 2] = z
    return X, (nu, nv)


# ---------------------------------------------------------------- colliders
def box_planes(lo, hi):
    out = []
    for k in range(3):
        n = np.zeros(3)
        n[k] = 1
        out.append([*n, hi[k]])
        out.append([*(-n), -lo[k]])
    return np.array(out, float)


def finger_planes(sign, xb, xt, tz, wt, wb):
    """triangular finger; local origin on the gripping face, sign = side of the jaw (+y / -y)"""
    nx, ny = wb - wt, xt - xb
    ln = np.hypot(nx, ny)
    nx, ny = nx / ln, ny / ln
    return np.array([[0, -sign, 0, 0],
                     [0, 0, 1, tz], [0, 0, -1, tz],
                     [-1, 0, 0, -xb], [1, 0, 0, xt],
                     [nx, sign * ny, 0, nx * xt + ny * wt]], float)


def gripper_shapes(p):
    """collider half-spaces (local), their local origins in the hand frame and bounding radii"""
    xt, xb, tz, wt, wb = p['xt'], p['xb'], p['finger_tz'], p['finger_wt'], p['finger_wb']
    planes = [finger_planes(1, xb, xt, tz, wt, wb), finger_planes(-1, xb, xt, tz, wt, wb),
              box_planes((-0.02, -0.075, -0.018), (0.02, 0.075, 0.018)),      # jaw rail
              box_planes((-0.05, -0.045, -0.05), (0.05, 0.045, 0.06))]        # motor + wrist camera
    rf = np.sqrt(max(abs(xb), abs(xt)) ** 2 + max(wt, wb) ** 2 + tz ** 2)
    bound = [rf, rf, np.linalg.norm((0.02, 0.075, 0.018)), np.linalg.norm((0.05, 0.045, 0.06))]
    return np.array(planes), np.array(bound)


def collider_poses(robot, p, nframes, substeps):
    """(nsteps+1, 8, 12) world pose (rotation, translation) of the 4 gripper shapes of both arms"""
    frames = np.arange((nframes - 1) * substeps + 1) / substeps
    out = np.zeros((len(frames), 8, 12))
    for a, arm in enumerate(('left', 'right')):
        q, g = robot_at(robot, arm, frames, p['dt_frames'])
        T = base_matrix(arm) @ fk(q)[:, 6]
        R = T[:, :3, :3]
        gap = p['a_closed'] + (p['a_open'] - p['a_closed']) * np.clip(1 - g, 0, 1)
        dz = p['zf'] + p.get('dz_' + arm, 0.0)
        for k in range(4):
            loc = np.zeros((len(frames), 3))
            loc[:] = P0
            if k < 2:
                loc[:, 1] += (1 if k == 0 else -1) * gap
                loc[:, 2] += dz
            elif k == 2:
                loc += (p['xb'] - 0.022, 0, dz)
            else:
                loc += (p['xb'] - 0.085, 0, 0.012)
            t = np.einsum('nij,nj->ni', R, loc) + T[:, :3, 3]
            out[:, 4 * a + k, :9] = R.reshape(len(frames), 9)
            out[:, 4 * a + k, 9:] = t
    return out


# ---------------------------------------------------------------- C++ library
_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        path = os.path.join(HERE, 'libsim.so')
        try:
            L = ctypes.CDLL(path)
        except OSError:
            # rebuild from source if the shipped binary does not load on this machine
            path = os.path.join(tempfile.mkdtemp(), 'libsim.so')
            subprocess.check_call(['g++', '-O3', '-ffast-math', '-shared', '-fPIC', os.path.join(HERE, 'cloth.cpp'), '-o', path])
            L = ctypes.CDLL(path)
        _LIB = L
    return _LIB


def _p(a, t=ctypes.c_double):
    return a.ctypes.data_as(ctypes.POINTER(t))


def simulate(robot, mask, p, nframes=None):
    """run the towel from frame 0 to the last frame; returns particle positions (frames, nu, nv, 3)"""
    if nframes is None:
        nframes = len(robot['t'])
    t = robot['t']
    frame_dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.1
    substeps = max(1, int(round(frame_dt / p['dt'])))
    z = p['table_z'] + p['thick']
    X, (nu, nv) = initial_towel(mask, z, p['spacing'], p['grow'])
    X = np.ascontiguousarray(X.reshape(-1, 3))
    planes, bound = gripper_shapes(p)
    planes = np.ascontiguousarray(planes)
    ctype = np.ascontiguousarray([0, 1, 2, 3, 0, 1, 2, 3], np.int32)
    poses = np.ascontiguousarray(collider_poses(robot, p, nframes, substeps))
    par = np.ascontiguousarray([frame_dt / substeps, 9.81, p['damping'], p['c_stretch'], p['c_shear'], p['c_bend'], p['thick'],
                                p['mu_table'], p['mu_finger'], p['mu_self'], p['self_thick'], p['iters'], p['mass'], p['table_z'],
                                p['self_every'], 0.02], float)
    out = np.zeros((nframes, nu * nv, 3))
    ci = ctypes.c_int
    lib().simulate(ci(nu), ci(nv), _p(X), _p(X), ci(nframes), ci(substeps), ci(len(ctype)), ci(len(planes)), ci(planes.shape[1]),
                   _p(planes), _p(ctype, ctypes.c_int), _p(np.ascontiguousarray(bound)), _p(poses), _p(par), _p(out))
    return out.reshape(nframes, nu, nv, 3)


# ---------------------------------------------------------------- rasteriser and silhouettes
def raster(P, F, depth, ids=None, id0=0):
    """draw triangles F over projected vertices P (u,v,depth) into depth / ids"""
    if len(F) == 0:
        return
    P = np.ascontiguousarray(P, np.float32)
    F = np.ascontiguousarray(F, np.int32)
    H, W = depth.shape
    ci = ctypes.c_int
    lib().raster(ci(len(P)), _p(P, ctypes.c_float), ci(len(F)), _p(F, ctypes.c_int), ci(W), ci(H), _p(depth, ctypes.c_float),
                 None if ids is None else _p(ids, ctypes.c_int), ci(id0))


def grid_triangles(nu, nv):
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing='ij')
    a = (i * nv + j).ravel()
    b, c, d = a + nv, a + nv + 1, a + 1
    return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]).astype(np.int32)


def tube_mesh(ctrl, radius, n=8, steps=28):
    """swept circle along a cubic Bezier (control points (4,3))"""
    P = np.asarray(ctrl, float)
    t = np.linspace(0, 1, steps)[:, None]
    C = (1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t ** 2 * P[2] + t ** 3 * P[3]
    d = np.gradient(C, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    b = np.cross(d, (0.3, 0.2, 0.93))
    b /= np.maximum(np.linalg.norm(b, axis=1), 1e-9)[:, None]
    c = np.cross(d, b)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = (C[:, None] + radius * (np.cos(th)[None, :, None] * b[:, None] + np.sin(th)[None, :, None] * c[:, None])).reshape(-1, 3)
    F = []
    for i in range(steps - 1):
        for k in range(n):
            a, e = i * n + k, i * n + (k + 1) % n
            F += [[a, e, e + n], [a, e + n, a + n]]
    return V, np.array(F, np.int32)


def cables(arm):
    """loops of the wrist camera cables, gripper link, zero configuration (fitted to the dev videos)"""
    C = json.load(open(os.path.join(HERE, 'cable.json')))
    return [tube_mesh(np.reshape(x[:12], (4, 3)) + P0, x[12]) for x in C[arm]]


class RobotHull:
    """arm surfaces carved from the dev videos, one mesh per link; used for occlusion and pictures"""

    def __init__(self):
        M = np.load(os.path.join(HERE, 'robot_mesh.npz'))
        self.parts = {}
        for arm in ('left', 'right'):
            for name, link in (('1', 1), ('2', 2), ('3', 3), ('4', 4), ('5', 5), ('6', 6), ('fp', 6), ('fm', 6)):
                self.parts[arm, name] = (M[f'{arm}{name}_v'].astype(float), M[f'{arm}{name}_f'], link)
            for i, (V, F) in enumerate(cables(arm)):
                self.parts[arm, f'cable{i}'] = (V, F, 6)

    @staticmethod
    def at_rest(robot, arm, frame):
        """is the gripper (nearly) still? (m per frame of hand travel plus a term for rotation)"""
        n = len(robot['t'])
        q, _ = robot_at(robot, arm, [max(frame - 3, 0), min(frame + 3, n - 1)])
        T = base_matrix(arm) @ fk(q)[:, 6]
        tip = T[:, :3, :3] @ P0 + T[:, :3, 3]
        move = np.linalg.norm(tip[1] - tip[0]) + 0.1 * np.linalg.norm(T[1, :3, 0] - T[0, :3, 0])
        return move / 6 < CABLE_REST

    def posed(self, robot, frame, a_open):
        """yields (arm, part, world vertices, faces) at a video frame.
        The hanging camera cable is only known for a resting arm (it swings when the arm moves),
        so it is left out of the occlusion while the gripper is moving."""
        for arm in ('left', 'right'):
            q, g = robot_at(robot, arm, [frame])
            T = base_matrix(arm) @ fk(q)[0]
            rest = self.at_rest(robot, arm, frame)
            for name in [n for a, n in self.parts if a == arm]:
                if name.startswith('cable') and not rest:
                    continue
                V, F, link = self.parts[arm, name]
                if name in ('fp', 'fm'):
                    V = V.copy()
                    V[:, 1] -= (1 if name == 'fp' else -1) * a_open * np.clip(g[0], 0, 1)
                M = T[link]
                yield arm, name, V @ M[:3, :3].T + M[:3, 3], F

    def depth(self, robot, frame, cam, a_open):
        d = np.full((cam.H, cam.W), np.inf, np.float32)
        for _, _, V, F in self.posed(robot, frame, a_open):
            raster(cam.project(V), F, d)
        return d


def robot_depths(robot, p, frames):
    cam = recorded_camera()
    hull = RobotHull()
    return {k: hull.depth(robot, k, cam, p['a_open']) for k in frames}


def silhouettes(X, depths, frames):
    """visible towel per frame: towel surface in front of the robot"""
    cam = recorded_camera()
    nf, nu, nv, _ = X.shape
    F = grid_triangles(nu, nv)
    out = np.zeros((len(frames), cam.H, cam.W), bool)
    for n, k in enumerate(frames):
        d = np.full((cam.H, cam.W), np.inf, np.float32)
        raster(cam.project(X[k].reshape(-1, 3)), F, d)
        out[n] = d < depths[k] + 0.004
    return out


def load_params():
    return json.load(open(os.path.join(HERE, 'params.json')))
