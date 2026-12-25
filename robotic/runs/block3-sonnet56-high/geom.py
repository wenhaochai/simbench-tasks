"""Camera, convex shapes, ray casting, and the geometry of the recorded robot."""
import numpy as np

import calib as C


# ---------------------------------------------------------------- camera
class Camera:
    """Pinhole camera. R rows are the camera's right, down, forward axes in the world."""

    def __init__(self, R, c, f, size, cxy=None):
        self.R, self.c, self.f = np.asarray(R, float), np.asarray(c, float), float(f)
        self.size = int(size)
        self.cxy = (self.size - 1) / 2 if cxy is None else cxy

    def project(self, X):
        Xc = (np.asarray(X) - self.c) @ self.R.T
        return Xc[..., :2] / Xc[..., 2:3] * self.f + self.cxy

    def rays(self, x0, y0, x1, y1, ss):
        """Rays through an ss x ss grid in every pixel of the window [x0,x1) x [y0,y1)."""
        u = x0 - 0.5 + (np.arange((x1 - x0) * ss) + 0.5) / ss
        v = y0 - 0.5 + (np.arange((y1 - y0) * ss) + 0.5) / ss
        U, V = np.meshgrid(u, v)
        d = np.stack([(U - self.cxy) / self.f, (V - self.cxy) / self.f, np.ones_like(U)], -1)
        return d.reshape(-1, 3) @ self.R


def recorded_camera():
    return Camera(C.CAM_R, C.CAM_C, C.CAM_F, C.IMG, C.CAM_CXY)


def look_at(pos, target, fov_deg, size):
    fw = np.subtract(target, pos).astype(float)
    fw /= np.linalg.norm(fw)
    rt = np.cross(fw, [0, 0, 1.0])
    rt /= np.linalg.norm(rt)
    R = np.stack([rt, np.cross(fw, rt), fw])
    return Camera(R, pos, size / 2 / np.tan(np.radians(fov_deg) / 2), size)


# ---------------------------------------------------------------- convex solids (n.x <= d)
class Convex:
    def __init__(self, normals, offsets, verts):
        self.N, self.D, self.verts = normals, offsets, verts

    def cast(self, o, d):
        """Entry distance (inf if missed) and index of the face entered."""
        den = d @ self.N.T
        num = self.D - self.N @ o
        with np.errstate(divide='ignore', invalid='ignore'):
            t = num / den
        near = np.where(den < 0, t, -np.inf)
        face = near.argmax(1)
        tn = near[np.arange(len(d)), face]
        tf = np.where(den > 0, t, np.inf).min(1)
        outside = ((np.abs(den) < 1e-12) & (num < 0)).any(1)
        return np.where((tn < tf) & (tn > 0) & ~outside, tn, np.inf), face


def box(half, pos=(0, 0, 0), R=np.eye(3)):
    N = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    D = np.array([half[0], half[0], half[1], half[1], half[2], half[2]], float)
    V = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * half
    N = N @ R.T
    return Convex(N, D + N @ pos, V @ R.T + pos)


def prism(poly, lo, hi, axis_u, axis_v, axis_w, pos=(0, 0, 0)):
    """Extrusion of a convex 2D polygon (counter-clockwise, in u,v) along w from lo to hi."""
    poly = np.asarray(poly, float)
    U, Vv, W = (np.asarray(a, float) for a in (axis_u, axis_v, axis_w))
    e = np.roll(poly, -1, 0) - poly
    n2 = np.stack([e[:, 1], -e[:, 0]], 1) / np.linalg.norm(e, axis=1, keepdims=True)
    d2 = (n2 * poly).sum(1)
    N = np.concatenate([n2[:, :1] * U + n2[:, 1:] * Vv, [W, -W]])
    D = np.r_[d2, hi, -lo]
    verts = np.array([p[0] * U + p[1] * Vv + w * W for w in (lo, hi) for p in poly])
    return Convex(N, D + N @ pos, verts + pos)


def cylinder(p0, p1, radius, n=14):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    w = p1 - p0
    length = np.linalg.norm(w)
    w = w / length
    u = np.cross(w, [0, 1.0, 0] if abs(w[1]) < 0.9 else [1.0, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(w, u)
    a = np.arange(n) * 2 * np.pi / n
    poly = np.stack([np.cos(a), np.sin(a)], 1) * radius
    return prism(poly, 0.0, length, u, v, w, p0)


def hex_vertices(W=C.BLOCK_W, H=C.BLOCK_H):
    """Vertices of the block in its own frame (first six: bottom, last six: top)."""
    a = np.arange(6) * np.pi / 3
    xy = np.stack([np.cos(a), np.sin(a)], 1) * W / np.sqrt(3)
    return np.concatenate([np.c_[xy, np.full(6, -H / 2)], np.c_[xy, np.full(6, H / 2)]])


def hex_solid(pos, R, W=C.BLOCK_W, H=C.BLOCK_H):
    """Faces 0..5 are the sides, 6 the top, 7 the bottom."""
    a = np.pi / 6 + np.arange(6) * np.pi / 3
    N = np.concatenate([np.stack([np.cos(a), np.sin(a), np.zeros(6)], 1), [[0, 0, 1.0], [0, 0, -1.0]]])
    D = np.r_[np.full(6, W / 2), H / 2, H / 2]
    N = N @ R.T
    return Convex(N, D + N @ pos, hex_vertices(W, H) @ R.T + pos)


def bbox_px(cam, verts, margin=1):
    p = cam.project(verts)
    x0, y0 = np.floor(p.min(0)).astype(int) - margin
    x1, y1 = np.ceil(p.max(0)).astype(int) + 1 + margin
    return max(x0, 0), max(y0, 0), min(x1, cam.size), min(y1, cam.size)


def coverage(cam, solid, occluders=(), ss=4, faces=None):
    """Fraction of each pixel where `solid` is the nearest thing. faces: only count these faces."""
    out = np.zeros((cam.size, cam.size))
    x0, y0, x1, y1 = bbox_px(cam, solid.verts)
    if x1 <= x0 or y1 <= y0:
        return out
    d = cam.rays(x0, y0, x1, y1, ss)
    t, face = solid.cast(cam.c, d)
    hit = np.isfinite(t)
    if faces is not None:
        hit &= np.isin(face, faces)
    idx = np.nonzero(hit)[0]
    for occ in occluders:
        if not len(idx):
            break
        to, _ = occ.cast(cam.c, d[idx])
        front = to < t[idx]
        hit[idx[front]] = False
        idx = idx[~front]
    out[y0:y1, x0:x1] = hit.reshape(y1 - y0, ss, x1 - x0, ss).mean((1, 3))
    return out


# ---------------------------------------------------------------- recorded robot
def rpy_matrix(rpy):
    r, p, y = np.asarray(rpy, float) * np.radians(100.0)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def mat2quat(R):
    K = np.array([
        [R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
        [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
        [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]]]) / 3
    w, v = np.linalg.eigh(K)
    q = v[[3, 0, 1, 2], np.argmax(w)]
    return q if q[0] >= 0 else -q


def quat2mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class RobotMotion:
    """The recorded robot, interpolated. Time is measured in video frames."""

    def __init__(self, state):
        state = np.asarray(state, float)
        self.n = len(state)
        # video frame i looks like a short blend of the rows around i (fitted to the gripper)
        w0, w1 = C.MOTION_PREV, C.MOTION_NEXT
        prev = state[np.clip(np.arange(self.n) - 1, 0, self.n - 1)]
        nxt = state[np.clip(np.arange(self.n) + 1, 0, self.n - 1)]
        blend = w0 * prev + (1 - w0 - w1) * state + w1 * nxt
        blend[:, 3:6] = state[:, 3:6]                              # angles wrap: not blended
        state = blend
        self.pos = state[:, :3]
        self.opening = np.maximum(state[:, 6] / 10.0, 0.0)          # robot units
        nom = rpy_matrix(C.ROT_NOM)
        q = np.array([mat2quat(rpy_matrix(s[3:6]) @ nom.T) for s in state])
        for i in range(1, len(q)):
            if np.dot(q[i], q[i - 1]) < 0:
                q[i] = -q[i]
        self.quat = q

    def at(self, frame):
        """(position, quaternion of the tool relative to nominal, opening) seen in video `frame`."""
        s = np.clip(frame, 0, self.n - 1)
        i = min(int(s), max(self.n - 2, 0))
        j = min(i + 1, self.n - 1)
        a = s - i
        q = (1 - a) * self.quat[i] + a * self.quat[j]
        return ((1 - a) * self.pos[i] + a * self.pos[j], q / np.linalg.norm(q),
                (1 - a) * self.opening[i] + a * self.opening[j])


def finger_offsets(opening, half_gap=None):
    """Inner half gap and tip height of the two finger pads, in the tool frame."""
    half = opening / 2 + C.PAD_GAP if half_gap is None else half_gap
    return half, C.PAD_Z0 + C.PAD_ZK * opening


def finger_solids(pos, R, half, z0):
    out = []
    for s in (-1, 1):
        c = np.array([s * (half + C.PAD_THICK / 2), C.PAD_DY, z0 + C.PAD_HEIGHT / 2])
        out.append(box((C.PAD_THICK / 2, C.PAD_HALF_DEPTH, C.PAD_HEIGHT / 2), pos + R @ c, R))
    return out


def gripper_solids(pos, R, half, z0):
    """Occluders and colliders of the gripper: pads, linkage block, white housing."""
    linkage = box((0.40, 0.22, 0.09), pos + R @ np.array([0, 0, 0.66]), R)
    housing = box((0.535, 0.25, 0.525), pos + R @ np.array([-0.005, 0, 1.195]), R)
    return finger_solids(pos, R, half, z0) + [linkage, housing]
