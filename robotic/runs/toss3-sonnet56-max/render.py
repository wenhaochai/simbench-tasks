"""Small ray caster for convex pieces (cubes and robot parts): masks of the red cube, no OpenGL needed."""
import numpy as np
import cv2
import model as M

_R = cv2.Rodrigues(M.CAM_RV)[0]
CAM_POS = -_R.T @ M.CAM_TV
CAM_R = _R


def project(X, Rc=_R, tc=M.CAM_TV, f=M.CAM_F, c=M.CAM_C, k1=M.CAM_K1):
    Y = np.atleast_2d(X) @ Rc.T + tc
    z = np.maximum(Y[:, 2:], 1e-3)
    u = Y[:, :2] / z
    u = u * (1 + k1 * (u * u).sum(1, keepdims=True))
    return u * f + c


def pixel_rays():
    """World ray direction (not normalised, z_cam = 1) for every pixel centre of the recorded camera."""
    u, v = np.meshgrid(np.arange(M.W, dtype=float), np.arange(M.H, dtype=float))
    d0 = (np.stack([u, v], -1) - M.CAM_C) / M.CAM_F
    d = d0.copy()
    for _ in range(8):
        d = d0 / (1 + M.CAM_K1 * (d * d).sum(-1, keepdims=True))
    cam = np.concatenate([d, np.ones((M.H, M.W, 1))], -1)
    return cam @ _R          # R^T applied to each row


RAYS = pixel_rays()


def bbox(uv, margin=1):
    x0 = max(int(np.floor(uv[:, 0].min())) - margin, 0)
    y0 = max(int(np.floor(uv[:, 1].min())) - margin, 0)
    x1 = min(int(np.ceil(uv[:, 0].max())) + margin + 1, M.W)
    y1 = min(int(np.ceil(uv[:, 1].max())) + margin + 1, M.H)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def cast(planes, R, t, origin, rays):
    """Ray / convex polyhedron. planes (n,4) in home coordinates, pose x_w = R x + t.
    rays (h,w,3). Returns depth (ray parameter, inf = miss) and index of the face hit."""
    n = planes[:, :3] @ R.T
    off = planes[:, 3] - n @ t
    a = rays.reshape(-1, 3) @ n.T                      # (pix, faces)
    b = -(n @ origin + off)                            # (faces,)
    with np.errstate(divide='ignore', invalid='ignore'):
        s = b[None, :] / a
    enter = np.where(a < 0, s, -np.inf)
    exit_ = np.where(a > 0, s, np.inf)
    exit_ = np.where((a == 0) & (b[None, :] < 0), -np.inf, exit_)
    i = enter.argmax(1)
    te = enter[np.arange(len(i)), i]
    tx = exit_.min(1)
    depth = np.where((te <= tx) & (te > 0), te, np.inf)
    return depth.reshape(rays.shape[:2]), i.reshape(rays.shape[:2])


def quat2mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Occluders:
    """Robot pieces and their poses for a list of frames."""

    def __init__(self, robot, joints, jaw):
        self.robot = robot
        T = M.fk(joints)                                # list of (n,4,4)
        self.poses = []
        for i in range(len(joints)):
            Ti = [a[i] for a in T]
            self.poses.append([M.piece_pose(p, Ti, jaw[i]) for p in robot])

    def frame(self, i):
        return [(p, R, t) for p, (R, t) in zip(self.robot, self.poses[i])]


def cube_mask(cube_piece, pose, occluders):
    """Visible part of the cube. pose = (pos, quat); occluders = [(piece, R, t)]."""
    out = np.zeros((M.H, M.W), bool)
    R, t = quat2mat(pose[3:]), pose[:3]
    w = cube_piece.v @ R.T + t
    if ((w - CAM_POS) @ CAM_R[2]).min() < 0.02:          # behind or at the camera
        return out
    bb = bbox(project(w))
    if bb is None:
        return out
    x0, y0, x1, y1 = bb
    if (x1 - x0) * (y1 - y0) > 200000:
        return out
    depth, _ = cast(cube_piece.planes, R, t, CAM_POS, RAYS[y0:y1, x0:x1])
    vis = np.isfinite(depth)
    if not vis.any():
        return out
    for piece, Ro, to in occluders:
        wv = piece.v @ Ro.T + to
        if ((wv - CAM_POS) @ CAM_R[2]).min() < 0.02:
            continue
        ob = bbox(project(wv))
        if ob is None:
            continue
        a0, b0, a1, b1 = max(ob[0], x0), max(ob[1], y0), min(ob[2], x1), min(ob[3], y1)
        if a1 <= a0 or b1 <= b0:
            continue
        sub = (slice(b0 - y0, b1 - y0), slice(a0 - x0, a1 - x0))
        if not vis[sub].any():
            continue
        d, _ = cast(piece.planes, Ro, to, CAM_POS, RAYS[b0:b1, a0:a1])
        vis[sub] &= ~(d < depth[sub] - 1e-4)
    out[y0:y1, x0:x1] = vis
    return out
