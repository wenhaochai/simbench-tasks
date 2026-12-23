"""Geometry of the scene: convex parts of the arm and the cubes, the camera."""
import json, os
import numpy as np, cv2
from scipy.spatial import ConvexHull
from kin import arm_frames, grip_frame

P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params.json')))
RED, BLUE, BLACK = (150, 12, 14), (25, 45, 130), (28, 26, 28)
PIVOT = np.array([0.0244, 0.0202])          # jaw hinge in the gripper frame (along, opening)

def prism(poly, t0, t1):
    """Extrude a 2D polygon (axes 0,1) over axis 2."""
    q = np.array(poly, float)
    return np.vstack([np.c_[q, np.full(len(q), t)] for t in (t0, t1)])

def box(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)

class Part:
    def __init__(self, name, body, verts, color):
        self.name, self.body, self.color = name, body, np.array(color, float)
        h = ConvexHull(verts)
        self.v = verts[h.vertices]
        eq = np.unique(h.equations.round(7), axis=0)
        self.n, self.d = eq[:, :3], eq[:, 3]

def arm_parts():
    q = P['polys']; out = []
    def add(name, body, poly, half, color, off=0.0):
        out.append(Part(name, body, prism(q[poly], off - half, off + half), color))
    add('forearm', 'fore', 'forearm', .016, RED)
    add('wristmotor', 'fore', 'wristmotor', .022, RED)
    add('wristlink', 'wrist', 'wristlink', .019, RED)
    add('wristside', 'wrist', 'wristside', .017, BLUE)
    add('base_red', 'grip', 'base_red', .019, RED)
    add('base_blue', 'grip', 'base_blue', .018, BLUE)
    add('base_motor', 'grip', 'base_motor', .017, BLACK)
    add('base_cap', 'grip', 'base_cap', .019, BLUE)
    add('fix_palm', 'grip', 'fix_palm', .012, RED)
    add('fix_finger', 'grip', 'fix_finger', .009, RED)
    add('mov_root', 'jaw', 'mov_root', .012, RED)
    add('mov_finger', 'jaw', 'mov_finger', .009, RED)
    # decorations and the parts that stay far from the cube (only fix/mov/base parts collide)
    add('collar', 'fore', 'collar', .0235, BLUE)
    add('stripe', 'grip', 'fix_stripe', .0093, BLUE)
    out.append(Part('motorface', 'wrist', box([.012, -.012, -.0215], [.050, .012, .0215]), BLACK))
    out.append(Part('upper', 'upper', box([0, -.018, -.017], [.116, .018, .017]), RED))
    out.append(Part('upperblue', 'upper', box([0, .018, -.014], [.116, .024, .014]), BLUE))
    out.append(Part('foreblue', 'fore', box([-.135, .012, -.017], [-.055, .019, .017]), BLUE))
    out.append(Part('tower', 'tower', box([-.025, -.025, .0], [.025, .025, .115]), RED))
    out.append(Part('plate', 'tower', box([-.045, -.05, .0], [.045, .05, .02]), BLUE))
    return out

def _frame(org, x, y):
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, np.cross(x, y), org
    return T

def body_poses(joints, gripper):
    """4x4 poses of the arm bodies from the recorded joints and gripper."""
    F = arm_frames(joints); l = F['l']
    a, o, t = grip_frame(F, joints[4] + P['sign'] * np.degrees(P['roll_off']), P['sign'])
    o = o * P['ms']
    G = _frame(F['roll'], a, o)
    th = P['jaw_k'] * gripper + P['jaw_0']
    c, s = np.cos(th), np.sin(th)
    J = G @ _frame(np.r_[PIVOT, 0], [c, s, 0], [-s, c, 0])
    ud = F['elbow'] - F['lift']; ud = ud / np.linalg.norm(ud)
    return dict(grip=G, jaw=J,
                wrist=_frame(F['wrist'], F['d4'], np.cross(l, F['d4'])),
                fore=_frame(F['wrist'], F['d3'], np.cross(l, F['d3'])),
                upper=_frame(F['lift'], ud, np.cross(l, ud)),
                tower=_frame(F['base'], F['f'], F['l']))

class Camera:
    def __init__(self, pos, R, f, w=640, h=480):
        self.C, self.R, self.f, self.w, self.h = np.array(pos, float), np.array(R, float), f, w, h
        u, v = np.meshgrid(np.arange(w) + 0.0, np.arange(h) + 0.0)
        self.rays = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones_like(u)], -1) @ self.R

    def project(self, X):
        p = (X - self.C) @ self.R.T
        return self.f * p[..., :2] / p[..., 2:] + [self.w / 2, self.h / 2]

    @staticmethod
    def recorded():
        c = np.array(P['cam']); R = cv2.Rodrigues(c[:3])[0]
        return Camera(-R.T @ c[3:6], R, c[6])

    @staticmethod
    def look_at(pos, target, f):
        z = np.subtract(target, pos); z = z / np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x)
        return Camera(pos, np.stack([x, np.cross(z, x), z]), f)

def cast(cam, part, T, clip=None):
    """Ray-cast one convex part with pose T. Returns (slice, hit, depth, world normal)."""
    R, t = T[:3, :3], T[:3, 3]
    V = part.v @ R.T + t
    if np.any((V - cam.C) @ cam.R[2] < 0.02):
        return None
    uv = cam.project(V)
    x0, y0 = np.maximum(np.floor(uv.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(uv.max(0)).astype(int) + 1, [cam.w, cam.h])
    if clip:
        x0, y0, x1, y1 = max(x0, clip[0]), max(y0, clip[1]), min(x1, clip[2]), min(y1, clip[3])
    if x0 >= x1 or y0 >= y1:
        return None
    sl = (slice(y0, y1), slice(x0, x1))
    n = part.n @ R.T
    d = part.d - n @ t
    den = cam.rays[sl] @ n.T
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    s = -(n @ cam.C + d) / den
    near = np.where(den < 0, s, -np.inf)
    k = near.argmax(-1)
    tn = near.max(-1)
    tf = np.where(den > 0, s, np.inf).min(-1)
    return sl, (tn <= tf) & (tn > 0), tn, n[k]

def depth_of(cam, items, clip=None):
    z = np.full((cam.h, cam.w), np.inf)
    for part, T in items:
        r = cast(cam, part, T, clip)
        if r:
            sl, hit, tn, _ = r
            z[sl] = np.where(hit & (tn < z[sl]), tn, z[sl])
    return z

def cube_part(name, size, color):
    h = size / 2
    return Part(name, name, box([-h, -h, -h], [h, h, h]), color)

def pose(pos, yaw):
    T = np.eye(4); c, s = np.cos(yaw), np.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]; T[:3, 3] = pos
    return T
