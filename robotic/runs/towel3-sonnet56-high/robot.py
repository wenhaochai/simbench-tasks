"""Visual shapes of the two YAM arms (approximate, sized against the videos) and the rasteriser wrapper.
These shapes only draw and occlude; contact with the towel uses the boxes in scene.collider_tracks."""
import ctypes

import numpy as np

import scene
from scene import PH

BLACK, DARK, WHITE, GREY, LED = (34, 33, 32), (20, 20, 20), (222, 220, 217), (112, 110, 108), (90, 255, 120)


def _box(c, h, R=np.eye(3)):
    V = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)], float) * h @ np.asarray(R).T + c
    F = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
         (1, 5, 7), (1, 7, 3)]
    return V, np.array(F)


def _basis(d):
    d = d / np.linalg.norm(d)
    a = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(a, d)
    x /= np.linalg.norm(x)
    return x, np.cross(d, x), d


def _cyl(a, b, r, n=14, rb=None):
    a, b = np.array(a, float), np.array(b, float)
    x, y, d = _basis(b - a)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.cos(th)[:, None] * x + np.sin(th)[:, None] * y
    V = np.r_[a + r * ring, b + (r if rb is None else rb) * ring, a[None], b[None]]
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, n + j), (i, n + j, n + i), (2 * n, j, i), (2 * n + 1, n + i, n + j)]
    return V, np.array(F)


def _beam(a, b, hy, hz, taper=1.0, n=12):
    """rounded-rectangle beam (the white links)"""
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    y = np.array([0, 1.0, 0])
    z = np.cross(d, y)
    z /= np.linalg.norm(z)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / n
    c, s = np.cos(th), np.sin(th)
    ring = (np.sign(c) * np.abs(c) ** 0.5)[:, None] * y * hy + (np.sign(s) * np.abs(s) ** 0.5)[:, None] * z * hz
    V = np.r_[a + ring, b + ring * taper, a[None], b[None]]
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [(i, j, n + j), (i, n + j, n + i), (2 * n, j, i), (2 * n + 1, n + i, n + j)]
    return V, np.array(F)


def _tube(points, r, n=6, steps=24):
    """smooth cable through control points (Catmull-Rom)"""
    P = np.array(points, float)
    P = np.r_[P[:1], P, P[-1:]]
    pts = []
    m = len(P) - 3
    for u in np.linspace(0, m - 1e-9, steps):
        i = int(u)
        t = u - i
        p0, p1, p2, p3 = P[i:i + 4]
        pts.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    Vs, Fs, k = [], [], 0
    for a, b in zip(pts[:-1], pts[1:]):
        V, F = _cyl(a, b + (b - a) * 0.15, r, n)
        Vs.append(V)
        Fs.append(F + k)
        k += len(V)
    return np.concatenate(Vs), np.concatenate(Fs)


def H(x, y, z):
    """point given relative to the hand point (q = 0 coordinates)"""
    return PH + np.array([x, y, z], float)


# shape of the gripper details that hide towel pixels; values fitted to the dev masks (see NOTES.md)
# camera cable of each arm (drawn only, not part of the masks): a Bezier curve from the wrist camera, which moves
# with the hand, to the forearm; rows = start on the hand, its tangent, tangent at the end, end on the forearm
CABLE = {"left": [[-0.12, -0.0414, 0.0827], [-0.0218, -0.1071, -0.059], [0.0191, -0.1338, -0.0827], [0.1, -0.0197, 0.0497]], "right": [[-0.1012, -0.0163, 0.0817], [-0.0116, 0.2808, 0.0541], [0.0353, -0.007, -0.2365], [0.0988, 0.0372, 0.1]]}
CABLE_R = 0.0042
VIS = dict(
    tip=[0.0266, 0.006, -0.018, 0.0],
    base=[-0.051, 0.008, -0.036, 0.0251],
    blade=[0.005, 0.0151],
    cam_c=[-0.054, -0.0034, 0.064],
    cam_h=[0.0204, 0.041, 0.014],
    motor_c=[0.0861, 0.0, 0.2109],
    motor_h=[0.0174, 0.0266, 0.045],
    rail_c=[-0.071, -0.0043, 0.006],
    rail_h=[0.014, 0.0741, 0.019],
)


def build_parts(vis=VIS):
    """list of (link index 0..6, finger sign, mesh, colour)"""
    parts = []

    def add(link, mesh, col, finger=0):
        parts.append((link, finger, mesh, col))

    # base and shoulder
    add(0, _box([-0.01, 0, 0.012], [0.065, 0.055, 0.032]), BLACK)
    add(0, _cyl([0, 0, 0.03], [0, 0, 0.072], 0.047), BLACK)
    add(1, _cyl([0, 0, 0.068], [0, 0, 0.11], 0.043), BLACK)
    add(1, _cyl([0.02, -0.055, 0.104], [0.02, 0.055, 0.104], 0.043), BLACK)
    # upper arm (white) and elbow
    add(2, _beam([0.015, 0, 0.104], [-0.244, 0, 0.104], 0.024, 0.031), WHITE)
    add(2, _cyl([0.02, -0.06, 0.104], [0.02, 0.06, 0.104], 0.036), BLACK)
    add(2, _cyl([-0.244, -0.056, 0.104], [-0.244, 0.056, 0.104], 0.047), BLACK)
    # forearm (white)
    add(3, _beam([-0.215, 0, 0.128], [-0.055, 0, 0.163], 0.028, 0.030, taper=0.9), WHITE)
    add(3, _cyl([-0.244, -0.04, 0.104], [-0.244, 0.04, 0.104], 0.043), BLACK)
    add(3, _cyl([-0.244, 0, 0.108], [-0.205, 0, 0.13], 0.035), BLACK)
    add(3, _cyl([-0.06, 0, 0.162], [-0.012, 0, 0.164], 0.033), BLACK)
    add(3, _cyl([0.001, -0.043, 0.164], [0.001, 0.043, 0.164], 0.030), BLACK)
    # wrist: the yaw motor is a tall black box
    add(4, _box([0.036, 0, 0.164], [0.036, 0.030, 0.028]), BLACK)
    add(4, _box(vis['motor_c'], vis['motor_h']), BLACK)
    add(5, _cyl([0.075, 0, 0.164], [0.115, 0, 0.164], 0.033), BLACK)
    # gripper body
    add(6, _cyl(H(-0.145, 0, 0), H(-0.074, 0, 0), 0.034), BLACK)
    add(6, _box(H(*vis['rail_c']), vis['rail_h']), DARK)
    add(6, _box(H(-0.083, 0, 0.0), [0.012, 0.035, 0.028]), BLACK)
    for sg in (1, -1):   # fingers: triangular blades with their carriage
        (tx, ty, tl, th), (bx, by, bl, bh), (w0, w1) = vis['tip'], vis['base'], vis['blade']
        V = np.array([[tx, ty, tl], [tx, ty, th], [bx, by, bl], [bx, by, bh],
                      [tx - 0.006, ty + w0, tl], [tx - 0.006, ty + w0, th - 0.002], [bx, by + w1 + 0.002, bl],
                      [bx, by + w1 + 0.002, bh]])
        V = PH + V * [1, sg, 1]
        F = _box([0, 0, 0], [1, 1, 1])[1]
        F = np.array([(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4), (2, 6, 7), (2, 7, 3), (0, 4, 6),
                      (0, 6, 2), (1, 3, 7), (1, 7, 5)])
        add(6, (V, F), BLACK, sg)
        add(6, _box(H(-0.052, 0.004 * sg, 0.0), [0.010, 0.012, 0.022]), BLACK, sg)
    # wrist camera on its bracket
    add(6, _box(H(-0.078, 0, 0.038), [0.008, 0.022, 0.030]), BLACK)
    add(6, _box(H(*vis['cam_c']), vis['cam_h']), GREY)
    add(6, _box(H(-0.040, -0.015, 0.084), [0.003, 0.012, 0.004]), (225, 228, 226))
    add(6, _cyl(H(-0.075, -0.012, -0.031), H(-0.075, -0.012, -0.037), 0.004, 8), LED)
    return parts


PARTS = build_parts()


def cable_curve(arm, fr, M, o, n=22):
    """points of the camera cable in the world; fr = fk_frames of one time step"""
    a, b, c, d = np.array(CABLE[arm])
    R6, t6 = M @ fr[6][0][0], M @ fr[6][1][0] + o
    R3, t3 = M @ fr[3][0][0], M @ fr[3][1][0] + o
    end = np.array([-0.12, 0.0, 0.14]) + d
    p0, p1 = R6 @ (PH + a) + t6, R6 @ (PH + a + b) + t6
    p3, p2 = R3 @ end + t3, R3 @ (end + c) + t3
    u = np.linspace(0, 1, n)[:, None]
    return (1 - u) ** 3 * p0 + 3 * u * (1 - u) ** 2 * p1 + 3 * u ** 2 * (1 - u) * p2 + u ** 3 * p3


def cable(arm, fr, M, o):
    """world mesh of the camera cable"""
    at = lambda link, p: (fr[link][0][0] @ np.asarray(p) + fr[link][1][0]) @ M.T + o
    P = cable_curve(arm, fr, M, o)
    # plug it into the back of the wrist camera
    plug = at(6, PH + [VIS['cam_c'][0] - VIS['cam_h'][0], VIS['cam_c'][1], VIS['cam_c'][2]])
    # and lead it smoothly onto the side of the forearm, then back to the elbow
    side = np.sign(CABLE[arm][3][1]) or 1.0
    q0, q1 = P[-1], P[-1] + 0.25 * (P[-1] - P[-2]) / max(np.linalg.norm(P[-1] - P[-2]), 1e-9) * 0.16
    q2, q3 = at(3, [-0.07, 0.05 * side, 0.2]), at(3, [-0.15, 0.033 * side, 0.165])
    u = np.linspace(0, 1, 12)[1:, None]
    lead = (1 - u) ** 3 * q0 + 3 * u * (1 - u) ** 2 * q1 + 3 * u ** 2 * (1 - u) * q2 + u ** 3 * q3
    P = np.concatenate([[plug], P, lead, [at(3, [-0.235, 0.045 * side, 0.125])]])
    Vs, Fs, k = [], [], 0
    for q0, q1 in zip(P[:-1], P[1:]):
        V, F = _cyl(q0, q1 + (q1 - q0) * 0.1, CABLE_R, 5)
        Vs.append(V)
        Fs.append(F + k)
        k += len(V)
    return np.concatenate(Vs), np.concatenate(Fs)


def robot_triangles(rob, par, k, cables=True):
    """all robot triangles at video frame k in world coordinates: (nt,3,3), colours (nt,3)"""
    tris, cols = [], []
    for arm in ('left', 'right'):
        q, g = scene.joints_at(rob, arm, np.array([float(k)]), par['dt'])
        fr = scene.fk_frames(q)
        M, o = scene.to_world(arm, [par[arm + '_dx'], par[arm + '_dy'], par[arm + '_dz']])
        travel = par['finger_ty'] + (1 - g[0]) * par['finger_stroke']
        for link, finger, (V, F), col in PARTS:
            R, t = fr[link]
            if finger:
                V = V + [0, finger * travel, 0]
            W = (V @ R[0].T + t[0]) @ M.T + o
            tris.append(W[F])
            cols.append(np.repeat(np.array(col, float)[None], len(F), 0))
        if cables:
            V, F = cable(arm, fr, M, o)
            tris.append(V[F])
            cols.append(np.repeat(np.array(DARK, float)[None], len(F), 0))
    return np.concatenate(tris), np.concatenate(cols)


class Canvas:
    """colour, depth and object-id buffers"""

    def __init__(self, width=640, height=480, background=None):
        self.W, self.H = width, height
        self.img = np.zeros((height, width, 3), np.float32) if background is None \
            else np.ascontiguousarray(background, np.float32)
        self.z = np.full((height, width), 1e9, np.float32)
        self.ids = np.zeros((height, width), np.int32)

    def draw(self, uvz, col, ident, uv=None, tex=None):
        """uvz (nt,3,3): pixel u, v and depth per corner; col (nt,3,3)"""
        nt = len(uvz)
        if nt == 0:
            return
        a = np.ascontiguousarray(uvz, np.float64)
        c = np.ascontiguousarray(col, np.float64)
        flag = np.full(nt, 0 if uv is None else 1, np.int32)
        t = np.zeros((nt, 3, 2)) if uv is None else np.ascontiguousarray(uv, np.float64)
        ids = np.full(nt, ident, np.int32)
        if tex is None:
            tp, TW, TH = None, 0, 0
        else:
            tex = np.ascontiguousarray(tex, np.float32)
            tp, TH, TW = tex.ctypes.data_as(ctypes.c_void_p), tex.shape[0], tex.shape[1]
        scene.ENGINE.raster(nt, a, c, t, flag, ids, self.W, self.H, tp, TW, TH,
                            self.img.ctypes.data_as(ctypes.c_void_p), self.z, self.ids)


ROBOT_ID, TOWEL_ID = 1, 2


def camera_triangles(world_tris):
    uv, z = scene.project(world_tris)
    return np.concatenate([uv, z[..., None]], -1)


def towel_masks(rob, par, traj, hide_robot=True):
    """visible part of the towel in the recorded camera, per frame"""
    T, nv, nu, _ = traj.shape
    F = scene.grid_triangles(nv, nu)
    out = np.zeros((T, 480, 640), bool)
    for k in range(T):
        cv = Canvas()
        P = traj[k].reshape(-1, 3)
        uv, z = scene.project(P)
        uvz = np.c_[uv, z][F]
        cv.draw(uvz, np.zeros((len(F), 3, 3)), TOWEL_ID)
        if hide_robot:
            # the loose camera cables are left out: their shape cannot be predicted well enough to help the score
            tr, _ = robot_triangles(rob, par, k, cables=False)
            cv.draw(camera_triangles(tr), np.zeros((len(tr), 3, 3)), ROBOT_ID)
        out[k] = cv.ids == TOWEL_ID
    return out
