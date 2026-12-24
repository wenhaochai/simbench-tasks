"""Start state from the first frame, the C simulation, and the bead masks as the camera sees them."""
import os, ctypes, subprocess, tempfile, numpy as np, cv2
from scene import *

PNAMES = ['r', 'mu_t', 'mu_b', 'mu_br', 'width', 'thick', 'length', 'stiff', 'kz', 'damp', 'maxpush', 'dz',
          'rest', 'tipsoft', 'bend']
DEFAULT = dict(r=0.0045, mu_t=0.6, mu_b=0.4, mu_br=0.4, width=0.11, thick=0.016, length=0.05, stiff=0.6, kz=0.3,
               damp=0.02, maxpush=0.003, dz=0.0, rest=0.003, tipsoft=0.3, bend=0.0,
               spacing=1.0, layer2=0.4, layer3=0.0, draw_r=1.0, lag=0.0, dx0=0.0, dy0=0.0, dx1=0.0, dy1=0.0, yaw1=0.0,
               yaw0=0.0, dz0=0.0, dz1=0.0, erode=0.6,
               pitch0=0.0, pitch1=0.0, roll0=0.0, roll1=0.0)

def load_lib():
    so = os.path.join(HERE, 'beads.so')
    try:
        lib = ctypes.CDLL(so)
    except OSError:
        so = os.path.join(tempfile.mkdtemp(), 'beads.so')
        subprocess.check_call(['gcc', '-O3', '-ffast-math', '-shared', '-fPIC', os.path.join(HERE, 'beads.c'), '-o', so, '-lm'])
        lib = ctypes.CDLL(so)
    fp = np.ctypeslib.ndpointer(np.float32, flags='C')
    c = ctypes
    lib.simulate.argtypes = [c.c_int, fp, fp, c.c_int, fp, c.c_int, c.c_int, c.c_float, c.c_float, fp, fp]
    lib.simulate.restype = None
    return lib

LIB = None
SUB = 8    # substeps per log frame (dt = 1/80 s)

def init_beads(mask, prm, seed=0):
    """Hexagonal packing of beads over the red area of the first frame, with upper layers inside it."""
    cam = Camera()
    r = prm['r']; s = 2 * r * prm['spacing']
    rng = np.random.default_rng(seed)
    big = cv2.resize(mask.astype(np.uint8) * 255, (896, 896), interpolation=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(mask)
    corners = cam.backproject([[xs.min() - 2, ys.min() - 2], [xs.max() + 2, ys.min() - 2],
                               [xs.max() + 2, ys.max() + 2], [xs.min() - 2, ys.max() + 2]], TABLE + r)[:, :2]
    lo, hi = corners.min(0), corners.max(0)
    pts, rad = [], []
    fracs = [1.0, prm['layer2'], prm['layer3']]
    for layer, frac in enumerate(fracs):
        if frac <= 0: continue
        z = TABLE + r + layer * 1.63 * r
        # erode so that drawn discs and upper layers stay inside the observed outline
        er = max(0, int(round((prm['erode'] + 1.0 * layer) * r * F / 0.42 * 4)))
        m = cv2.erode(big, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er + 1, 2 * er + 1))) > 127
        row = 0
        y = lo[1] + (layer % 2) * s * 0.29
        while y <= hi[1]:
            xx = np.arange(lo[0] + (row % 2) * s / 2 + (layer % 2) * s / 2, hi[0], s)
            X = np.c_[xx, np.full(len(xx), y), np.full(len(xx), z)]
            if len(X):
                uv = np.clip(np.round(cam.project(X) * 4 + 1.5).astype(int), 0, 895)
                keep = m[uv[:, 1], uv[:, 0]] & (rng.random(len(X)) < frac)
                for q in X[keep]:
                    pts.append(q + np.r_[rng.normal(0, 0.12 * r, 2), 0])
                    rad.append(r * rng.uniform(0.9, 1.1))
            y += s * 0.866; row += 1
    return np.array(pts, np.float32), np.array(rad, np.float32)

def brush_poses(robot, prm):
    """Brush pose per substep from the recorded hand poses."""
    n = len(robot['t']); ns = (n - 1) * SUB + 1
    out = np.zeros((ns, 2, 12), np.float32)
    for arm in (0, 1):
        tip, B, _ = brush_frame(arm)
        h = np.array([hand_pose(robot, arm, i)[0] for i in range(n)])
        H = np.array([hand_pose(robot, arm, i)[1] for i in range(n)])
        t = np.clip(np.arange(ns) / SUB + LAG + prm['lag'], 0, n - 1)
        i = np.minimum(t.astype(int), n - 2); w = (t - i)[:, None]
        hs = (1 - w) * h[i] + w * h[i + 1]
        Hs = (1 - w[:, None]) * H[i] + w[:, None] * H[i + 1]
        pos = hs + Hs @ tip
        pos[:, 0] += prm['dx%d' % arm]; pos[:, 1] += prm['dy%d' % arm]
        pos[:, 2] += prm['dz%d' % arm]
        out[:, arm, :3] = pos
        Y = R.from_euler('z', prm['yaw%d' % arm]).as_matrix()
        # small correction of the brush angle in the hand: pitch about its width axis, roll about its length axis
        Bc = B @ R.from_euler('xz', [prm['pitch%d' % arm], prm['roll%d' % arm]]).as_matrix()
        for k in range(3):
            a = (Hs @ Bc[:, k]) @ Y.T
            out[:, arm, 3 + 3 * k:6 + 3 * k] = a / np.linalg.norm(a, axis=1)[:, None]
    return out

def simulate(robot, x0, rad, prm, poses=None):
    """Returns bead positions, (len(t), n, 3): the state at each video frame."""
    global LIB
    if LIB is None: LIB = load_lib()
    n = len(robot['t'])
    if poses is None: poses = brush_poses(robot, prm)
    par = np.array([prm[k] for k in PNAMES], np.float32)
    out = np.zeros((n, len(rad), 3), np.float32)
    dt = float(np.median(np.diff(robot['t']))) / SUB
    LIB.simulate(len(rad), x0, rad, (n - 1) * SUB, np.ascontiguousarray(poses), SUB, 3, dt, float(TABLE), par, out)
    return out

def occluder(robot, k, cam):
    m = np.zeros((cam.size, cam.size), np.uint8)
    for arm in (0, 1):
        draw_solids(m, cam, robot_solids(robot, arm, k + LAG), color=1)
    return m.astype(bool)

def bead_mask(X, rad, cam, draw_r):
    uv = cam.project(X); z = cam.depth(X)
    rr = draw_r * rad * cam.f / np.maximum(z, 0.05) * cam.size / 224.0
    m = np.zeros((cam.size, cam.size), np.uint8)
    u = np.round(uv * 16).astype(int); ri = np.round(rr * 16).astype(int)
    ok = (uv > -5).all(1) & (uv < cam.size + 5).all(1)
    for (a, b), c in zip(u[ok].tolist(), ri[ok].tolist()):
        cv2.circle(m, (a, b), c, 1, -1, cv2.LINE_8, 4)
    return m.astype(bool)
