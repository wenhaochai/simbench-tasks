"""Scooping-peas simulator.  usage: python sim.py IN OUT [--render]"""
import os, sys, json, ctypes as ct
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_v] = '1'
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot
HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(f'{HERE}/calib.json')); P = json.load(open(f'{HERE}/params.json'))
W_, H_, CX, CY = 640, 480, 320.0, 240.0
F = C['f']; RC = Rot.from_rotvec(C['cam_rvec']).as_matrix(); TC = np.array(C['cam_t']); CAMPOS = -RC.T @ TC
lib = ct.CDLL(f'{HERE}/engine.so')
fp = np.ctypeslib.ndpointer(np.float32, flags='C'); ip = np.ctypeslib.ndpointer(np.int32, flags='C'); ci, cf = ct.c_int, ct.c_float
lib.simulate.argtypes = [ci, fp, ci, fp, fp, ci, fp, fp, fp, ci, fp]; lib.simulate.restype = ci
lib.spheres.argtypes = [ci, fp, fp, ip, cf, cf, cf, ci, ci, fp, ip]
lib.triangles.argtypes = [ci, fp, ip, cf, cf, cf, ci, ci, fp, ip]
f32 = lambda a: np.ascontiguousarray(a, np.float32)

# ---------------------------------------------------------------- robot
def fk(q):
    """joints (N,6) -> hand rotation (N,3,3), hand position (N,3)"""
    q = np.atleast_2d(q); N = len(q); w = np.array(C['w']); c = np.array(C['c'])
    T = np.tile(np.eye(3), (N, 1, 1)); t = np.zeros((N, 3))
    for j in range(6):
        Rj = Rot.from_rotvec(q[:, j:j + 1] * w[j]).as_matrix()
        t = t + np.einsum('nij,nj->ni', T, c[j] - np.einsum('nij,j->ni', Rj, c[j]))
        T = T @ Rj
    hand = np.einsum('nij,j->ni', T, np.array(C['p0'])) + t
    return T, hand

def arm_points(q):
    """points on the arm links (for drawing and occlusion)"""
    w = np.array(C['w']); c = np.array(C['c'])
    # joint points in the zero pose, each carried by the links before it
    home = [([0, 0, .03], 0), ([0, 0, .104], 1), ([.02, 0, .104], 1), ([-.244, 0, .104], 2), ([.001, 0, .164], 3), ([.075, 0, .164], 4), ([.14, 0, .164], 6)]
    out = []
    for p, k in home:
        p = np.array(p, float)
        for j in range(k - 1, -1, -1):
            p = Rot.from_rotvec(q[j] * w[j]).apply(p - c[j]) + c[j]
        out.append(p)
    return out

# scoop vertices in the hand frame: back corners A and C, back point B, tip T, keel K
def scoop_vertices():
    v = np.array([[.000, -.056, -.052], [-.044, 0, -.055], [.000, .056, -.052], [.118, 0, -.036], [.012, 0, -.089]])
    v[:, 1] *= P['scoop_w']; return v + [P['scoop_dx'], P['scoop_dy'], P['scoop_dz']]
SCOOP_FACES = [(0, 4, 3), (2, 3, 4), (0, 1, 4), (1, 2, 4)]     # open on top (A B C T)

# ---------------------------------------------------------------- scene
def backproject(u, v, z):
    d = RC.T @ np.array([(u - CX) / F, (v - CY) / F, 1.0]); return CAMPOS + d * (z - CAMPOS[2]) / d[2]

def containers():
    """box and tray from their outlines in the (fixed) camera image and their assumed heights"""
    zr, zf = P['box_rim'], P['box_floor']
    bl, br, fr = backproject(47, 51, zr), backproject(169, 55, zr), backproject(117, 226, zr)
    ex = fr - br; L = np.linalg.norm(ex[:2]); ex = ex / L; yaw = np.arctan2(ex[1], ex[0])
    ey = np.array([-ex[1], ex[0], 0]); wid = abs((br - bl) @ ey)
    cen = (br + fr) / 2 - ey * wid / 2; a, b = L / 2, wid / 2
    box = [cen[0], cen[1], yaw, zf, zr, a - .004, b - .003, a, b, .012, .005]
    tf = P['tray_floor']; th = .034; top = [backproject(*p, tf + th) for p in [(263, 95), (365, 95), (371, 217), (251, 220)]]
    cen = np.mean(top, 0)
    a1 = np.linalg.norm((top[3] + top[2] - top[0] - top[1])[:2]) / 4; b1 = np.linalg.norm((top[1] + top[2] - top[0] - top[3])[:2]) / 4
    tray = [cen[0], cen[1], 0.0, tf, tf + th, a1 - .007, b1 - .006, a1, b1, .018, .005]
    return f32([box, tray])

def container_mesh(b, outer=False):
    cx, cy, yaw, z0, z1, a0, b0, a1, b1, rc, t = [float(v) for v in b]; c, s = np.cos(yaw), np.sin(yaw)
    def ring(a, bb, z):
        out = []
        for sx, sy, ang in [(1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)]:
            for th in np.radians(ang + np.linspace(0, 90, 6)):
                u, v = sx * (a - rc) + rc * np.cos(th), sy * (bb - rc) + rc * np.sin(th)
                out.append([cx + c * u - s * v, cy + s * u + c * v, z])
        return np.array(out)
    rings = [ring(a0, b0, z0), ring(a1, b1, z1), ring(a1 + t, b1 + t, z1), ring(a0 + t, b0 + t, z0)]
    tris, part = [], []
    for k in range(3):
        A, B = rings[k], rings[k + 1]
        for i in range(len(A)):
            j = (i + 1) % len(A); tris += [[A[i], A[j], B[j]], [A[i], B[j], B[i]]]; part += [k, k]
    m = rings[0].mean(0)
    for i in range(len(rings[0])): tris.append([m, rings[0][i], rings[0][(i + 1) % len(rings[0])]]); part.append(3)
    return np.array(tris), np.array(part)

def fill(b, level, rng, tx=0.0, ty=0.0):
    cx, cy, yaw, z0, z1, a0, b0, a1, b1 = [float(v) for v in b[:9]]; r = P['r']; d = 2.02 * r; out = []
    c, s = np.cos(yaw), np.sin(yaw); z = z0 + r; k = 0
    while z < level + .03:
        f = np.clip((z - z0) / (z1 - z0), 0, 1); a, bb = a0 + (a1 - a0) * f - r, b0 + (b1 - b0) * f - r
        for u in np.arange(-a + (k % 2) * r * .7, a, d):
            for v in np.arange(-bb + (k % 2) * r * .7, bb, d):
                if z <= level + tx * u / a + ty * v / bb:
                    j = rng.uniform(-.25, .25, 3) * r
                    out.append([cx + c * u - s * v + j[0], cy + s * u + c * v + j[1], z + j[2] * .3])
        z += d * .9; k += 1
    return out

def initial_tray(box, mask, rng):
    """peas already in the tray in the first frame: two layers under the masked pixels"""
    z = float(box[3]) + P['r']; d = 2 * P['r']; ys, xs = np.nonzero(mask[:, 215:]); xs = xs + 215
    if len(xs) < 150: return []
    pts = np.array([backproject(u, v, z + d) for u, v in zip(xs, ys)])
    cells = {}
    for p in pts: k = tuple((p[:2] // d).astype(int)); cells[k] = cells.get(k, 0) + 1
    return [[(i + .5) * d, (j + .5) * d, z + layer * d] for (i, j), n in cells.items() if n > 25 for layer in (0, 1)]

def parvec(table, eps=None):
    return f32([P['r'], P['dt'], P['mu'], P['mu_scoop'], P['mu_wall'], P['th'], table, P['eps'] if eps is None else eps, P['damp'], P['max_depen']])

def run(pos, Rm, Om, verts, boxes, every):
    tri = f32([[verts[i] for i in face] for face in SCOOP_FACES]).reshape(-1)
    n, ns = len(pos), len(Om); nf = ns // every
    out = np.zeros((nf, n, 3), np.float32)
    lib.simulate(n, pos, ns, f32(Rm.reshape(ns, 9)), f32(Om), len(SCOOP_FACES), tri, boxes.reshape(-1).copy(order='C'),
                 parvec(P['table_z']), every, out.reshape(-1) if nf else np.zeros(1, np.float32))
    return out

def simulate(rob, first_mask, log=False):
    """returns particle positions per frame (frames,n,3), containers, hand rotations and positions per frame"""
    t = rob['t']; q = rob['joints']; T = len(t); rng = np.random.default_rng(P['seed'])
    boxes = containers(); verts = scoop_vertices()
    pts = fill(boxes[0], P['box_level'], rng, P['box_tilt_x'], P['box_tilt_y']) + initial_tray(boxes[1], first_mask, rng)
    pos = f32(pts).copy()
    # let the start state settle under gravity (scoop held still at its first pose)
    R0, o0 = fk(q[:1]); ns = int(P['settle'] / P['dt'])
    run(pos, np.repeat(R0, ns, 0), np.repeat(o0, ns, 0), verts, boxes, ns)
    sub = max(1, int(round(float(np.median(np.diff(t))) / P['dt']))) if T > 1 else 1
    dtf = float(np.median(np.diff(t))) / sub
    old = P['dt']; P['dt'] = dtf
    tq = np.concatenate([np.linspace(t[k - 1], t[k], sub + 1)[1:] for k in range(1, T)])
    qs = np.stack([np.interp(tq, t, q[:, j]) for j in range(6)], 1)
    Rm, Om = fk(qs)
    first = pos.copy()
    states = np.concatenate([first[None], run(pos, Rm, Om, verts, boxes, sub)])
    P['dt'] = old
    Rf, Of = fk(q)
    return states, boxes, Rf, Of

def grams(states, boxes):
    b = boxes[1]; d = states - [b[0], b[1], 0]
    inside = (np.abs(d[..., 0]) < b[7] + .004) & (np.abs(d[..., 1]) < b[8] + .004) & (d[..., 2] < b[4] + .02) & (d[..., 2] > b[3] - .004)
    return inside.sum(1) * P['mass']

# ---------------------------------------------------------------- masks
def to_cam(x): return f32(np.asarray(x) @ RC.T + TC)

def capsule(a, b, r, step=.006):
    n = int(np.linalg.norm(b - a) / step) + 2
    return a + (b - a) * np.linspace(0, 1, n)[:, None], np.full(n, r)

def arm_spheres(q):
    p = arm_points(q); rad = [.045, .038, .032, .03, .028, .03]
    S = [capsule(p[i], p[i + 1], rad[i]) for i in range(6)]
    return np.concatenate([s[0] for s in S]), np.concatenate([s[1] for s in S])

class Masker:
    def __init__(self, boxes, region):
        self.region = region > 0
        self.z0 = np.full((H_, W_), 1e9, np.float32); self.id0 = np.zeros((H_, W_), np.int32)
        for b in boxes:     # container walls hide peas behind them
            tri, part = container_mesh(b); keep = (part == 1) | (part == 2)
            tc = to_cam(tri[keep].reshape(-1, 3))
            lib.triangles(int(keep.sum()), tc.reshape(-1), np.full(int(keep.sum()), 4, np.int32), F, CX, CY, W_, H_, self.z0, self.id0)
        self.verts = scoop_vertices()

    def frame(self, x, q, R, o):
        z = self.z0.copy(); idm = self.id0.copy()
        V = o + self.verts @ R.T
        tri = to_cam(np.array([V[list(f)] for f in SCOOP_FACES]).reshape(-1, 3))
        lib.triangles(len(SCOOP_FACES), tri.reshape(-1), np.full(len(SCOOP_FACES), 2, np.int32), F, CX, CY, W_, H_, z, idm)
        ap, ar = arm_spheres(q)
        lib.spheres(len(ap), to_cam(ap).reshape(-1), f32(ar), np.full(len(ap), 3, np.int32), F, CX, CY, W_, H_, z, idm)
        n = len(x)
        lib.spheres(n, to_cam(x).reshape(-1), np.full(n, P['r'] * P['vis'], np.float32), np.ones(n, np.int32), F, CX, CY, W_, H_, z, idm)
        m = (idm == 1).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return (m > 0) & self.region & ((idm == 1) | (idm == 0) | (idm == 4))

def main(IN, OUT, render=False):
    cv2.setNumThreads(1); os.makedirs(OUT, exist_ok=True)
    rob = dict(np.load(f'{IN}/robot.npz'))
    region = cv2.imread(f'{IN}/region.png', 0); first_mask = cv2.imread(f'{IN}/mask_peas.png', 0)
    states, boxes, Rf, Of = simulate(rob, first_mask)
    M = Masker(boxes, region)
    masks = np.array([M.frame(states[k], rob['joints'][k], Rf[k], Of[k]) for k in range(len(rob['t']))])
    np.savez_compressed(f'{OUT}/masks.npz', peas=masks)
    np.savez_compressed(f'{OUT}/scale.npz', grams=grams(states, boxes).astype(float))
    if render:
        import render as rd
        rd.render(IN, OUT, rob, states, boxes, Rf, Of)

if __name__ == '__main__':
    a = [s for s in sys.argv[1:] if not s.startswith('--')]
    main(a[0], a[1], '--render' in sys.argv)
