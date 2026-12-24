"""Granular simulator of the pea-scooping scene.  python sim.py IN OUT [--render]"""
import os, sys, ctypes as ct, subprocess, tempfile, json, time
import numpy as np, cv2
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------- calibration (fitted on dev videos) ----------------
# camera: focal length, rotation vector, translation (base frame -> camera)
CAM_F = 464.757
CAM_R = R.from_rotvec([1.952326, 1.958027, -0.521765]).as_matrix()
CAM_T = np.array([-0.224948, -0.405660, 0.740367])
# scoop vertices in the hand frame: tip, left, right, bottom-back
SCOOP = np.array([[0.159269, 0.001816, -0.033804], [0.039188, -0.062926, -0.037771],
                  [0.038552, 0.062674, -0.040647], [0.041887, 0.002566, -0.097424]])
AXES = np.array([[0,0,1],[0,1,0],[0,-1,0],[0,-1,0],[0,0,-1],[1,0,0.]])
# a point on each joint axis and the hand point, at zero angles (reproduces robot.npz 'hand')
PTS = np.array([[0,0,0.],[0.02,0,0.104],[-0.244,0,0.104],[0.001,0,0.164],[0.075,0,0.3696],[0.1,0,0.164]])
HAND0 = np.array([0.245, 0, 0.164])

# ---------------- physical and scene parameters ----------------
PARAMS = dict(
    d=0.0084, d_var=0.08, dt=0.002, iters=2, mu_s=0.5, mu_k=0.45, mu_scoop=0.35, mu_box=0.2,
    th=0.0012, sleep=0.0, omega=1.0, surf=0.044, slope_x=0.0, slope_y=0.0,
    table=-0.070, box=[0.212, 0.459, -0.113, 0.025], box_floor=-0.065, box_rim=0.040, box_top=0.058, box_rc=0.012,
    tray=[0.262, 0.455, 0.156, 0.284], tray_floor=-0.015, tray_rim=0.035, tray_rc=0.025, tray_taper=0.005,
    wall=0.004, grams_per=0.33, scoop_dz=-0.018, scoop_dx=0.0, scoop_dy=0.0, grow=1.25, seed=1)

class Box(ct.Structure):
    _fields_ = [(k, ct.c_float) for k in "x0 x1 y0 y1 rc zf zr w taper mu".split()]
class Par(ct.Structure):
    _fields_ = [(k, ct.c_float) for k in "dt g mu_s mu_k mu_scoop th sleep omega zt mu_table".split()] + [("iters", ct.c_int)]

def build():
    """Load the C engine; the shipped binary, or compiled from engine.c if it does not load."""
    so = os.path.join(HERE, "engine.so")
    try:
        lib = ct.CDLL(so)
    except OSError:
        so = os.path.join(tempfile.mkdtemp(), "engine.so")
        subprocess.check_call(["gcc", "-O3", "-march=x86-64-v3", "-ffast-math", "-shared", "-fPIC",
                               os.path.join(HERE, "engine.c"), "-o", so, "-lm"])
        lib = ct.CDLL(so)
    return lib

def P(a): return a.ctypes.data_as(ct.c_void_p)

def fk(J):
    """joints (n,6) -> hand rotation (n,3,3), position (n,3), per-link rotations and joint points."""
    n = len(J); M = np.tile(np.eye(3), (n,1,1)); t = np.zeros((n,3)); chain = []
    for i in range(6):
        Ri = R.from_rotvec(AXES[i]*J[:, i:i+1]).as_matrix()
        ti = PTS[i] - Ri @ PTS[i]
        t = t + np.einsum('nij,nj->ni', M, ti); M = M @ Ri
        nxtp = PTS[i+1] if i < 5 else HAND0
        chain.append((np.einsum('nij,j->ni', M, PTS[i]) + t, np.einsum('nij,j->ni', M, nxtp) + t))
    return M, M @ HAND0 + t, chain

def scoop_local(p):
    return SCOOP + [p['scoop_dx'], p['scoop_dy'], p['scoop_dz']]

def scoop_tris(V):
    T, L, Rr, B = V
    return np.array([[T, L, B], [T, B, Rr], [L, Rr, B]])

def boxes_of(p):
    w = p['wall']
    return (Box*2)(
        Box(*p['box'], p['box_rc'], p['box_floor'], p['box_top'], w, 0.0, p['mu_box']),
        Box(*p['tray'], p['tray_rc'], p['tray_floor'], p['tray_rim'], w, p['tray_taper'], p['mu_box']))

def init_particles(p):
    rng = np.random.default_rng(p['seed'])
    d = p['d']; x0, x1, y0, y1 = p['box']
    s = d*1.01
    xs = np.arange(x0 + d/2 + 0.001, x1 - d/2, s); ys = np.arange(y0 + d/2 + 0.001, y1 - d/2, s)
    zs = np.arange(p['box_floor'] + d/2, p['surf'] + 0.05, s*0.93)
    pts = []
    for k, z in enumerate(zs):
        X, Y = np.meshgrid(xs, ys, indexing='ij')
        q = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)
        q[:, :2] += rng.uniform(-0.3, 0.3, (len(q), 2))*d*0.3
        top = p['surf'] + p['slope_x']*(q[:, 0]-(x0+x1)/2) + p['slope_y']*(q[:, 1]-(y0+y1)/2)
        pts.append(q[q[:, 2] <= top])
    q = np.concatenate(pts)
    r = (d/2)*(1 + p['d_var']*rng.uniform(-1, 1, len(q)))
    return q.astype(np.float32), r.astype(np.float32)

def pose_array(M, pos):
    return np.concatenate([M.reshape(-1, 9), pos], 1).astype(np.float32)

def simulate(lib, p, t, joints, verbose=False, budget=None):
    q, r = init_particles(p); n = len(q)
    x = np.zeros((n, 4), np.float32); v = np.zeros((n, 4), np.float32); x[:, :3] = q
    V = scoop_local(p); tris = scoop_tris(V).astype(np.float32).reshape(-1, 9)
    back = (V[1] + V[2])/2
    caps = np.array([[0.0, 0, -0.02, *(back*[1, 1, 1]), 0.014], [-0.06, 0, 0, 0.0, 0, -0.02, 0.028]], np.float32)
    boxes = boxes_of(p)
    par = Par(p['dt'], 9.81, p['mu_s'], p['mu_k'], p['mu_scoop'], p['th'], p['sleep'], p['omega'], p['table'], 0.5, int(p['iters']))
    def run(poses, dt):
        ns = len(poses) - 1; par.dt = dt
        lib.simulate(ct.c_int(n), P(x), P(v), P(r), ct.c_int(ns), P(poses), ct.c_int(len(tris)), P(tris),
                     ct.c_int(len(caps)), P(caps), ct.c_int(2), boxes, ct.byref(par), ct.c_int(0), None)
    M0, p0, _ = fk(joints[:1])
    run(np.repeat(pose_array(M0, p0), 251, 0), p['dt'])            # settle, robot at rest
    out = np.zeros((len(t), n, 3), np.float32); out[0] = x[:, :3]
    # robot motion interpolated to every substep (joint space)
    sub = [max(1, int(round((t[k+1]-t[k])/p['dt']))) for k in range(len(t)-1)]
    t0 = time.time(); total = sum(sub); done = 0; level = 0
    for k, ns in enumerate(sub):
        # safety net on a slow or loaded machine: coarser solver if the run would miss the time limit
        if budget and k > 20 and level < 2:
            el = time.time() - t0
            if el/done*(total - done) + el > budget:
                level += 1; par.iters = 1; t0 = time.time(); budget -= el; total -= done; done = 0
                if level == 2:
                    sub[k:] = [max(1, int(round(n*0.75))) for n in sub[k:]]; total = sum(sub[k:]); ns = sub[k]
        done += ns
        a = (np.arange(ns+1)/ns)[:, None]
        M, pos, _ = fk(joints[k]*(1-a) + joints[k+1]*a)
        run(pose_array(M, pos), float((t[k+1]-t[k])/ns))
        out[k+1] = x[:, :3]
        if verbose and k % 50 == 0: print(k, round(time.time()-t0, 1), in_tray(p, out[k+1]).sum(), flush=True)
    return out, r

def in_tray(p, X):
    x0, x1, y0, y1 = p['tray']
    return ((X[..., 0] > x0-0.004) & (X[..., 0] < x1+0.004) & (X[..., 1] > y0-0.004) & (X[..., 1] < y1+0.004)
            & (X[..., 2] < p['tray_rim']+0.015) & (X[..., 2] > p['tray_floor']-0.01))

# ---------------- rendering ----------------
def quad(a, b, c, d): return [[a, b, c], [a, c, d]]

def cuboid(x0, x1, y0, y1, z0, z1):
    c = lambda i, j, k: [(x0, x1)[i], (y0, y1)[j], (z0, z1)[k]]
    out = []
    for i in (0, 1): out += quad(c(i,0,0), c(i,1,0), c(i,1,1), c(i,0,1))
    for j in (0, 1): out += quad(c(0,j,0), c(1,j,0), c(1,j,1), c(0,j,1))
    for k in (0, 1): out += quad(c(0,0,k), c(1,0,k), c(1,1,k), c(0,1,k))
    return out

def rounded_loop(x0, x1, y0, y1, rc):
    pts = []
    for cx, cy, a0 in [(x1-rc, y1-rc, 0), (x0+rc, y1-rc, 90), (x0+rc, y0+rc, 180), (x1-rc, y0+rc, 270)]:
        for a in np.linspace(a0, a0+90, 6):
            pts.append([cx + rc*np.cos(np.radians(a)), cy + rc*np.sin(np.radians(a))])
    return np.array(pts)

def container_tris(b, rc, zf, zr, w, taper):
    """floor, inner wall, outer wall, rim as triangles; returns list of (tris, shade)."""
    x0, x1, y0, y1 = b
    top = rounded_loop(x0, x1, y0, y1, rc)
    bot = rounded_loop(x0+taper, x1-taper, y0+taper, y1-taper, rc)
    out_t = rounded_loop(x0-w, x1+w, y0-w, y1+w, rc+w)
    out_b = rounded_loop(x0-w+taper, x1+w-taper, y0-w+taper, y1+w-taper, rc+w)
    z3 = lambda l, z: np.c_[l, np.full(len(l), z)]
    T, Bt, OT, OB = z3(top, zr), z3(bot, zf), z3(out_t, zr), z3(out_b, zf-w)
    groups = []
    c = Bt.mean(0)
    groups.append(([[c, Bt[i], Bt[(i+1) % len(Bt)]] for i in range(len(Bt))], 1.0))
    for i in range(len(T)):
        j = (i+1) % len(T)
        nx, ny = top[i] - top.mean(0)
        sh = 0.78 + 0.14*np.cos(np.arctan2(ny, nx) - 2.2)
        groups.append((quad(Bt[i], Bt[j], T[j], T[i]), sh))
        groups.append((quad(OB[i], OB[j], OT[j], OT[i]), 1.72 - sh - 0.08))
        groups.append((quad(T[i], T[j], OT[j], OT[i]), 1.12))
    return groups

def tube(a, b, rad, n=10):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a; L = np.linalg.norm(d)
    if L < 1e-6: d = np.array([0, 0, 1.]); L = 1
    d = d/np.linalg.norm(d)
    u = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.9 else [1, 0, 0]); u /= np.linalg.norm(u); w = np.cross(d, u)
    ring = [rad*(np.cos(s)*u + np.sin(s)*w) for s in np.linspace(0, 2*np.pi, n+1)]
    groups = []
    for i in range(n):
        sh = 0.65 + 0.4*max(0, (ring[i]/rad) @ np.array([0.2, -0.3, 0.93]))
        groups.append((quad(a+ring[i], a+ring[i+1], b+ring[i+1], b+ring[i]) + [[a, a+ring[i], a+ring[i+1]], [b, b+ring[i], b+ring[i+1]]], sh))
    return groups

class Mesh:
    def __init__(self): self.t = []; self.c = []; self.i = []
    def add(self, tris, color, ident):
        tris = np.asarray(tris, float).reshape(-1, 3, 3)
        self.t.append(tris); self.c.append(np.tile(np.clip(color, 0, 255), (len(tris), 1))); self.i.append(np.full(len(tris), ident))
    def groups(self, groups, color, ident):
        for t, s in groups: self.add(t, np.asarray(color)*s, ident)
    def done(self):
        return (np.concatenate(self.t), np.concatenate(self.c).astype(np.uint8), np.concatenate(self.i).astype(np.uint8))

def static_mesh(p, colors):
    m = Mesh()
    bx = container_tris(p['box'], p['box_rc'], p['box_floor'], p['box_rim'], p['wall'], 0.0)
    m.groups(bx, colors['box'], 1)
    ty = container_tris(p['tray'], p['tray_rc'], p['tray_floor'], p['tray_rim'], p['wall'], p['tray_taper'])
    m.groups(ty, colors['tray'], 2)
    return m

def scoop_mesh(m, p, M, pos, chain, k, color=(38, 42, 36), edges=True):
    V = scoop_local(p) @ M.T + pos
    T, L, Rr, B = V
    for tri, s, inner in [([T, L, B], 1.0, L), ([T, B, Rr], 1.25, Rr), ([L, Rr, B], 0.8, B)]:
        m.add([tri], np.array(color)*s, 3)
    for a, b in [(T, L), (T, Rr), (L, Rr), (T, B), (L, B), (Rr, B)] if edges else []:
        m.groups(tube(a, b, 0.0017, 5), np.array(color)*1.6, 3)
    # handle and arm
    back = (L + Rr)/2
    hand = pos + M @ np.array([0.0, 0, -0.02])
    m.groups(tube(hand, back, 0.011), (185, 185, 180), 4)
    m.groups(tube(pos + M @ np.array([-0.06, 0, 0.0]), hand, 0.028), (60, 60, 62), 4)
    pts = [c[0][k] for c in chain] + [chain[-1][1][k]]
    m.groups(tube([0, 0, p['table']], [0, 0, 0.104], 0.045), (55, 55, 58), 4)
    cols = [(60,60,62), (200,200,195), (195,195,190), (60,60,62), (190,190,186), (60,60,62)]
    rads = [0.035, 0.030, 0.028, 0.025, 0.025, 0.022]
    for i in range(5):
        a, b = chain[i][0][k], chain[i+1][0][k]
        m.groups(tube(a, b, rads[i+1]), cols[i+1], 4)

class View:
    def __init__(self, Rm, T, f): self.R, self.T, self.f = Rm, T, f
    def cam(self, X): return X @ self.R.T + self.T
    def proj(self, X):
        c = self.cam(np.asarray(X, float)); return self.f*c[..., :2]/c[..., 2:] + [320, 240]

MAIN = View(CAM_R, CAM_T, CAM_F)

def look_at(eye, target, f):
    z = np.array(target, float) - eye; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); y = np.cross(z, x)
    Rm = np.vstack([x, y, z]); return View(Rm, -Rm @ eye, f)

def rtris(lib, view, mesh, depth, img, ident):
    t, c, i = mesh
    tc = view.cam(t.reshape(-1, 3)).astype(np.float32).reshape(-1, 9)
    lib.raster_tris(ct.c_int(len(t)), P(tc), P(c), P(i), ct.c_float(view.f), ct.c_int(640), ct.c_int(480),
                    P(depth), None if img is None else P(img), P(ident))

def rspheres(lib, view, X, r, col, grow, depth, img, ident):
    c = view.cam(X).astype(np.float32)
    L = np.array([-0.4, -0.5, -0.7], np.float32)
    lib.raster_spheres(ct.c_int(len(c)), P(c), P(r), P(col), ct.c_float(grow), P(L), ct.c_float(view.f),
                       ct.c_int(640), ct.c_int(480), P(depth), None if img is None else P(img), P(ident))

def buffers():
    return np.full((480, 640), 1e9, np.float32), np.zeros((480, 640), np.uint8)

def masks_of(lib, p, X, r, M, pos, chain, region):
    st = static_mesh(p, dict(box=(200,200,200), tray=(200,30,30))).done()
    d0, i0 = buffers(); rtris(lib, MAIN, st, d0, None, i0)
    col = np.zeros((X.shape[1], 3), np.uint8)
    out = np.zeros((len(X), 480, 640), bool); k3 = np.ones((3, 3), np.uint8)
    for k in range(len(X)):
        d, i = d0.copy(), i0.copy()
        m = Mesh(); scoop_mesh(m, p, M[k], pos[k], chain, k, edges=False)
        rtris(lib, MAIN, m.done(), d, None, i)
        rspheres(lib, MAIN, X[k], r, col, p['grow'], d, None, i)
        a = cv2.morphologyEx((i == 255).astype(np.uint8), cv2.MORPH_CLOSE, k3)
        out[k] = (a > 0) & region
    return out

# ---------------- videos ----------------
class Writer:
    def __init__(self, path):
        import imageio_ffmpeg
        self.w = imageio_ffmpeg.write_frames(path, (640, 480), fps=10, quality=7, macro_block_size=8,
                                             ffmpeg_log_level='error', output_params=['-threads', '1'])
        self.w.send(None)
    def __call__(self, rgb): self.w.send(np.ascontiguousarray(rgb))
    def close(self): self.w.close()

def table_mesh(p, first, mean_col):
    """Table plane textured with the first frame (objects above the table painted out)."""
    tex = first.copy()
    hole = np.zeros((480, 640), np.uint8)
    for b, zr in [(p['box'], p['box_rim']), (p['tray'], p['tray_rim'])]:
        c = np.array([[x, y, z] for x in (b[0]-0.012, b[1]+0.012) for y in (b[2]-0.012, b[3]+0.012) for z in (p['table'], zr)])
        cv2.fillConvexPoly(hole, cv2.convexHull(MAIN.proj(c).astype(np.int32)), 255)
    cv2.fillConvexPoly(hole, np.array([[0,0],[200,0],[150,60],[0,130]]), 255)
    tex[hole > 0] = mean_col
    xs = np.linspace(-0.05, 0.85, 181); ys = np.linspace(-0.3, 0.55, 171)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    G = np.stack([X, Y, np.full(X.shape, p['table'] - 0.001)], -1)
    uv = MAIN.proj((G[:-1, :-1] + G[1:, 1:])/2)
    u = uv[..., 0].astype(int); v = uv[..., 1].astype(int)
    inside = (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
    col = np.where(inside[..., None], tex[np.clip(v, 0, 479), np.clip(u, 0, 639)], np.array(mean_col)*0.6)
    a, b, c, d = G[:-1, :-1], G[1:, :-1], G[1:, 1:], G[:-1, 1:]
    t = np.concatenate([np.stack([a, b, c], -2), np.stack([a, c, d], -2)]).reshape(-1, 3, 3)
    c2 = np.concatenate([col, col]).reshape(-1, 3)
    return (t, c2.astype(np.uint8), np.zeros(len(t), np.uint8))

def merge(*m): return tuple(np.concatenate([a[i] for a in m]) for i in range(3))

def render(lib, p, X, r, M, pos, chain, first, maskp, out):
    rng = np.random.default_rng(3)
    pc = np.median(first[maskp], 0) if maskp.any() else np.array([190, 140, 80.])
    col = np.clip(pc*1.38*rng.uniform(0.82, 1.18, (X.shape[1], 1)), 0, 255).astype(np.uint8)
    def med(x0, x1, y0, y1): return np.median(first[y0:y1, x0:x1].reshape(-1, 3), 0)
    table = med(300, 420, 300, 380)
    colors = dict(box=med(125, 150, 185, 235), tray=med(285, 340, 130, 200))
    st = static_mesh(p, colors)
    # pixels hidden by the scoop (and its handle) in the first frame; painted out of the table texture
    m = Mesh(); scoop_mesh(m, p, M[0], pos[0], chain, 0)
    d2, i2 = buffers(); rtris(lib, MAIN, m.done(), d2, None, i2)
    hole = cv2.dilate((i2 > 0).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    tab = table_mesh(p, cv2.inpaint(first, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA), table)
    # other fixed things seen in the scene: the scale under the tray and the box of electronics
    x0, x1, y0, y1 = p['tray']
    extra = Mesh()
    extra.add(cuboid(x0+0.02, x1-0.02, y0+0.015, y1-0.015, p['table'], p['tray_floor']-p['wall']-0.001), (70, 68, 66), 5)
    def on(u, v, z):
        C = -CAM_R.T @ CAM_T; dr = CAM_R.T @ [(u-320)/CAM_F, (v-240)/CAM_F, 1]
        return C + dr*(z-C[2])/dr[2]
    zc = p['table'] + 0.07
    top = [on(463, 98, zc), on(560, 92, zc), on(608, 198, zc), on(510, 205, zc)]
    low = [np.array([q[0], q[1], p['table']]) for q in top]
    extra.add(quad(*top), med(520, 560, 130, 170), 5)
    for i in range(4):
        extra.add(quad(low[i], low[(i+1) % 4], top[(i+1) % 4], top[i]), med(520, 560, 130, 170)*0.6, 5)
    scene_static = merge(st.done(), extra.done())
    d_s, i_s = buffers(); img_s = np.zeros((480, 640, 3), np.uint8)
    rtris(lib, MAIN, scene_static, d_s, img_s, i_s)

    # background plate for the recorded camera: the first frame with the moving things removed
    d, i = buffers(); plate_geo = np.zeros((480, 640, 3), np.uint8)
    rtris(lib, MAIN, merge(tab, scene_static), d, plate_geo, i)
    inner = np.zeros((480, 640), np.uint8)
    b = p['box']; loop = rounded_loop(*b, p['box_rc'])
    cv2.fillPoly(inner, [MAIN.proj(np.c_[loop, np.full(len(loop), p['box_rim'])]).astype(np.int32)], 1)
    bx = p['box']
    hull = np.zeros((480, 640), np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(MAIN.proj(np.array([[x, y, z] for x in bx[:2] for y in bx[2:]
                       for z in (p['box_floor'], p['box_rim'])])).astype(np.int32)), 1)
    # outside the box: fill what the scoop hid from the surrounding pixels; inside: the simulated box
    plate = cv2.inpaint(first, (hole & (hull == 0)).astype(np.uint8), 5, cv2.INPAINT_TELEA)
    fill = (inner > 0) | maskp | (hole & (hull > 0))
    plate[fill] = plate_geo[fill]

    cam_w = Writer(os.path.join(out, 'camera.mp4'))
    # a clearly different viewpoint: from the tray side, lower
    nv = look_at(np.array([0.80, 0.50, 0.33]), [0.31, 0.06, -0.02], 560)
    d_n, i_n = buffers(); img_n = np.zeros((480, 640, 3), np.uint8); img_n[:] = (35, 35, 38)
    rtris(lib, nv, merge(tab, scene_static), d_n, img_n, i_n)
    nov_w = Writer(os.path.join(out, 'novel.mp4'))
    for k in range(len(X)):
        m = Mesh(); scoop_mesh(m, p, M[k], pos[k], chain, k); m = m.done()
        d, i = d_s.copy(), np.zeros((480, 640), np.uint8); img = img_s.copy()
        rtris(lib, MAIN, m, d, img, i)
        rspheres(lib, MAIN, X[k], r, col, 1.1, d, img, i)
        f = plate.copy(); sel = i > 0; f[sel] = img[sel]
        cam_w(f)
        d, i, img = d_n.copy(), i_n.copy(), img_n.copy()
        rtris(lib, nv, m, d, img, i)
        rspheres(lib, nv, X[k], r, col, 1.08, d, img, i)
        nov_w(img)
    cam_w.close(); nov_w.close()

def main():
    start = time.time()
    a = [s for s in sys.argv[1:] if not s.startswith('--')]
    IN, OUT = a[0], a[1]; os.makedirs(OUT, exist_ok=True)
    p = dict(PARAMS)
    cv2.setNumThreads(1)
    lib = build()
    rz = np.load(os.path.join(IN, 'robot.npz'))
    t, J = rz['t'].astype(float), rz['joints'].astype(float)
    region = cv2.imread(os.path.join(IN, 'region.png'), 0) > 0
    X, r = simulate(lib, p, t, J, budget=(330 if '--render' in sys.argv else 130) - (time.time() - start))
    M, pos, chain = fk(J)
    masks = masks_of(lib, p, X, r, M, pos, chain, region)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), peas=masks)
    np.savez(os.path.join(OUT, 'scale.npz'), grams=(in_tray(p, X).sum(1)*p["grams_per"]*(p["d"]/0.0076)**3).astype(float))
    if '--render' in sys.argv:
        first = cv2.cvtColor(cv2.imread(os.path.join(IN, 'first.png')), cv2.COLOR_BGR2RGB)
        maskp = cv2.imread(os.path.join(IN, 'mask_peas.png'), 0) > 0
        render(lib, p, X, r, M, pos, chain, first, maskp, OUT)

if __name__ == '__main__':
    main()
