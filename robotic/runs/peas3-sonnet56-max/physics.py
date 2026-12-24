"""Initial bed, walls and the time loop around the DEM library (dem.cpp)."""
import ctypes
import os
import subprocess
import tempfile
import time

import numpy as np

import scene

HERE = os.path.dirname(os.path.abspath(__file__))


def load_lib(name, src):
    """Load the shipped binary; rebuild it from source if it does not load."""
    path = os.path.join(HERE, name)
    try:
        return ctypes.CDLL(path)
    except OSError:
        out = os.path.join(tempfile.mkdtemp(), name)
        subprocess.check_call(['g++', '-O3', '-march=native', '-ffast-math', '-fPIC', '-shared',
                               '-o', out, os.path.join(HERE, src)])
        return ctypes.CDLL(out)


fp = np.ctypeslib.ndpointer(np.float32, flags='C')
ip = np.ctypeslib.ndpointer(np.int32, flags='C')

DEFAULTS = dict(dt=5.2e-4, kn=200.0, kt_ratio=0.4, restitution=0.25, mu_pp=0.55, mu_roll=0.12,
                v_sleep=0.007, v_wake=0.02, sleep_time=0.06, skin=0.002, scoop_margin=0.006,
                mu_scoop=0.35, mu_box=0.45, mu_tray=0.55, mu_table=0.6, scoop_half=0.001)


class Dem:
    def __init__(self, pos, rad, p):
        L = load_lib('libdem.so', 'dem.cpp')
        L.dem_create.restype = ctypes.c_void_p
        L.dem_create.argtypes = [ctypes.c_int, fp, fp, fp]
        L.dem_add_walls.argtypes = [ctypes.c_void_p, ctypes.c_int, ip, fp, fp, fp, ctypes.c_int]
        L.dem_run.argtypes = [ctypes.c_void_p, ctypes.c_int, fp, ctypes.c_int]
        L.dem_get.argtypes = [ctypes.c_void_p, fp, ctypes.c_void_p]
        L.dem_destroy.argtypes = [ctypes.c_void_p]
        L.dem_set_region.argtypes = [ctypes.c_void_p, ctypes.c_int, fp]
        L.dem_set_step.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
        self.L, self.n = L, len(pos)
        par = np.array([p['dt'], p['kn'], p['kt_ratio'], p['restitution'], scene.PEA['density'], p['mu_pp'],
                        p['mu_roll'], p['v_sleep'], p['v_wake'], p['sleep_time'], p['skin'],
                        p['scoop_margin']], np.float32)
        self.h = L.dem_create(self.n, np.ascontiguousarray(pos, np.float32),
                              np.ascontiguousarray(rad, np.float32), par)

    def walls(self, polys, mu, half, moving=False):
        nv = np.array([len(q) for q in polys], np.int32)
        v = np.zeros((len(polys), 12), np.float32)
        for i, q in enumerate(polys):
            v[i, :3 * len(q)] = np.ravel(q)
        self.L.dem_add_walls(self.h, len(polys), nv, v, np.array(mu, np.float32),
                             np.full(len(polys), half, np.float32) if np.isscalar(half) else np.array(half, np.float32),
                             int(moving))

    def region(self, planes):
        self.L.dem_set_region(self.h, len(planes), np.ascontiguousarray(planes, np.float32))

    def step_size(self, dt, v_sleep):
        self.L.dem_set_step(self.h, dt, v_sleep)

    def run(self, nsteps, knots, spk):
        self.L.dem_run(self.h, nsteps, np.ascontiguousarray(knots, np.float32), spk)

    def get(self):
        pos = np.zeros((self.n, 3), np.float32)
        act = np.zeros(self.n, np.uint8)
        self.L.dem_get(self.h, pos, act.ctypes.data_as(ctypes.c_void_p))
        return pos, act

    def close(self):
        self.L.dem_destroy(self.h)


def static_walls(p):
    """Box, tray and table as convex polygons."""
    polys, mu = [], []
    for (top, bot), m in ((scene.box_inner(), p['mu_box']), (scene.tray_inner(), p['mu_tray'])):
        polys.append(bot)
        mu.append(m)
        for i in range(4):
            j = (i + 1) % 4
            polys.append(np.array([bot[i], bot[j], top[j], top[i]]))
            mu.append(m)
    z = scene.TABLE_Z
    polys.append(np.array([[0, -0.34, z], [0.74, -0.34, z], [0.74, 0.49, z], [0, 0.49, z]]))
    mu.append(p['mu_table'])
    return polys, mu


def wake_region(side=0.008, above=0.03):
    """Half spaces enclosing the scoop and the heap it can carry (zero-pose frame)."""
    c = (scene.SCOOP_B + scene.SCOOP_F + scene.SCOOP_L + scene.SCOOP_R) / 4
    inner = (c + scene.SCOOP_M) / 2
    planes = []
    for a, b, d in scene.SCOOP_FACES:
        n = np.cross(b - a, d - a)
        n /= np.linalg.norm(n)
        if (inner - a) @ n > 0:
            n = -n
        planes.append([*n, n @ a + side])
    up = c - scene.SCOOP_M
    n = np.cross(scene.SCOOP_F - scene.SCOOP_B, scene.SCOOP_R - scene.SCOOP_L)
    n /= np.linalg.norm(n)
    if n @ up < 0:
        n = -n
    planes.append([*n, n @ c + above])
    return np.array(planes)


def pose_of(q):
    R, t = scene.fk(q)
    return np.concatenate([R.ravel(), t])


def joint_interp(J, i, u):
    """Catmull-Rom through the recorded joint angles, between rows i and i+1."""
    n = len(J)
    p0, p1, p2, p3 = J[max(i - 1, 0)], J[i], J[min(i + 1, n - 1)], J[min(i + 2, n - 1)]
    m1, m2 = 0.5 * (p2 - p0), 0.5 * (p3 - p1)
    u2, u3 = u * u, u * u * u
    return (2 * u3 - 3 * u2 + 1) * p1 + (u3 - 2 * u2 + u) * m1 + (-2 * u3 + 3 * u2) * p2 + (u3 - u2) * m2


def bed_height(x, y, bed):
    """Pea surface in the box at the first frame: a tilted plane with soft bumps."""
    b = scene.BOX
    u, v = (x - b['cx']) / (b['lx'] / 2), (y - b['cy']) / (b['ly'] / 2)
    h = bed['z0'] + bed.get('su', 0) * u + bed.get('sv', 0) * v + bed.get('cu', 0) * (u * u - 0.33) \
        + bed.get('cv', 0) * (v * v - 0.33)
    for (cx, cy, sig, amp) in bed.get('bumps', []):
        h = h + amp * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sig * sig))
    return h


def inside_quad(pts, quad_xy, margin):
    ok = np.ones(len(pts), bool)
    c = quad_xy.mean(0)
    for i in range(4):
        a, b = quad_xy[i], quad_xy[(i + 1) % 4]
        n = np.array([-(b - a)[1], (b - a)[0]])
        n /= np.linalg.norm(n)
        if (c - a) @ n < 0:
            n = -n
        ok &= (pts - a) @ n >= margin
    return ok


def fill(top, bot, height, rng):
    """Jittered close packing of peas in a tapered rectangular container up to height(x, y)."""
    r = scene.PEA['radius']
    out = []
    d = 2.04 * r
    z0, z1 = bot[0, 2], top[0, 2] + 0.02
    z = z0 + 1.02 * r
    layer = 0
    lo, hi = top[:, :2].min(0), top[:, :2].max(0)
    while z < z1:
        a = min(max((z - z0) / (top[0, 2] - z0), 0), 1)
        quad = bot[:, :2] * (1 - a) + top[:, :2] * a
        off = np.array([0.5, 0.29]) * d * (layer % 2)
        X, Y = np.meshgrid(np.arange(lo[0] + off[0], hi[0], d), np.arange(lo[1] + off[1], hi[1], d * 0.9),
                           indexing='xy')
        X = X + 0.5 * d * (np.arange(X.shape[0])[:, None] % 2)
        pts = np.column_stack([X.ravel(), Y.ravel()])
        pts = pts + rng.uniform(-0.12, 0.12, pts.shape) * r
        keep = inside_quad(pts, quad, 1.05 * r) & (z <= height(pts[:, 0], pts[:, 1]))
        out.append(np.column_stack([pts[keep], np.full(keep.sum(), z)]))
        z += 1.72 * r
        layer += 1
    return np.concatenate(out) if out else np.zeros((0, 3))


def dist_tri(P, a, b, c):
    """Distance of points P to triangle abc (sampled; good to a fraction of a pea)."""
    s = np.linspace(0, 1, 40)
    S, T = np.meshgrid(s, s)
    m = S + T <= 1 + 1e-9
    Q = a + S[m][:, None] * (b - a) + T[m][:, None] * (c - a)
    d = np.full(len(P), np.inf)
    for k in range(0, len(P), 500):
        d[k:k + 500] = np.sqrt(((P[k:k + 500, None, :] - Q[None]) ** 2).sum(-1).min(1))
    return d


def initial_peas(q0, bed, tray_fill=None, seed=1):
    rng = np.random.default_rng(seed)
    r = scene.PEA['radius']
    top, bot = scene.box_inner()
    pos = fill(top, bot, lambda x, y: bed_height(x, y, bed), rng)
    if tray_fill is not None:
        footprint, grams = tray_fill
        ttop, tbot = scene.tray_inner()
        pile = fill(ttop, tbot, footprint, rng)
        count = int(round(grams / (1000 * scene.PEA['density'] * 4 / 3 * np.pi * r ** 3)))
        pile = pile[np.argsort(pile[:, 2], kind='stable')][:count]  # lowest layers first
        pos = np.concatenate([pos, pile])
    R, t = scene.fk(q0)
    faces = [[R @ v + t for v in f] for f in scene.SCOOP_FACES]
    lo = np.min(np.min(faces, axis=1), axis=0) - 2 * r
    hi = np.max(np.max(faces, axis=1), axis=0) + 2 * r
    near = np.all((pos > lo) & (pos < hi), axis=1)
    bad = np.zeros(near.sum(), bool)
    for a, b, c in faces:
        bad |= dist_tri(pos[near], a, b, c) < 1.2 * r
    keep = np.ones(len(pos), bool)
    keep[np.where(near)[0][bad]] = False
    pos = pos[keep]
    c = np.floor((pos - pos.min(0)) / 0.016).astype(int)
    pos = pos[np.lexsort((c[:, 0], c[:, 1], c[:, 2]))]
    rad = r * (1 + rng.uniform(-scene.PEA['spread'], scene.PEA['spread'], len(pos)))
    return pos, rad


def simulate(t, J, bed, params=None, tray_fill=None, seed=1, progress=None, stop=None, budget=None):
    """Run the whole motion. Returns positions (frames, peas, 3), radii.

    budget: wall-clock seconds for the time loop. A run that falls behind (slow or
    busy machine) takes longer time steps and lets resting peas sleep sooner. This
    looks at the clock only, never at what happens to the peas."""
    p = dict(DEFAULTS, **(params or {}))
    n = len(t) if stop is None else min(stop, len(t))
    start = time.monotonic()
    pos0, rad = initial_peas(J[0], bed, tray_fill, seed)
    p['scoop_margin'] = max(p['scoop_margin'], 1.09 * scene.PEA['radius'] + p['scoop_half'])
    dem = Dem(pos0, rad, p)
    polys, mu = static_walls(p)
    dem.walls(polys, mu, 0.0005)
    dem.walls([np.array(f) for f in scene.SCOOP_FACES], [p['mu_scoop']] * 4, p['scoop_half'], moving=True)
    dem.region(wake_region())
    dt, v_sleep = p['dt'], p['v_sleep']
    # let the freshly poured lattice come to rest with the arm standing still
    k0 = pose_of(J[0])
    steps = int(round(0.3 / dt))
    dem.run(steps, np.tile(k0, (2, 1)), steps)
    out = np.zeros((len(t), len(pos0), 3), np.float32)
    out[0] = dem.get()[0]
    spk = 20
    settle = time.monotonic() - start
    # steps of arm motion still to come, to predict the run time
    moved = np.abs(np.diff(J, axis=0)).sum(1) > 0.01
    work = np.where(moved, 1.0, 0.35)
    for i in range(n - 1):
        span = max(float(t[i + 1] - t[i]), 1e-3)
        ns = max(spk, int(np.ceil(span / dt / spk)) * spk)
        dem.step_size(span / ns, v_sleep)
        K = ns // spk
        knots = np.array([pose_of(joint_interp(J, i, k / K)) for k in range(K + 1)])
        dem.run(ns, knots, spk)
        out[i + 1], act = dem.get()
        if progress:
            progress(i + 1, out[i + 1], act)
        if budget and i % 10 == 9:
            spent = time.monotonic() - start - settle
            left = work[i + 1:n - 1].sum() / max(work[:i + 1].sum(), 1e-9) * spent
            total = settle + spent + left
            if total > budget and i > 30:
                dt = min(dt * 1.08, p['dt'] * 1.5)
                v_sleep = min(v_sleep * 1.3, 0.025)
    dem.close()
    return out[:n], rad
