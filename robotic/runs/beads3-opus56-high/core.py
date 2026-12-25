"""Scene geometry, start state, call of the C engine, bead silhouettes."""
import os, json, ctypes, subprocess, tempfile, numpy as np, cv2
from scipy.spatial.transform import Rotation as Ro, Slerp
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = 'dt R0 m kn cn kt mu_bb mu_bt mu_br mu_roll zt g rn mn ks kb kl cd mu_nt knt skin vsleep damp'.split()

class Par(ctypes.Structure):
    _fields_ = [(f, ctypes.c_double) for f in FIELDS]

_lib = None
def lib():
    """The engine is dem.c. dem.so is that file compiled; if it cannot be loaded, compile it again."""
    global _lib
    if _lib is None:
        try:
            _lib = ctypes.CDLL(os.path.join(HERE, 'dem.so'))
        except OSError:
            so = os.path.join(tempfile.mkdtemp(), 'dem.so')
            subprocess.check_call(['gcc', '-O3', '-ffast-math', '-shared', '-fPIC', '-o', so, os.path.join(HERE, 'dem.c'), os.path.join(HERE, 'rast.c'), '-lm'])
            _lib = ctypes.CDLL(so)
    return _lib

def params():
    return json.load(open(os.path.join(HERE, 'params.json')))

# ---------------------------------------------------------------- camera
class Camera:
    def __init__(s, f, asp, c, rv, C, k1=0., size=224):
        s.f, s.asp, s.c, s.C, s.k1 = f, asp, np.array(c, float), np.array(C, float), k1
        s.R = Ro.from_rotvec(rv).as_matrix()
    def project(s, X):
        Y = (np.asarray(X) - s.C) @ s.R.T
        x, y, z = Y[..., 0] / Y[..., 2], Y[..., 1] / Y[..., 2], Y[..., 2]
        g = 1 + s.k1 * np.minimum(x * x + y * y, 2.)
        return s.f * x * g + s.c[0], s.f * s.asp * y * g + s.c[1], z
    def to_plane(s, uv, z):
        y = (np.asarray(uv, float) - s.c) / [s.f, s.f * s.asp]; x = y.copy()
        for _ in range(6): x = y / (1 + s.k1 * (x ** 2).sum(-1, keepdims=True))
        d = np.c_[x, np.ones(len(x))] @ s.R
        return s.C + d * ((z - s.C[2]) / d[:, 2])[:, None]

def camera(P): return Camera(**P['cam'])

# ---------------------------------------------------------------- robot motion
def hand_motion(rob, side, P):
    """Pose of the hand in the world frame (= base of the right arm) as a smooth function of time."""
    t = rob['t']; x = rob['hand_' + side]; Rm = Ro.from_matrix(rob['hand_rot_' + side])
    if side == 'left':
        B = Ro.from_euler('z', P['left_base'][3]); x = B.apply(x) + P['left_base'][:3]; Rm = B * Rm
    if len(t) < 3: return (lambda s: (np.repeat(x[:1], len(s), 0), Ro.concatenate([Rm[0]] * len(s))))
    cs, sl = CubicSpline(t, x), Slerp(t, Rm)
    lag = P['lag'] * .1
    def fn(s):
        s = np.clip(np.asarray(s, float) - lag, t[0], t[-1]); return cs(s), sl(s)
    return fn

def brush_frame(P, side):
    """Brush root frame in the hand frame: origin = middle of the ferrule's lower edge, x width, y thickness, z along the bristles."""
    b = P['brush'][side]; d = np.array(b['dir'], float); d /= np.linalg.norm(d)
    e = np.array(b['wid'], float); e -= d * (e @ d); e /= np.linalg.norm(e)
    return np.array(b['org'], float), np.stack([e, np.cross(d, e), d], 1)

def brush_poses(rob, P, T0, T1, hp=.01):
    s = np.arange(T0, T1 + hp, hp); out = []
    for side in ('right', 'left'):
        x, Rm = hand_motion(rob, side, P)(s); o, M = brush_frame(P, side)
        q = (Rm * Ro.from_matrix(M)).as_quat()[:, [3, 0, 1, 2]]
        out.append(np.c_[Rm.apply(o) + x, q])
    return s, np.array(out)

# ---------------------------------------------------------------- start state
def start_beads(mask, P, cam):
    """One jittered close-packed layer over the red area of the first frame, plus some beads on top of it."""
    ph, i0 = P['phys'], P['init']; rng = np.random.default_rng(i0['seed']); R0 = ph['R0']; zt = ph['zt']
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0: return np.zeros((0, 3))
    W = cam.to_plane(np.c_[xs, ys], zt + R0); lo = W[:, :2].min(0) - .02; hi = W[:, :2].max(0) + .02
    h = .0005; g = (np.ceil((hi - lo) / h)).astype(int)
    gx, gy = np.meshgrid(lo[0] + h * np.arange(g[0]), lo[1] + h * np.arange(g[1]), indexing='ij')
    u, v, _ = cam.project(np.stack([gx, gy, np.full(gx.shape, zt + R0)], -1))
    m = cv2.remap((mask > 0).astype(np.float32), u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR) > .5
    sd = (cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)) * h
    def inside(p):
        k = np.round((p - lo) / h).astype(int); k = np.clip(k, 0, g - 1); return sd[k[:, 0], k[:, 1]]
    s = 2 * R0 * np.sqrt(.907 / i0['phi']); n = np.ceil((hi - lo) / s).astype(int) + 2
    a = np.array([(lo[0] + (i + .5 * (j % 2)) * s, lo[1] + j * s * .866) for j in range(int(n[1] / .866) + 2) for i in range(n[0])])
    a = a + rng.normal(0, i0['jit'] * R0, a.shape)
    a = a[inside(a) > i0['edge']]
    k = int(round(i0['extra'] * len(a)))
    top = []
    while len(top) < k:
        p = rng.uniform(lo, hi, (4 * k + 10, 2)); p = p[inside(p) > i0['edge_top']]; top += list(p)
        if len(p) == 0: break
    top = np.array(top[:k]).reshape(-1, 2)
    X = np.r_[np.c_[a, zt + R0 + rng.uniform(0, .1 * R0, len(a))], np.c_[top, zt + 3.2 * R0 + 2 * R0 * rng.uniform(0, 1, len(top))]]
    return X

# ---------------------------------------------------------------- run
def simulate(rob, mask, P, settle=.4):
    cam = camera(P); ph = P['phys']; t = np.asarray(rob['t'], float)
    X = np.ascontiguousarray(start_beads(mask, P, cam)); N = len(X); V = np.zeros_like(X); Wv = np.zeros_like(X)
    T0 = t[0] - settle; s, poses = brush_poses(rob, P, T0, t[-1] + .02); poses = np.ascontiguousarray(poses)
    nx, ny, ns = P['brush']['nx'], P['brush']['ny'], P['brush']['ns']; NN = 2 * nx * ny * (ns + 2)
    geo = np.array([[P['brush'][b][k] for k in ('width', 'thick', 'length', 'ferrule', 'taper', 'stiff')] for b in ('right', 'left')], float)
    rng = np.random.default_rng(P['init']['seed'] + 1); rough = rng.normal(0, P['brush']['splay'], (NN // (ns + 2), 1, 2)) * np.ones((1, ns + 2, 1))
    rough[:, :, 0] += (P['brush']['flare'] * np.tile(np.repeat(np.linspace(-1, 1, nx), ny), 2))[:, None]   # the mat is wider at the tips
    rough = np.ascontiguousarray(np.concatenate([rough, 0 * rough[..., :1]], -1).reshape(-1, 3))
    Xo = np.zeros((len(t), N, 3), np.float32); No = np.zeros((len(t), NN, 3), np.float32); tout = np.ascontiguousarray(t - T0)
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p); D = ctypes.c_double; I = ctypes.c_int
    par = Par(**{k: ph[k] for k in FIELDS})
    lib().dem_run(ctypes.byref(par), I(N), p(X), p(V), p(Wv), I(2), p(poses), I(poses.shape[1]), D(.01), p(geo), I(nx), I(ny), I(ns), p(rough),
                  D(0.), I(len(t)), p(tout), p(Xo), p(No), D(.6 * settle))
    return Xo, No.reshape(len(t), 2, nx, ny, ns + 2, 3)

# ---------------------------------------------------------------- silhouettes
def to_mask(im, P):
    """Oversampled bead picture -> mask. The colour of the real video has half resolution (2x2 px), so its masks have it too."""
    c = cv2.resize(im.astype(np.float32), (112, 112), interpolation=cv2.INTER_AREA)
    if P['mask']['blur'] > 0: c = cv2.GaussianBlur(c, (0, 0), P['mask']['blur'])
    return np.repeat(np.repeat(c > P['mask']['thr'], 2, 0), 2, 1)

def table_mask(mask, R, P):
    """Red spots of the first frame that lie on the picture of the robot are reflections on the metal bands, not beads."""
    import ren
    F = ren.Frame(224, 224); V, N, C, I = R.mesh(0); F.tris(ren.to_px(camera(P), V, 1), np.arange(len(V)).reshape(-1, 3), C, I)
    hit = cv2.dilate((F.id > 0).astype(np.uint8), np.ones((3, 3))) > 0; out = mask.copy()
    n, l, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    for j in range(1, n):
        if hit[l == j].mean() > .5: out[l == j] = 0
    return out

def bead_mask(X, P, cam, occ=None, S=4):
    """Beads alone (development: occ = what hides them)."""
    import ren
    F = ren.Frame(224 * S, 224 * S); F.spheres(ren.sphere_px(cam, X, P['phys']['R0'] * P['mask']['size'], S), np.zeros((len(X), 3)), [0, 0, 1.], 1)
    im = F.id == 1
    if occ is not None: im[occ] = False
    return to_mask(im, P)
