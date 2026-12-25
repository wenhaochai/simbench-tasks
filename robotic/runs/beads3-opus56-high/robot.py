"""Robot as simple meshes (AgileX Piper arms, grippers, brushes), posed from the recorded motion. Used for what hides the beads and for the pictures."""
import numpy as np
from scipy.spatial.transform import Rotation as Ro, Slerp
from scipy.interpolate import CubicSpline
import core

def box(lo, hi, n=(1, 1, 1)):
    """Box surface, subdivided so that near-plane removal of triangles stays local."""
    lo, hi = np.array(lo, float), np.array(hi, float); V = []; F = []
    for ax in range(3):
        a, b = [(1, 2), (2, 0), (0, 1)][ax]; na, nb = n[a], n[b]
        for s in (0, 1):
            ga, gb = np.meshgrid(np.linspace(0, 1, na + 1), np.linspace(0, 1, nb + 1), indexing='ij'); p = np.zeros((ga.size, 3))
            p[:, a] = ga.ravel(); p[:, b] = gb.ravel(); p[:, ax] = s; o = sum(map(len, V)); V.append(lo + p * (hi - lo))
            for i in range(na):
                for j in range(nb):
                    q = o + np.array([i * (nb + 1) + j, (i + 1) * (nb + 1) + j, (i + 1) * (nb + 1) + j + 1, i * (nb + 1) + j + 1])
                    F += [q[[0, 1, 2]], q[[0, 2, 3]]] if s else [q[[0, 2, 1]], q[[0, 3, 2]]]
    return np.concatenate(V), np.array(F)

def loft(rings, closed=True):
    """Surface through rings (m, k, 3) with end caps."""
    R = np.asarray(rings, float); m, k = R.shape[:2]; V = R.reshape(-1, 3); F = []
    for i in range(m - 1):
        for j in range(k):
            a, b = i * k + j, i * k + (j + 1) % k; F += [[a, b, b + k], [a, b + k, a + k]]
    V = np.r_[V, R[0].mean(0)[None], R[-1].mean(0)[None]]
    for j in range(k):
        F += [[m * k, (j + 1) % k, j], [m * k + 1, (m - 1) * k + j, (m - 1) * k + (j + 1) % k]]
    return V, np.array(F)

def cyl(p0, p1, r0, r1=None, k=20, m=6, flat=1.):
    """(Tapered) cylinder from p0 to p1."""
    r1 = r0 if r1 is None else r1; p0, p1 = np.array(p0, float), np.array(p1, float); d = p1 - p0; d /= np.linalg.norm(d)
    a = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 else [1., 0, 0]); a /= np.linalg.norm(a); b = np.cross(d, a); th = np.arange(k) * 2 * np.pi / k
    c = np.cos(th)[:, None] * a + np.sin(th)[:, None] * b * flat
    return loft([p0 + (p1 - p0) * s + c * (r0 + (r1 - r0) * s) for s in np.linspace(0, 1, m)])

def extrude(half, z, th):
    """Symmetric plate: half width half[i] at height z[i] (along the bristles), thickness th[i]; x width, y thickness."""
    R = []
    for h, zz, t in zip(half, z, th):
        t = t / 2; b = min(.003, t * .6); R.append([[-h, -t + b, zz], [-h + b, -t, zz], [h - b, -t, zz], [h, -t + b, zz], [h, t - b, zz], [h - b, t, zz], [-h + b, t, zz], [-h, t - b, zz]])
    return loft(R)

# ---------------------------------------------------------------- kinematics of the arm (public DH table of the Piper)
AL = [0, -np.pi / 2, 0, np.pi / 2, -np.pi / 2, np.pi / 2]; A = [0, 0, .28503, -.02198, 0, 0]; DD = [.123, 0, 0, .25075, 0, .091]
OFF = np.deg2rad([0, -172.22, -102.78, 0, 0, 0])
def fk(q):
    T = np.repeat(np.eye(4)[None], len(q), 0); L = [T]
    for i in range(6):
        th = q[:, i] + OFF[i]; c, s, ca, sa = np.cos(th), np.sin(th), np.cos(AL[i]), np.sin(AL[i]); M = np.zeros((len(q), 4, 4))
        M[:, 0, 0] = c; M[:, 0, 1] = -s; M[:, 0, 3] = A[i]; M[:, 1, 0] = s * ca; M[:, 1, 1] = c * ca; M[:, 1, 2] = -sa; M[:, 1, 3] = -sa * DD[i]
        M[:, 2, 0] = s * sa; M[:, 2, 1] = c * sa; M[:, 2, 2] = ca; M[:, 2, 3] = ca * DD[i]; M[:, 3, 3] = 1
        T = T @ M; L.append(T)
    return L

BLACK, DARK, YEL, WOOD, WHITE = (30, 28, 28), (48, 44, 42), (35, 215, 245), (226, 238, 247), (240, 240, 240)   # BGR
def parts(P, side):
    """List of (name, frame, vertices, faces, colour); frame 0..6 = link frames, 'h' = hand, 'b' = brush root."""
    g = P['robot']; b = P['brush'][side]; w = b['width'] / 2; f = b['ferrule']; L = []
    add = lambda n, fr, m, c: L.append((n, fr, m[0], m[1], c))
    # rest of the arm (behind the recorded camera, seen only from the other viewpoint)
    add('base', 0, cyl([0, 0, P['phys']['zt'] + .01], [0, 0, .065], .058, .05), BLACK); add('base', 0, cyl([0, 0, .065], [0, 0, .1], .044), (120, 118, 116))
    add('shoulder', 1, cyl([0, 0, -.03], [0, 0, .03], .046), BLACK); add('shoulder', 2, cyl([0, 0, -.05], [0, 0, .05], .043), BLACK)
    add('upper', 2, cyl([0, 0, 0], [.285, 0, 0], .036, .034, m=12), DARK); add('elbow', 3, cyl([0, 0, -.045], [0, 0, .045], .04), BLACK)
    # brush: metal band, wooden handle, yellow wrap
    A_, B_, C_ = ((205, 178, 140), (150, 122, 92), (238, 228, 214)) if side == 'right' else ((236, 230, 224), (176, 170, 164), (246, 244, 242))
    for z0, z1, c in ((0, .08, B_), (.08, .26, A_), (.26, .33, C_), (.33, .45, A_), (.45, .52, B_), (.52, .60, C_), (.60, .85, A_), (.85, .92, B_), (.92, 1, A_)):
        add('ferrule', 'b', extrude([w, w], [-f * z1, -f * z0], [b['thick'] + .001] * 2), c)
    zz = np.array(g['wood_z']); hh = np.array(g['wood_h']); add('wood', 'b', extrude(hh * w / hh[0], -f - zz, g['wood_t']), WOOD)
    add('wrap', 'b', extrude(np.abs(g['wrap_h']), -np.cumsum(np.abs(g['wrap_z'])), np.abs(g['wrap_t']) + .004), YEL)
    add('wrist', 'h', cyl([0, 0, -.095], [0, 0, g['cyls']['wrist']['a'][2] + .01], .031), DARK); add('l5', 5, cyl([0, 0, -.036], [0, 0, .036], .032), BLACK)
    for name, p in g['boxes'].items():
        add(name, p.get('fr', 'h'), box(p['lo'], p['hi'], p.get('n', (3, 3, 3))), p.get('col', BLACK))
    for name, p in g['ears'].items():      # tapered blocks to both sides of the gripper: rows are (y, x lo, x hi, z lo, z hi)
        for sg in (1, -1):
            r = [[[a, sg * y, c], [b_, sg * y, c], [b_, sg * y, d], [a, sg * y, d]] for y, a, b_, c, d in p['rows']]
            add('ears', 'h', loft(r if sg < 0 else [q[::-1] for q in r]), p.get('col', DARK))
    for name, p in g['cyls'].items():
        add(name, p.get('fr', 'h'), cyl(p['a'], p['b'], p['r'], p.get('r1'), m=p.get('m', 6)), p.get('col', BLACK))
    return L

class Robot:
    def __init__(s, rob, P):
        s.P = P; s.items = []; t = np.asarray(rob['t'], float); tq = np.clip(t - P['lag'] * .1, t[0], t[-1]); s.n = len(t)
        for side in ('right', 'left'):
            q = rob['joints_' + side]; q = CubicSpline(t, q)(tq) if len(t) > 2 else q
            T = fk(q); x, Rm = core.hand_motion(rob, side, P)(t); H = np.repeat(np.eye(4)[None], len(t), 0); H[:, :3, :3] = Rm.as_matrix(); H[:, :3, 3] = x
            B = np.eye(4)
            if side == 'left': B[:3, :3] = Ro.from_euler('z', P['left_base'][3]).as_matrix(); B[:3, 3] = P['left_base'][:3]
            F = {i: B @ T[i] for i in range(7)}; F['h'] = H; o, M = core.brush_frame(P, side); C = np.eye(4); C[:3, :3] = M; C[:3, 3] = o; F['b'] = H @ C
            for nm, fr, V, Fc, col in parts(P, side):
                N = np.zeros_like(V); fn = np.cross(V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]])
                # flat shading: every triangle gets its own vertices
                Vf = V[Fc].reshape(-1, 3); fn = fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12); Nf = np.repeat(fn, 3, 0)
                s.items.append(dict(name=nm, side=side, T=F[fr], V=Vf, N=Nf, col=np.array(col, np.float32)))
    def mesh(s, k, skip=()):
        V, N, C, I = [], [], [], []
        for j, it in enumerate(s.items):
            if it['name'] in skip: continue
            T = it['T'][k]; V.append(it['V'] @ T[:3, :3].T + T[:3, 3]); N.append(it['N'] @ T[:3, :3].T); C.append(np.repeat(it['col'][None], len(it['V']), 0)); I.append(np.full(len(it['V']) // 3, j + 10))
        return np.concatenate(V), np.concatenate(N), np.concatenate(C), np.concatenate(I)

def bristle_mesh(B, P, wid=.0025):
    """Closed mat surface around the simulated bristle chains B (nx, ny, nk, 3). The soft ends of the hairs, which carry no
    load and are not simulated, are drawn as a straight continuation of the last segment, down to the table at most."""
    d = B[:, :, -1] - B[:, :, -2]; d /= np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9
    e = B[:, :, -1] + d * P['robot']['tip_ext']; e[..., 2] = np.maximum(e[..., 2], P['phys']['zt'] + .001)
    B = np.concatenate([B[:, :, 1:], e[:, :, None]], 2); nx, ny, nk = B.shape[:3]; e = B[-1, :, 0].mean(0) - B[0, :, 0].mean(0); e /= np.linalg.norm(e)
    V = []; F = []; o = 0
    G = B.copy(); G[1:-1] = .5 * B[1:-1] + .25 * (B[2:] + B[:-2]); G[0] -= e * wid; G[-1] += e * wid
    grid = [(G[:, 0], 1), (G[:, -1], -1), (G[0], -1), (G[-1], 1)]
    for S, sg in grid:
        a, b = S.shape[:2]; V.append(S.reshape(-1, 3)); q = np.arange(a * b).reshape(a, b) + o; o += a * b
        A, Bq, C, D = q[:-1, :-1].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel(), q[:-1, 1:].ravel()
        F += [np.c_[A, Bq, C], np.c_[A, C, D]] if sg > 0 else [np.c_[A, C, Bq], np.c_[A, D, C]]
    return np.concatenate(V), np.concatenate(F)
