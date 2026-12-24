"""Small software renderer (numpy z-buffer, Phong shading, soft shadows) for the recorded view and a second view.
Everything is drawn from geometry: UR5 arm from inverse kinematics of the recorded tip, stick, simulated T block, table, room.
In the recorded view the parts of the still background that are visible in IN/first.png take their pixels from it."""
import os, subprocess, time
import numpy as np, cv2
from scipy.spatial import ConvexHull
from camera import Camera, silhouette
from robot import fk, ik, hand_rotation, HOME

W, H, SS = 320, 240, 3
ZB, TOOL, ZTIP = .030, .210, .003          # base plate, flange and stick end above the table (m)
FLOOR, XW = -.74, -.677                    # floor height, wall plane
TABLE = np.array([[.267, -.625], [.853, -.625], [.8295, .505], [.244, .505]])
GOAL = (.499, -.135, 8.375)                # outline drawn on the table
# materials: colour (RGB), diffuse share, specular strength, exponent
MAT = dict(grey=((78, 75, 71), .80, .20, 16), blue=((112, 146, 160), .60, .16, 25), silver=((132, 131, 134), .80, .95, 14), ring=((150, 149, 147), .7, .5, 12), black=((20, 21, 21), .6, .25, 14),
           stick=((44, 47, 56), .8, .22, 9), ped=((17, 17, 11), .8, .10, 8), flange=((68, 70, 65), .8, .14, 10), pedring=((104, 103, 97), .7, .5, 14), white=((128, 126, 116), .7, .12, 10), pole=((9, 10, 10), .7, .1, 8), cable=((14, 15, 15), .7, .2, 12),
           dark=((22, 22, 23), .5, .05, 5), sock=((62, 58, 52), .5, .05, 5), hole=((14, 13, 12), .5, 0, 5), wall=((90, 87, 80), .12, 0, 5), skirt=((27, 26, 17), .15, 0, 5), floor=((66, 65, 62), .1, 0, 5), edge=((60, 52, 48), .15, 0, 5), red=((0, 0, 0), 0, 0, 5))
MID = {k: i for i, k in enumerate(MAT)}; MCOL = np.array([m[0] for m in MAT.values()], float); MDIF = np.array([m[1] for m in MAT.values()]); MSPE = np.array([m[2] for m in MAT.values()]); MEXP = np.array([m[3] for m in MAT.values()], float)

# robot parts: ambient, lamp and highlight colours (RGB) and highlight exponent, fitted to the look of the arm in the dev videos
FIT = dict(grey=((33.9, 33.3, 26.3), (46.2, 46.4, 51.0), (26.6, 26.6, 32.9), (10.3, 9.1, 7.2), 20), blue=((40.7, 55.2, 59.2), (82.9, 100., 112.4), (0, 0, 0), (8.1, 8.5, 6.1), 40),
           silver=((63.5, 62.4, 55.), (43.7, 41.4, 50.8), (147.6, 152.2, 156.), (0, 0, 0), 30), black=((16.5, 15.2, 10.7), (0, 0, 0), (3.1, 7.7, 18.2), (5.5, 3.3, 0), 8))
FCOL = np.zeros((len(MAT), 4, 3)); FEXP = np.zeros(len(MAT))
for _k, _f in FIT.items(): FCOL[MID[_k]] = _f[:4]; FEXP[MID[_k]] = _f[4]

# ---------- meshes: (vertices, normals, faces, material) ----------
def lathe(profile, mat, n=26, crease=35):
    """surface of revolution about z from (radius, z) points; sharp profile corners keep separate normals"""
    p = np.array(profile, float); d = np.diff(p, axis=0); L = np.hypot(*d.T); nr = np.c_[d[:, 1], -d[:, 0]] / np.maximum(L, 1e-9)[:, None]
    if nr[:, 0].sum() < 0: nr = -nr
    a = np.linspace(0, 2 * np.pi, n + 1); ca, sa = np.cos(a), np.sin(a); V, N, F = [], [], []; k = 0; cc = np.cos(np.radians(crease))
    for i in range(len(d)):
        n0 = nr[i] + (nr[i - 1] if i and nr[i] @ nr[i - 1] > cc else 0); n1 = nr[i] + (nr[i + 1] if i + 1 < len(d) and nr[i] @ nr[i + 1] > cc else 0); m = max(1, int(np.ceil(L[i] / .06)))
        for j in range(m + 1):
            u = j / m; r, z = p[i] + u * d[i]; nn = n0 / np.linalg.norm(n0) * (1 - u) + n1 / np.linalg.norm(n1) * u
            V.append(np.c_[r * ca, r * sa, np.full(n + 1, z)]); N.append(np.c_[nn[0] * ca, nn[0] * sa, np.full(n + 1, nn[1])])
        q = np.arange(n)
        for j in range(m):
            b = k + j * (n + 1); F += [np.c_[b + q, b + q + 1, b + q + n + 2], np.c_[b + q, b + q + n + 2, b + q + n + 1]]
        k += (m + 1) * (n + 1)
    return np.vstack(V), np.vstack(N), np.vstack(F), MID[mat]

def boxmesh(lo, hi, mat, div=.25):
    V, N, F = [], [], []; k = 0; lo, hi = np.array(lo, float), np.array(hi, float)
    for ax in range(3):
        b, c = (ax + 1) % 3, (ax + 2) % 3; nb, nc = [max(1, int(np.ceil((hi[t] - lo[t]) / div))) for t in (b, c)]
        for s in (0, 1):
            g, h = np.meshgrid(np.linspace(lo[b], hi[b], nb + 1), np.linspace(lo[c], hi[c], nc + 1), indexing='ij'); P = np.zeros((g.size, 3)); P[:, ax] = hi[ax] if s else lo[ax]; P[:, b] = g.ravel(); P[:, c] = h.ravel()
            n = np.zeros(3); n[ax] = 1 if s else -1; V.append(P); N.append(np.tile(n, (len(P), 1))); i, j = np.meshgrid(np.arange(nb), np.arange(nc), indexing='ij'); q = k + (i * (nc + 1) + j).ravel(); F += [np.c_[q, q + nc + 1, q + nc + 2], np.c_[q, q + nc + 2, q + 1]]; k += len(P)
    return np.vstack(V), np.vstack(N), np.vstack(F), MID[mat]

def tube(path, r, mat, n=8):
    p = np.array(path, float); t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; u = np.cross(t, [0.13, .21, .97]); u /= np.linalg.norm(u, axis=1)[:, None]; w = np.cross(t, u); a = np.linspace(0, 2 * np.pi, n + 1)
    N = u[:, None] * np.cos(a)[:, None] + w[:, None] * np.sin(a)[:, None]; V = p[:, None] + r * N; q = np.arange(n); F = []
    for i in range(len(p) - 1): b = i * (n + 1); F += [np.c_[b + q, b + q + 1, b + q + n + 2], np.c_[b + q, b + q + n + 2, b + q + n + 1]]
    return V.reshape(-1, 3), N.reshape(-1, 3), np.vstack(F), MID[mat]

def bezier(a, b, c, d, n=22): t = np.linspace(0, 1, n)[:, None]; return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t ** 3 * d
def frame(o, z, x=None):
    z = z / np.linalg.norm(z); x = np.array([1., 0, 0]) if x is None else x; x = x - (x @ z) * z
    if np.linalg.norm(x) < 1e-3: x = np.cross([0, 1., 0], z)
    x = x / np.linalg.norm(x); T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, o; return T
def moved(m, T): return m[0] @ T[:3, :3].T + T[:3, 3], m[1] @ T[:3, :3].T, m[2], m[3]

def dome(r, z0, z1, k=5):
    """rounded cap: straight side then a quarter ellipse up to the axis"""
    a = np.linspace(0, np.pi / 2, k + 1); e = min(.022, .6 * (z1 - z0)); f = .55 * r; return [(r, z0), (r, z1 - e)] + [(f + (r - f) * np.cos(t), z1 - e + e * np.sin(t)) for t in a[1:]] + [(0, z1 + .002)]

def joint(r, a, b, cap=.045):
    """housing along z from a (open end) to b, light-blue cap on the b end, thin bright seam at the open end"""
    return [lathe([(0, a), (r * .97, a), (r, a + .003), (r, b - cap)], 'grey'), lathe([(r * 1.03, b - cap), (r * 1.03, b - cap + .006)], 'blue'), lathe(dome(r * 1.0, b - cap, b), 'blue')]

PARTS = dict(
    pedestal=[moved(lathe([(.050, FLOOR), (.050, ZB - .02)], 'ped'), np.array([[1., 0, 0, 0], [0, 1, 0, .006], [0, 0, 1, 0], [0, 0, 0, 1]])), moved(lathe([(.050, .028), (.066, .031), (.0745, .036), (.0755, .044), (.0745, .050), (.061, .053)], 'flange'), np.array([[1., 0, 0, 0], [0, 1, 0, .004], [0, 0, 1, 0], [0, 0, 0, 1]]))],
    base=joint(.060, .004, .152, .042), shoulder=joint(.060, -.02, .062, .046), uparm=[lathe([(.056, .03), (.057, .085), (.0545, .088)], 'grey'), lathe([(.0535, .085), (.0535, .335)], 'silver'), lathe([(.0545, .333), (.057, .336), (.056, .39)], 'grey')],
    elbow=joint(.0575, -.055, .058, .046), elbow2=[lathe([(0, -.054), (.030, -.053), (.043, -.047), (.047, -.036), (.047, .06)], 'grey')], forearm=[lathe([(.0405, .045), (.0415, .06)], 'grey'), lathe([(.0385, .06), (.0385, .096)], 'silver'), lathe([(.0385, .094), (.0425, .096), (.0425, .121), (.0385, .123)], 'black'), lathe([(.0385, .12), (.0385, .345)], 'silver'), lathe([(.0385, .343), (.047, .347), (.047, .40)], 'grey')],
    wrist=joint(.0405, -.0465, .0560, .040), seam=[lathe([(.0412, -.0475), (.0412, -.0440)], 'ring')], hand=joint(.0405, -.052, .0565, .046) + [lathe([(.0398, -.075), (.0398, -.052)], 'ring'), lathe([(0, -.108), (.030, -.108), (.0425, -.100), (.0440, -.076), (.0390, -.075)], 'black')] +
        [boxmesh((-.009, -.048, -.074), (.009, -.036, -.060), 'ring'), boxmesh((-.004, -.050, -.100), (.004, -.044, -.070), 'pedring'), boxmesh((-.010, .038, -.058), (.012, .056, -.040), 'black')],
    )
# hand clamp boxes sit on the -y/+y side of the tool

def robot(tip):
    """posed robot meshes (world) and the point sets that cast shadows"""
    T = np.eye(4); T[:3, :3] = hand_rotation(); T[:3, 3] = [tip[0], tip[1], TOOL - ZB]; F = fk(ik(T, HOME)); up = np.array([0, 0, ZB]); z1 = F[1][:3, 2]; S = F[1][:3, 3] + up; E = F[2][:3, 3] + up; K = F[3][:3, 3] + up; W1 = F[4][:3, 3] + up; W2 = F[5][:3, 3] + up; z5 = F[4][:3, 2]
    sh, el, el2, w0 = S + .13585 * z1, E + .13585 * z1, E + .0165 * z1, K + .0165 * z1; ez = np.array([0, 0, 1.]); out = list(PARTS['pedestal']); L = []
    def put(name, o, z, x=None):
        A = frame(o, z, x); ms = [moved(m, A) for m in PARTS[name]]; out.extend(ms); L.append(np.vstack([m[0] for m in ms]))
    put('base', up, ez); put('shoulder', sh, z1); put('uparm', sh, el - sh); put('elbow', el, z1); put('elbow2', el2, z1); put('forearm', w0, el2 - w0)
    out.append(moved(lathe([(.050, 0), (.050, .1)], 'grey'), frame(S, z1)))                                     # neck between base joint and shoulder joint
    # wrist 1 (cap on the far side of the arm plane), wrist 2 (cap away from the hand), wrist 3 = hand (cap on top)
    put('wrist', w0, -z1); out += [moved(PARTS['seam'][0], frame(w0, -z1)), moved(lathe([(.0385, 0), (.0385, .055)], 'grey'), frame(w0, el2 - w0)), moved(lathe([(.0385, -.002), (.0385, .06)], 'grey'), frame(W1, -z1))]
    s = z5 if (W2 - W1) @ z5 > 0 else -z5
    put('wrist', W1, -s); out += [moved(PARTS['seam'][0], frame(W1, -s)), moved(lathe([(.0385, 0), (.0385, .055)], 'grey'), frame(W2, -s))]
    put('hand', W2, ez, np.array([1., 0, 0])); stick = lathe([(0, ZTIP), (.006, ZTIP + .0005), (.0105, ZTIP + .003), (.0123, ZTIP + .008), (.0123, TOOL - .02)], 'stick', 18); out.append(moved(stick, frame(np.array([tip[0], tip[1], 0]), ez))); L.append(out[-1][0])
    a = W2 + [0, .052, -.050]; b = w0 + .105 * (el2 - w0) / np.linalg.norm(el2 - w0) - .044 * z1; out.append(tube(bezier(a, a + [.0, .14, .0], b - .11 * z1 + [.05, 0, -.07], b), .0042, 'cable'))
    return out, L

def block(pose, dims):
    """T prism: outline sides + two top rectangles; colours are set per face from the first image"""
    L, Wd, S, V, Hh = dims; c, s = np.cos(pose[2]), np.sin(pose[2]); R = np.array([[c, -s], [s, c]]); o = np.array([[-L / 2, -Wd / 2], [-V / 2, -Wd / 2], [-V / 2, -Wd / 2 - S], [V / 2, -Wd / 2 - S], [V / 2, -Wd / 2], [L / 2, -Wd / 2], [L / 2, Wd / 2], [-L / 2, Wd / 2]])
    Vv, N, F = [], [], []; k = 0
    def quad(p, n):
        nonlocal k; Vv.append(p); N.append(np.tile(n, (4, 1))); F.append(np.array([[0, 1, 2], [0, 2, 3]]) + k); k += 4
    for r in (o[[0, 5, 6, 7]], o[[2, 3, 4, 1]]): quad(np.c_[r @ R.T + pose[:2], np.full(4, Hh)], np.array([0, 0, 1.]))
    for a, b in zip(o, np.roll(o, -1, 0)):
        for u in range(4):
            p, q = a + (b - a) * u / 4, a + (b - a) * (u + 1) / 4; d = (b - a) / np.linalg.norm(b - a); w = np.array([p, q, q, p]) @ R.T + pose[:2]; quad(np.c_[w, [0, 0, Hh, Hh]], np.r_[R @ np.array([d[1], -d[0]]), 0])
    return np.vstack(Vv), np.vstack(N), np.vstack(F), MID['red']

# ---------- rasteriser ----------
def raster(meshes, cam, ss=SS, zbuf=None):
    """returns z buffer, normal, world position and material images (supersampled)"""
    w, h = W * ss, H * ss; k = 0; V, N, F, M = [], [], [], []
    for v, n, f, m in meshes: V.append(v); N.append(n); F.append(f + k); M.append(np.full(len(f), m)); k += len(v)
    V, N, F, M = np.vstack(V), np.vstack(N), np.vstack(F), np.concatenate(M); q = cam.to_cam(V); uv = (cam.pix(q) + .5) * ss - .5; z = q[:, 2]; t = uv[F]; tz = z[F]
    ok = tz.min(1) > .06; lo = np.maximum(np.ceil(t.min(1)), 0); hi = np.minimum(np.floor(t.max(1)), [w - 1, h - 1]); ok &= (hi >= lo).all(1); e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]; ar = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; ok &= np.abs(ar) > 1e-9
    i = np.nonzero(ok)[0]; lo, hi = lo[i].astype(int), hi[i].astype(int); nx, ny = hi[:, 0] - lo[:, 0] + 1, hi[:, 1] - lo[:, 1] + 1; cnt = nx * ny
    zb = np.full(w * h, np.inf) if zbuf is None else zbuf.ravel().copy(); own = np.full(w * h, -1); B = np.zeros((w * h, 2), np.float32); st = 0; cs = np.cumsum(cnt)
    while st < len(i):                                                          # chunks keep the memory small
        en = max(st + 1, np.searchsorted(cs, (cs[st - 1] if st else 0) + 2000000)); c = cnt[st:en]; r = np.repeat(np.arange(st, en), c); o = np.arange(len(r)) - np.repeat(np.cumsum(c) - c, c)
        x, y = lo[r, 0] + o % nx[r], lo[r, 1] + o // nx[r]; j = i[r]; dx, dy = x - t[j, 0, 0], y - t[j, 0, 1]; b1 = (dx * e2[j, 1] - dy * e2[j, 0]) / ar[j]; b2 = (dy * e1[j, 0] - dx * e1[j, 1]) / ar[j]; g = (b1 >= -1e-6) & (b2 >= -1e-6) & (b1 + b2 <= 1 + 1e-6)
        x, y, j, b1, b2 = x[g], y[g], j[g], b1[g], b2[g]; iz = (1 - b1 - b2) / tz[j, 0] + b1 / tz[j, 1] + b2 / tz[j, 2]; d = 1 / iz; p = y * w + x; n = d < zb[p] - 1e-7; p, d, j, b1, b2 = p[n], d[n], j[n], b1[n], b2[n]
        s = np.argsort(-d, kind='stable'); p, d, j, b1, b2 = p[s], d[s], j[s], b1[s], b2[s]; zb[p] = d; own[p] = j; B[p, 0] = b1; B[p, 1] = b2; st = en
    hit = np.nonzero(own >= 0)[0]; j = own[hit]; b1, b2 = B[hit, 0].astype(float), B[hit, 1].astype(float); wv = np.c_[(1 - b1 - b2) / tz[j, 0], b1 / tz[j, 1], b2 / tz[j, 2]]; wv /= wv.sum(1)[:, None]
    f = F[j]; nn = (N[f] * wv[..., None]).sum(1); nn /= np.maximum(np.linalg.norm(nn, axis=1), 1e-9)[:, None]; pos = (V[f] * wv[..., None]).sum(1); return zb.reshape(h, w), hit, nn, pos, M[j]

LIGHTS = [(np.array([.35, .25, .90]), .62), (np.array([-.55, -.35, .76]), .38)]
def shade(n, pos, m, cam, red):
    v = cam.C - pos; v /= np.linalg.norm(v, axis=1)[:, None]; flip = (n * v).sum(1) < 0; n = np.where(flip[:, None], -n, n); amb = .42 + .30 * n[:, 2]; dif = np.zeros(len(n)); spe = np.zeros(len(n))
    for l, s in LIGHTS:
        l = l / np.linalg.norm(l); dif += s * np.maximum(n @ l, 0); h = v + l; h /= np.linalg.norm(h, axis=1)[:, None]; spe += s * np.maximum((n * h).sum(1), 0) ** MEXP[m]
    e = 1 - MDIF[m] + MDIF[m] * (amb + .75 * dif) * 1.0; c = MCOL[m] * e[:, None] + 235 * (MSPE[m] * spe)[:, None]; r = m == MID['red']
    k = FEXP[m] > 0
    if k.any():
        q, nk, vk = m[k], n[k], v[k]; l = np.array(LAMP) - pos[k]; l /= np.linalg.norm(l, axis=1)[:, None]; F = FCOL[q]
        s1, s2 = [np.maximum((nk * ((vk + a) / np.linalg.norm(vk + a, axis=1)[:, None])).sum(1), 0) ** FEXP[q] for a in (l, LIGHTS[1][0] / np.linalg.norm(LIGHTS[1][0]))]
        c[k] = (F[:, 0] + F[:, 1] * np.maximum((nk * l).sum(1), 0)[:, None] + F[:, 2] * s1[:, None] + F[:, 3] * s2[:, None]) * np.interp(pos[k, 0], [-.1, 0, .05, .15, .3], [.28, .36, .48, .84, 1.])[:, None]   # darker near the base, away from table and lamp
    if r.any():                                                                 # the block: measured top colour, side faces darker, slightly depending on direction
        nr = n[r]; c[r] = np.where(nr[:, 2:] > .5, red[0], red[1] * (1 + .10 * nr[:, 1:2] - .03 * nr[:, :1]))
    return c

# ---------- soft shadows on the table ----------
GX, GY, GS = (.15, .95), (-.75, .65), .004
LAMP, LSPREAD, LSHARE = (0.83, -0.05, 2.7), np.array([[0.35, 0], [0.02, 0.34]]), 0.35   # ceiling lamp: centre, half axes / 2, share of the table light (found from the shadows of the robot in the dev videos)
def _lamp(n=40): k = np.arange(n) + .5; r = 2 * np.sqrt(k / n); a = k * 2.39996; return np.array(LAMP[:2]) + np.c_[r * np.cos(a), r * np.sin(a)] @ LSPREAD.T
LAMPS = _lamp()
def shadow(parts):
    """share of the lamp hidden from each table point; every part casts the shadow of its convex hull"""
    g = (int((GY[1] - GY[0]) / GS), int((GX[1] - GX[0]) / GS)); acc = np.zeros(g, np.float32); parts = [p[ConvexHull(p, qhull_options='QJ').vertices] for p in parts]
    for l in LAMPS:
        m = np.zeros(g, np.uint8)
        for p in parts:
            u = l + (p[:, :2] - l) * LAMP[2] / (LAMP[2] - np.minimum(p[:, 2:], 2.)); q = np.c_[(u[:, 0] - GX[0]) / GS, (u[:, 1] - GY[0]) / GS] * 16; cv2.fillConvexPoly(m, cv2.convexHull(np.clip(q, -30000, 30000).astype(np.int32)), 1, cv2.LINE_8, 4)
        acc += m
    return cv2.GaussianBlur(acc / len(LAMPS), (0, 0), 3.)
def light(s): return 1 - LSHARE * s
def sample(g, x, y):
    n = len(x); m = 1024; k = -(-n // m) * m; u, v = np.full(k, -9, np.float32), np.full(k, -9, np.float32); u[:n] = (x - GX[0]) / GS; v[:n] = (y - GY[0]) / GS
    return cv2.remap(g, u.reshape(-1, m), v.reshape(-1, m), cv2.INTER_LINEAR, borderValue=0).ravel()[:n]

def block_parts(pose, dims):
    from camera import tboxes
    c, s = np.cos(pose[2]), np.sin(pose[2]); return [np.c_[c * B[:, 0] - s * B[:, 1] + pose[0], s * B[:, 0] + c * B[:, 1] + pose[1], B[:, 2]] for B in tboxes(dims)]

# ---------- still scene ----------
def room():
    ms = [boxmesh((XW - .05, -5.4, FLOOR), (XW, 3.0, 1.6), 'wall', .3), boxmesh((XW - .04, -5.4, FLOOR), (XW + .012, 3.0, -.632), 'skirt', .3), boxmesh((XW, -5.4, FLOOR - .02), (2.4, 3.0, FLOOR), 'floor', .3)]
    for y in (-.778, .231, .658): ms += [boxmesh((XW, y - .064, -.386), (XW + .006, y + .064, -.316), 'sock'), boxmesh((XW + .005, y - .040, -.366), (XW + .008, y - .008, -.336), 'hole'), boxmesh((XW + .005, y + .008, -.366), (XW + .008, y + .040, -.336), 'hole')]
    for x, y in ((-.10, -.589), (-.10, -.460)): ms.append(moved(lathe([(.0165, FLOOR), (.0165, 1.4)], 'pole', 12), frame(np.array([x, y, 0]), np.array([0, 0, 1.]))))
    ms.append(boxmesh((-.42, -1.75, FLOOR), (-.02, -1.25, .02), 'dark')); ms += [tube([(.20, .40, .62), (.20, .452, .211), (.20, .464, .152), (.20, .470, .060)], .0075, 'dark'), tube([(.20, .470, .060), (.20, .480, .015), (.20, .456, -.015), (.20, .430, -.040)], .010, 'dark'), boxmesh((.19, .474, -.045), (.235, .60, .055), 'dark')]
    ms.append(tube([(XW + .02, -.541, .0), (XW + .02, -.541, -.217), (XW + .02, -.412, -.30), (XW + .02, -.33, -.38), (XW + .02, -.29, -.47), (XW + .02, -.26, -.56), (XW + .02, -.17, -.63), (XW + .03, -.02, -.70), (XW + .05, .10, -.735)], .0055, 'cable'))
    ms.append(tube([(-.10, .062, .004), (-.25, .100, -.070), (-.40, .131, -.189), (-.50, .158, -.275), (XW + .05, .186, -.40), (XW + .03, .190, -.48), (XW + .03, .192, -.567), (XW + .03, .197, -.660)], .0050, 'white')); ms.append(boxmesh((XW + .01, .168, -.733), (XW + .05, .230, -.655), 'white'))
    ms.append(tube([(XW + .015, .211, -.365), (XW + .015, .189, -.437), (XW + .015, .162, -.522), (XW + .015, .134, -.610), (XW + .015, .090, -.725)], .0050, 'cable'))
    for x, y in ((.30, -.57), (.80, -.57), (.30, .45), (.80, .45)): ms.append(boxmesh((x - .02, y - .02, FLOOR), (x + .02, y + .02, -.03), 'dark', .4))
    ms.append(boxmesh((TABLE[:, 0].min(), TABLE[0, 1], -.030), (TABLE[:, 0].max(), TABLE[2, 1], -.0012), 'edge', .1)); return ms

def table_marks(dims):
    L, Wd, S, V, _ = dims; o = np.array([[-L / 2, -Wd / 2], [-V / 2, -Wd / 2], [-V / 2, -Wd / 2 - S], [V / 2, -Wd / 2 - S], [V / 2, -Wd / 2], [L / 2, -Wd / 2], [L / 2, Wd / 2], [-L / 2, Wd / 2], [-L / 2, -Wd / 2]]) * 1.012; c, s = np.cos(GOAL[2]), np.sin(GOAL[2]); o = o @ np.array([[c, s], [-s, c]]) + GOAL[:2]
    a = np.linspace(0, 2 * np.pi, 25); return [o, np.c_[.332 + .013 * np.cos(a), .213 + .0145 * np.sin(a)]]

def table_image(cam, dims, coef, ss=SS):
    """table colour (smooth shading + drawn outlines) for every supersampled pixel that sees the table"""
    h, w = H * ss, W * ss; X, Y = np.meshgrid((np.arange(w) + .5) / ss - .5, (np.arange(h) + .5) / ss - .5); d = np.c_[X.ravel(), Y.ravel()]; xy = cam.unproject(d); r = np.c_[xy - cam.C[:2], np.full(len(xy), -cam.C[2])]; front = (r @ cam.R[2]) > .05
    ins = np.ones(len(xy), bool)
    for a, b in zip(TABLE, np.roll(TABLE, -1, 0)): ins &= ((b - a)[0] * (xy[:, 1] - a[1]) - (b - a)[1] * (xy[:, 0] - a[0])) >= 0
    ins &= front; x, y = xy[ins].T; col = np.stack([basis(x, y) @ coef[:, k] for k in range(3)], 1); im = np.zeros((h * w, 3)); im[ins] = col; im = im.reshape(h, w, 3); ink = np.zeros((h, w), np.uint8)
    for p in table_marks(dims):
        q = np.vstack([a + (b - a) * np.linspace(0, 1, 12)[:, None] for a, b in zip(p[:-1], p[1:])]); u = (cam.project(np.c_[q, np.zeros(len(q))]) + .5) * ss - .5; cv2.polylines(ink, [np.round(u * 8).astype(np.int32).reshape(-1, 1, 2)], False, 255, max(1, ss // 2), cv2.LINE_AA, 3)
    a = ink[..., None] / 255. * .80; im = im * (1 - a) + np.array([88, 118, 140]) * a; full = np.full((h * w, 2), np.nan); full[ins] = xy[ins]; return im, ins.reshape(h, w), full.reshape(h, w, 2)
def basis(x, y): x = (x - .55) / .3; y = (y + .06) / .56; return np.stack([1 + 0 * x, x, y, x * x, x * y, y * y], -1)
def down(a): return cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)

class View:
    def __init__(self, cam, dims, coef, red, ss=SS):
        self.cam, self.dims, self.red, self.ss = cam, dims, red, ss; zb, hit, n, pos, m = raster(room(), cam, ss); im = np.zeros((H * ss * W * ss, 3)); im[hit] = shade(n, pos, m, cam, red); im = im.reshape(H * ss, W * ss, 3)
        wallpix = np.zeros(H * ss * W * ss); wallpix[hit] = np.clip(1.05 - .10 * np.hypot((pos[:, 1] - .2) / 1.0, (pos[:, 2] + .35) / .8), .55, 1.05); im *= np.where(wallpix > 0, wallpix, 1).reshape(H * ss, W * ss, 1)
        t, ins, self.xy = table_image(cam, dims, coef, ss); tz = np.full(ins.shape, np.inf); p = self.xy[ins]; tz[ins] = (np.c_[p, np.zeros(len(p))] @ cam.R.T + cam.t)[:, 2]; vis = ins & (tz < zb); im[vis] = t[vis]; self.table = vis; self.z = np.where(vis, tz, zb); self.im = im
        self.one = np.ones(H * ss * W * ss, np.float32); self.im = self.im.astype(np.float32); self.ti = np.nonzero(vis.ravel())[0]; self.txy = self.xy.reshape(-1, 2)[self.ti]
    def frame(self, meshes, sh_all, sh_rob, plate=None):
        """composite the moving things and their shadows over the still picture"""
        ss = self.ss; f = self.one.copy(); f[self.ti] = light(sample(sh_all, self.txy[:, 0], self.txy[:, 1])); zb, hit, n, pos, m = raster(meshes, self.cam, ss, self.z)
        c = shade(n, pos, m, self.cam, self.red); r = m == MID['red']; c[r] *= light(sample(sh_rob, pos[r, 0], pos[r, 1]))[:, None]
        a = np.zeros(H * ss * W * ss, np.float32); a[hit] = 1; fg = np.zeros((H * ss * W * ss, 3), np.float32); fg[hit] = c; a = down(a.reshape(H * ss, W * ss)); fg = down(fg.reshape(H * ss, W * ss, 3)); f = f.reshape(H * ss, W * ss)
        if plate is None:
            bg = self.im * f[..., None]; bg.reshape(-1, 3)[hit] = 0; return down(bg) + fg, a
        return plate * down(f)[..., None] * (1 - a[..., None]) + fg, a

class writer:
    """10 fps mp4 through ffmpeg (OpenCV as a fallback)"""
    def __init__(self, path):
        self.cv = self.p = None
        try:
            import imageio_ffmpeg
            self.p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '10', '-i', '-', '-an', '-c:v', 'libx264', '-threads', '1',
                                       '-pix_fmt', 'yuv420p', '-crf', '14', '-movflags', '+faststart', path], stdin=subprocess.PIPE)
        except Exception: self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (W, H))
    def add(self, im):
        if self.p: self.p.stdin.write(im.tobytes())
        else: self.cv.write(im[:, :, ::-1])
    def close(self):
        if self.p: self.p.stdin.close(); self.p.wait()
        else: self.cv.release()

def look_at(C, target, f):
    z = np.array(target, float) - C; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); R = np.array([x, np.cross(z, x), z]); return Camera(np.r_[f, W / 2 - .5, H / 2 - .5, 0, cv2.Rodrigues(R)[0].ravel(), -R @ np.array(C, float), 0, 0, 0, 1.])

def background(first, mask, view, red, tip0, pose0, dims):
    """still background in the recorded view: pixels of the first image where the room is visible, the modelled room behind robot and block"""
    ms, L = robot(tip0); cam = view.cam; _, hit, *_ = raster(ms, cam, 1); m = np.zeros(H * W, np.uint8); m[hit] = 1; m = cv2.dilate(m.reshape(H, W), np.ones((7, 7), np.uint8)) | cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    _, hit, *_ = raster(ms[-1:], cam, 1); u = np.zeros(H * W, np.uint8); u[hit] = 1; m |= cv2.dilate(u.reshape(H, W), np.ones((17, 17), np.uint8))
    model = down(view.im); good = m == 0; tab = down(view.table.astype(np.float32)); a = cv2.GaussianBlur(good.astype(np.float32), (0, 0), 1.2); a = np.clip((a - .5) * 2, 0, 1) * good
    # on the table: the smooth fitted white, except for things standing there that the model does not know (much darker pixels)
    odd = cv2.dilate(((model - first).max(2) > 55).astype(np.uint8), np.ones((3, 3), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats((odd & good).astype(np.uint8)); keep = np.isin(lab, [i for i in range(1, n) if st[i, 4] > 25 and (st[i, 0] < 2 or st[i, 0] + st[i, 2] > W - 3)]) & good
    a = np.where((tab > .999) & ~keep, 0, a)
    # behind the robot: modelled room, brightness matched to the visible surroundings
    w = (good & (tab < .001)).astype(np.float32); num = cv2.GaussianBlur(np.clip(first.mean(2) / np.maximum(model.mean(2), 6), .4, 2.) * w, (0, 0), 9); den = cv2.GaussianBlur(w, (0, 0), 9); r = ((num + .02) / (den + .02))[..., None]; r = np.where((tab < .5)[..., None], r, 1)
    return first * a[..., None] + model * r * (1 - a[..., None])

def render_videos(IN, OUT, P, cam, t, tip, poses):
    dims = P['dims']; first = cv2.imread(os.path.join(IN, 'first.png'))[:, :, ::-1].astype(np.float32); mask = cv2.imread(os.path.join(IN, 'mask_T.png'), 0) > 127; q0 = poses[0]
    # block colours: top face of the first image (robust, close to the usual red), sides darker
    px = first[silhouette(q0, dims, cam) & mask]; px = px[(px[:, 0] > 70) & (px[:, 0] > 1.7 * px[:, 1])]; ref = np.array([152., 31, 26]); g = np.clip(np.percentile(px[:, 0], 70) / 152., .92, 1.10) if len(px) > 50 else 1.; red = (ref * g, np.array([115., 22, 18]) * g)
    # table: fitted smooth shading, brightness taken from the free table pixels of the first image
    ms, _ = robot(tip[0]); _, hit, *_ = raster(ms, cam, 1); bad = np.zeros(H * W, np.uint8); bad[hit] = 1; bad = cv2.dilate(bad.reshape(H, W) | mask.astype(np.uint8), np.ones((25, 25), np.uint8)); Y, X = np.mgrid[80:226:2, 6:314:2]; k = bad[Y, X] == 0; u = np.c_[X[k], Y[k]].astype(float); xy = cam.unproject(u); col = first[Y[k], X[k]]
    coef = np.array(P['table']); k = (np.abs(xy[:, 1] + .06) < .5) & (col.min(1) > 120); coef = coef * (np.clip(np.median(col[k] / (basis(xy[k, 0], xy[k, 1]) @ coef), 0), .8, 1.2) if k.sum() > 200 else 1)
    v1 = View(cam, dims, coef, red); v2 = View(look_at((1.02, .70, .74), (.455, -.085, .045), 268.), dims, coef, red); plate = background(first, mask, v1, red, tip[0], q0, dims)
    w1, w2 = writer(os.path.join(OUT, 'camera.mp4')), writer(os.path.join(OUT, 'novel.mp4'))
    start = time.time(); n = len(t)
    for i in range(n):
        if i > 4 and v1.ss > 1 and (time.time() - start) / i * n > 420:                # very slow machine: coarser pictures, so that the run ends in time
            v1, v2 = View(cam, dims, coef, red, 1), View(v2.cam, dims, coef, red, 1)
        ms, L = robot(tip[i]); ms.append(block(poses[i], dims)); sr = shadow(L); sa = 1 - (1 - sr) * (1 - shadow(block_parts(poses[i], dims)))
        for v, wr, pl in ((v1, w1, plate), (v2, w2, None)):
            im, _ = v.frame(ms, sa, sr, pl); im = cv2.GaussianBlur(im, (0, 0), .45); wr.add(np.clip(im + .5, 0, 255).astype(np.uint8))
    w1.close(); w2.close()
