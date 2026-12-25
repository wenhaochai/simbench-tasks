"""Pictures: plate made from the first frame, shaded parts with a depth buffer, soft shadows, table reflection, motion blur."""
import numpy as np, cv2
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scene import Camera, raster
from shapes import robot_parts, box_parts

LIGHT = np.array([-.25, -.35, 1.]); LIGHT /= np.linalg.norm(LIGHT)
BACK = 310.6, -.0252                       # table edge at the wall in the picture: y = a + b x


def shade(col, n):
    """Diffuse light from above plus the pale sheen that upward and sideways faces show in the videos."""
    col = np.array(col, float); d = .80 + .30 * max(n @ LIGHT, 0) + .10 * -n[0]; up = max(n[2], 0)
    return np.clip(col * d + up ** 2 * np.array([26, 30, 24]) + max(-n[1], 0) * np.array([6, 8, 6]), 0, 255)


def fill(img, unknown):
    """Smooth membrane fill of unknown pixels (Laplace equation at quarter size)."""
    s = 4; H, W = unknown.shape; k = ~unknown; w = cv2.resize(k.astype(np.float32), (W // s, H // s), interpolation=cv2.INTER_AREA)
    sm = cv2.resize(img.astype(np.float32) * k[..., None], (W // s, H // s), interpolation=cv2.INTER_AREA); h, v = w.shape
    known = w > .95; val = np.where(known[..., None], sm / np.maximum(w, 1e-6)[..., None], 0); idx = -np.ones((h, v), int); un = np.argwhere(~known)
    if not len(un): return img.astype(np.float32)
    idx[~known] = np.arange(len(un)); r, c, a = [], [], []; b = np.zeros((len(un), 3)); deg = np.zeros(len(un))
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        y, x = un[:, 0] + dy, un[:, 1] + dx; ok = (y >= 0) & (y < h) & (x >= 0) & (x < v); i = np.arange(len(un))[ok]; y, x = y[ok], x[ok]; deg[i] += 1
        j = idx[y, x]; q = j >= 0; r += [i[q]]; c += [j[q]]; a += [-np.ones(q.sum())]; np.add.at(b, i[~q], val[y[~q], x[~q]])
    n = np.arange(len(un)); A = coo_matrix((np.r_[tuple(a) + (deg + 1e-6,)], (np.r_[tuple(r) + (n,)], np.r_[tuple(c) + (n,)])), shape=(len(un),) * 2).tocsc()
    val[~known] = spsolve(A, b); big = cv2.resize(val.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    m = cv2.GaussianBlur(cv2.dilate(unknown.astype(np.uint8), np.ones((5, 5))).astype(np.float32), (0, 0), 1.5)[..., None]; m = np.maximum(m, unknown[..., None])
    return img * (1 - m) + big * m


def draw_rings(img, cam, rings, h, where=None, aa=4):
    """Hand-drawn ring marks of the table, as thin annuli on the plane."""
    H, W = img.shape[:2]; cov = np.zeros((H, W), np.uint8); t = np.linspace(0, 2 * np.pi, 25)
    for x, y in rings:
        for r, v in ((.0037, 255), (.0019, 0)):
            u, z = cam.project(np.c_[x + r * np.cos(t), y + r * np.sin(t), np.full(25, h)])
            if z.min() > .05: cv2.fillPoly(cov, [np.round(u * 16).astype(np.int32)], v, cv2.LINE_AA, 4)
    m = cv2.GaussianBlur(cov.astype(np.float32) / 255, (0, 0), .55)[..., None] * .66
    if where is not None: m = m * where[..., None]
    return img * (1 - m) + np.array([48, 40, 42]) * m


def plate(first, robot_mask, cube_masks, cam, rings, h):
    """The empty scene from the first frame: robot, cubes, their shadows and reflections are filled in smoothly."""
    H, W = first.shape[:2]; img = first.astype(np.float32); Y, X = np.mgrid[:H, :W]; edge = BACK[0] + BACK[1] * X
    ch = first.max(2).astype(int) - first.min(2)
    u = cv2.dilate((robot_mask | ((X < 230) & (Y < 420) & (ch > 48))).astype(np.uint8), np.ones((13, 13))) > 0
    u |= (X < 175) & (Y > edge - 6) & (Y < 392)
    col = robot_mask.any(0); right = np.nonzero(col)[0].max() + 30 if col.any() else 0
    dark = cv2.GaussianBlur(img, (0, 0), 3).max(2) < 118; u |= dark & (X < right) & (Y < 392) & (Y > 60)   # cables
    for m in cube_masks:
        ys, xs = np.nonzero(m); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); w = x1 - x0
        u |= (X > x0 - .45 * w) & (X < x1 + .3 * w) & (Y > y0 - 5) & (Y < y1 + 14); u |= (X > x0 - 7) & (X < x1 + 7) & (Y >= y1) & (Y < y1 + .95 * (y1 - y0) + 10)
    u &= np.abs(Y - edge) >= 0
    out = img.copy(); wall = Y < edge
    a = fill(np.where(wall[..., None], img, 0), u | (Y > edge - 5)); b = fill(np.where(wall[..., None], 0, img), u | (Y < edge + 5))
    s = np.clip((Y - edge) / 5 + .5, 0, 1)[..., None]; mix = a * (1 - s) + b * s
    m = cv2.GaussianBlur(u.astype(np.float32), (0, 0), 1.2)[..., None]; m = np.maximum(m, u[..., None]); out = img * (1 - m) + mix * m
    out += np.random.default_rng(0).normal(0, .8, out.shape) * m
    return draw_rings(out, cam, rings, h, u.astype(np.float32))


class Scene:
    def __init__(s, p, out):
        s.p, s.o, s.parts, s.h = p, out, robot_parts(p['vis_w'], p['vis_z']), p['table']
        s.cubes = [('red', *box_parts([p['red']] * 3), (0, 0, 141))] + ([('black', *box_parts(p['black']), (4, 9, 10))] if 'black' in out else [])
        s.normals, s.first = [], []
        for _, V, F, _ in s.parts + s.cubes:
            N = np.array([np.cross(V[f] - V[f[0]], np.roll(V[f], -1, 0) - V[f[0]]).sum(0) for f in F]); s.normals.append(N / (np.linalg.norm(N, axis=1)[:, None] + 1e-15)); s.first.append([f[0] for f in F])
        r = np.random.default_rng(3); a = 2 * np.pi * (np.arange(14) + .5) / 14; q = .50 * np.sqrt((np.arange(14) * 5 % 14 + .5) / 14)
        s.lights = np.c_[-.05 + q * np.cos(a), -.42 + q * np.sin(a), np.ones(14)]     # area light above, as directions

    def items(s, i, k):
        for ln, V, F, c in s.parts:
            R, T = s.o['links'][ln]; yield 'robot', V @ R[i, k].T + T[i, k], F, c, R[i, k]
        for n, V, F, c in s.cubes:
            R, T = s.o[n]; yield n, V @ R[i, k].T + T[i, k], F, c, R[i, k]

    def frame(s, cam, bg, i, jitter, ks):
        """Mean picture of the sub-steps ks of frame i: motion blur and smooth edges."""
        H, W = bg.shape[:2]; acc = np.zeros((H, W, 3), np.float32); n = len(ks); jitter = [jitter[k] for k in ks]
        its = [list(s.items(i, k)) for k in ks]; c0 = cam.c.copy(); base = s.ground(cam, bg, its[n // 2]).astype(np.float32)
        cols = [[shade(c, v) for v in N @ R.T] for (_, _, _, c, R), N in zip(its[n // 2], s.normals)]
        for k in range(n):
            cam.c = c0 + jitter[k]; zb = np.zeros((H, W)); ids = np.zeros((H, W), np.uint8); im = base.copy(); UV, Z = cam.project(np.concatenate([it[1] for it in its[k]])); e = 0
            for (kind, X, F, _, R), N, fs, col in zip(its[k], s.normals, s.first, cols):
                uv, z = UV[e:e + len(X)], Z[e:e + len(X)]; e += len(X); lo, hi = uv.min(0), uv.max(0)
                if z.min() < .03 or min(hi) < 0 or lo[0] > W or lo[1] > H: continue
                M = N @ (cam.R @ R).T; d = (M * (X[fs] @ cam.R.T + cam.t)).sum(1); M = M / np.where(np.abs(d) < 1e-9, 1e-9, d)[:, None]      # plane of each face: 1/z = M . (x, y, 1)
                raster(uv, z, F, zb, ids, 1, col, im, np.c_[M[:, :2] / cam.f, M[:, 2] - M[:, :2] @ cam.c / cam.f])
            acc += im
        cam.c = c0; return np.clip(acc / n, 0, 255).astype(np.uint8)

    def ground(s, cam, bg, items):
        """Soft shadows and the faint mirror image on the table."""
        H, W = bg.shape[:2]; f = 2; sh = np.zeros((H // f, W // f), np.float32)
        S = [it[1] for it in items if len(it[1]) > 6]; cut = np.cumsum([len(X) for X in S])[:-1]; X = np.concatenate(S); a = np.maximum(X[:, 2] - s.h, 0)
        for d in s.lights:
            m = np.zeros((H // f, W // f), np.uint8)
            u, z = cam.project(np.c_[X[:, 0] - a * d[0], X[:, 1] - a * d[1], np.full(len(X), s.h)]); u = np.round(u / f * 16).clip(-1e6, 1e6).astype(np.int32)
            for q, w in zip(np.split(u, cut), np.split(z, cut)):
                if w.min() > .05: cv2.fillConvexPoly(m, cv2.convexHull(q), 1, cv2.LINE_8, 4)
            sh += m
        sh = cv2.resize(cv2.GaussianBlur(sh / len(s.lights), (0, 0), 2.2), (W, H))[..., None]; img = bg * (1 - .37 * sh * s.floor(cam, H, W))
        for kind, X, *_ in items:
            if kind not in ('red', 'black'): continue
            M = X.copy(); M[:, 2] = 2 * s.h - M[:, 2]; u, z = cam.project(M)
            if z.min() < .05: continue
            m = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(m, cv2.convexHull(np.round(u * 16).astype(np.int32)), 255, cv2.LINE_AA, 4)
            gap = max(X[:, 2].min() - s.h, 0); m = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 3 + 120 * gap, sigmaY=6 + 200 * gap)
            m = m[..., None] * (.13 if kind == 'red' else .09) * s.floor(cam, H, W); img = img * (1 - m) + (np.array([45, 62, 150]) if kind == 'red' else np.array([20, 24, 26])) * m
        return img

    def floor(s, cam, H, W):
        if getattr(cam, 'fl', None) is None:
            Y, X = np.mgrid[:H, :W].astype(float); uv = np.stack([X, Y], -1); d = cam.ray(uv); P = cam.on_plane(uv, s.h)
            cam.fl = ((d[..., 2] < -1e-3) & (P[..., 0] < s.wall())).astype(np.float32)[..., None]
        return cam.fl

    def wall(s):
        return s.p.get('wall_x', .8)


def novel_background(cam, src, plate_img, rings, h, wall):
    """Table and wall for a new view: colours of the plate averaged over image columns, rings drawn on the table plane."""
    W, H = cam.size; Y, X = np.mgrid[:H, :W].astype(float); uv = np.stack([X, Y], -1); d = cam.ray(uv); P = cam.on_plane(uv, h)
    fl = (d[..., 2] < -1e-3) & (P[..., 0] < wall); Pw = cam.eye + d * ((wall - cam.eye[0]) / np.where(np.abs(d[..., 0]) < 1e-6, 1e-6, d[..., 0]))[..., None]
    img = np.zeros((H, W, 3)); far = np.where(fl, P[..., 1], Pw[..., 1]); ref = np.arange(1.2, -1.6, -.01)
    for m, rows, x in ((fl, slice(340, 470), .1), (~fl, slice(20, 270), wall)):
        c = cv2.GaussianBlur(np.median(plate_img[rows], 0)[None].astype(np.float32), (0, 0), 40, borderType=cv2.BORDER_REPLICATE)[0]
        u = np.clip(src.project(np.c_[np.full(len(ref), x), ref, np.full(len(ref), h)])[0][:, 0], 60, 580); t = np.interp(-far[m], -ref, u)
        for k in range(3): img[..., k][m] = np.interp(t, np.arange(len(c)), c[:, k])
    edge = np.abs(P[..., 0] - wall) < .02; img[edge & fl] *= .93
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0) + np.random.default_rng(1).normal(0, .8, (H, W, 3))
    return draw_rings(img, cam, rings, h)
