"""camera.mp4 and novel.mp4: shaded ray casting over a background made from the
given first frame (the mug and the arm in it are painted over with nearby table)."""
import numpy as np, cv2, imageio_ffmpeg
from scipy.spatial.transform import Rotation as Ro
import scene, render
from scene import CAMPOS, CR, CAM, W, H, ray_dirs, on_plane, proj
import physics as ph

LIGHTS = np.array([[.40, .17, 2.2], [-1.15, .25, 2.2], [.55, -1.1, 2.2], [.95, 1.0, 2.2]]); LW = np.array([.13, .05, .036, .018]); LR = .08
def light_points():
    P = []; w = []
    for L, a in zip(LIGHTS, LW):
        for q in np.arange(5) * 2 * np.pi / 5: P.append(L + LR * np.array([np.cos(q), np.sin(q), 0])); w.append(a / 5)
    return np.array(P), np.array(w)
LP, LPW = light_points()
STATIC = ('silver:1', 'grey:2')     # foot of the arm, already in the picture

def paint_over(img, hole, bad):
    """replace the pixels of `hole` by a shifted piece of the same picture that fits
    best along the border; `bad` pixels may not be used as source"""
    hole = hole.astype(np.uint8); ys, xs = np.where(hole); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    ring = (cv2.dilate(hole, np.ones((9, 9), np.uint8)) > 0) & (hole == 0) & ~bad; g = cv2.GaussianBlur(img, (0, 0), 1.).astype(np.float32); ry, rx = np.where(ring); hy, hx = np.where(hole > 0); best = None
    for dy in range(-120, 121, 4):
        for dx in range(-160, 161, 4):
            if y0 + dy < 0 or y1 + dy > H or x0 + dx < 0 or x1 + dx > W or bad[hy + dy, hx + dx].any(): continue
            a, b = ry + dy, rx + dx; ok = (a >= 0) & (a < H) & (b >= 0) & (b < W)
            if ok.mean() < .8: continue
            e = np.abs(g[ry[ok], rx[ok]] - g[a[ok], b[ok]]).mean() + .01 * np.hypot(dx, dy)
            if best is None or e < best[0]: best = (e, dy, dx)
    if best is None: return cv2.inpaint(img, hole, 5, cv2.INPAINT_TELEA)
    _, dy, dx = best; src = np.roll(img, (-dy, -dx), (0, 1)).astype(np.float32)
    # smooth offset that matches the border
    d = np.where(ring[..., None], img.astype(np.float32) - src, 0); w = ring.astype(np.float32); s = max(6., .35 * max(y1 - y0, x1 - x0))
    off = cv2.GaussianBlur(d, (0, 0), s) / (cv2.GaussianBlur(w, (0, 0), s)[..., None] + 1e-4); a = cv2.GaussianBlur((cv2.dilate(hole, np.ones((3, 3), np.uint8)) > 0).astype(np.float32), (0, 0), 1.)[..., None]
    return np.clip(img * (1 - a) + (src + np.clip(off, -9, 9)) * a, 0, 255).astype(np.uint8)

def clean_plate(img, mask, r, q0, j0, tree):
    """first frame without mug and arm"""
    r.pose(q0, j0); U, V = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float)); g, t, _ = r.cast(CAMPOS, ray_dirs(U, V)); g = g.reshape(H, W); k = r.kind[g]
    b, gg, rr = [img[..., c].astype(int) for c in range(3)]
    base = np.isin(r.gname, STATIC); foot = (g >= 0) & base[g]
    arm = (g >= 0) & r.robot[g] & ~foot; blue = (b > 185) & (gg > 175) & (rr > 130) & (b - rr > 18); blue[60:] = False; blue[:, :395] = False; blue[:, 520:] = False
    arm = cv2.dilate((arm | blue).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0; arm &= ~foot
    m = cv2.dilate((mask > 0).astype(np.uint8), np.ones((9, 9), np.uint8)); sh = np.zeros_like(m); ys, xs = np.where(mask > 0); cv2.ellipse(sh, (int(xs.mean() + 2), int(ys.max() + 2)), (int(np.ptp(xs) * .95), 46), 0, 0, 360, 1, -1); yy, xx = np.mgrid[0:H, 0:W]; T = on_plane(xx, yy, 0.); sh &= (T[..., 1] > MATY[0] + .012) & (T[..., 1] < MATY[1]) & (T[..., 0] < MATX[1]); m = (m | sh) > 0
    wood = cv2.dilate(scene.wood_mask(img).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    sat = np.max(img, 2).astype(int) - np.min(img, 2); mat = (sat < 34) & (img.mean(2) > 55) & (img.mean(2) < 175); mat = cv2.morphologyEx(mat.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); mat = cv2.erode(mat, np.ones((5, 5), np.uint8)) > 0
    out = paint_over(img, m & ~wood, m | wood | ~mat | arm)
    if arm.any(): out = paint_over(out, arm, arm | foot | mat | wood | (m > 0) | (out[..., 0].astype(int) - out[..., 2] < 25))
    return out

def colours(r, g, P, N, D):
    """shade hit points: g geom ids, P world points, N normals, D view directions"""
    k = r.kind[g]; C = np.zeros((len(g), 3), np.float32); gb = r.m.geom_bodyid[g]
    for n, c in render.COL.items():
        if n not in ('green', 'wood'): C[k == n] = c
    C[k == 'mug'] = render.COL['green']; C[k == 'tree'] = render.COL['wood']; N = N.copy()
    X = np.einsum('nji,nj->ni', r.d.xmat[gb].reshape(-1, 3, 3), P - r.d.xpos[gb])     # local coordinates
    w = r.mugw[g]
    if w.any():      # round wall instead of facets
        x = X[w]; rad = np.linalg.norm(x[:, :2], axis=1); u = np.c_[x[:, :2] / rad[:, None], 0*rad]; side = np.where(rad > (ph.MUG['Rb'] + ph.MUG['Rt']) / 2 - ph.MUG['t'] / 2, 1., -1.); top = x[:, 2] > ph.MUG['H'] - .0004
        n = u * side[:, None]; n[top] = [0, 0, 1]; N[w] = np.einsum('nij,nj->ni', r.d.xmat[gb[w]].reshape(-1, 3, 3), n); c = C[w]; c[top] = (172, 268, 226); c[(side < 0) & ~top] = np.array(render.COL['green']) * .93; C[w] = c
    C[np.array([q == 'mbot' for q in r.gname])[g]] *= .86
    o = k == 'orange'
    if o.any():      # ribs of the fin-ray fingers
        x = X[o]; loc = np.einsum('nji,nj->ni', r.d.xmat[gb[o]].reshape(-1, 3, 3), N[o]); side = np.abs(loc[:, 1]) > .7; a = np.abs(x[:, 0]); z = x[:, 2]; ph_ = ((z + .55 * a) / .0062) % 1; back = .0400 - np.clip(z - .158, 0, 1) * (.032 / .0875)
        gap = side & (ph_ < .5) & (a > .0035) & (a < back - .0035); c = C[o]; c[gap] = (38, 98, 212); c[~side] = c[~side] * .92; C[o] = c
    fl = (N * D).sum(1) > 0; N[fl] *= -1
    amb = .66 + .08 * N[:, 2] + .12 * np.abs((N * D).sum(1)); dif = np.zeros(len(g)); spc = np.zeros(len(g))
    for L, a in zip(LIGHTS, (.16, .09, .08, .05)):
        v = L - P; v /= np.linalg.norm(v, axis=1, keepdims=True); nl = np.clip((N * v).sum(1), 0, 1); dif += a * nl; h = v - D; h /= np.linalg.norm(h, axis=1, keepdims=True); spc += 1.6 * a * np.clip((N * h).sum(1), 0, 1)**40
    s = np.clip(amb + dif, 0, np.where(k == 'mug', .92, 1.12))[:, None]; gl = np.where(np.isin(k, ('silver', 'blue', 'mug')), 60., np.where(np.isin(k, ('orange', 'dark', 'grey')), 25., 8.))[:, None]
    return np.clip(C * s + spc[:, None] * gl, 0, 255)

class View:
    def __init__(s, pos, D, SS): s.pos = pos; s.D = D; s.SS = SS
def shadow(r, P, skip_tree=True):
    """light arriving at the points P, 1 = no robot or mug in the way"""
    o = np.zeros(len(P), np.float32); ok = np.isfinite(P).all(1); Q = P[ok]
    for L, w in zip(LP, LPW):
        v = Q - L; d = np.linalg.norm(v, axis=1); g, t, _ = r.cast(L, v / d[:, None]); b = (g >= 0) & (t < d - .006)
        if skip_tree: b &= r.kind[g] != 'tree'
        o[ok] += w * b
    return 1 - o

def lookat(pos, to, foc):
    z = np.array(to, float) - pos; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); y = np.cross(z, x)
    return np.stack([x, y, z]), foc

def table_texture(plate, tree):
    """top view of the table plane (5 mm grid is too coarse, 2.5 mm used) from the plate"""
    res = .0025; X, Y = np.meshgrid(np.arange(-1.75, .55, res), np.arange(-1.15, 1.25, res)); uv = proj(np.stack([X, Y, 0*X], -1)).astype(np.float32)
    d = (np.stack([X, Y, 0*X], -1) - CAMPOS) @ CR.T; vis = (d[..., 2] > .1) & (uv[..., 0] > 1) & (uv[..., 0] < W - 2) & (uv[..., 1] > 1) & (uv[..., 1] < H - 2)
    T = cv2.remap(plate, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); return T, vis, (X, Y, res)

def write(OUT, img, mask, rob, x, Q, r, tree):
    n = len(x); J = np.array([np.interp(x, np.arange(n), rob['joints'][:, a]) for a in range(6)]).T
    plate = clean_plate(img, mask, r, Q[0], J[0], tree)
    camera(f'{OUT}/camera.mp4', plate, J, Q, r); novel(f'{OUT}/novel.mp4', plate, J, Q, r, tree)

def writer(path): 
    w = imageio_ffmpeg.write_frames(path, (W, H), fps=10, codec='libx264', quality=None, output_params=['-crf', '16', '-pix_fmt', 'yuv420p', '-threads', '1'], macro_block_size=1); w.send(None); return w

def supers(SS): o = (np.arange(SS) + .5) / SS - .5; return np.meshgrid((np.arange(W)[:, None] + o).ravel(), (np.arange(H)[:, None] + o).ravel())

def camera(path, plate, J, Q, r, only=None):
    SS = 3; U, V = supers(SS); D = ray_dirs(U, V); LQ = 4; yy, xx = np.mgrid[LQ/2 - .5:H:LQ, LQ/2 - .5:W:LQ]; DL = ray_dirs(xx, yy).reshape(-1, 3); PT = on_plane(xx, yy, 0.).reshape(-1, 3)
    far = (np.abs(PT[:, 0]) > 3) | (np.abs(PT[:, 1]) > 3); r.pose(Q[0], J[0]); g, t, _ = r.cast(CAMPOS, DL); tr = (g >= 0) & (r.kind[g] == 'tree'); PT[tr] = CAMPOS + DL[tr] * t[tr, None]; PT[far & ~tr] = np.nan
    # the light of the first frame, without the painted-over mug
    import mujoco
    mid = r.m.body('mug').mocapid[0]; r.d.mocap_pos[mid] = [0, 0, -5]; mujoco.mj_kinematics(r.m, r.d); S0 = shadow(r, PT); w = None if only else writer(path); out = []; pf = plate.astype(np.float32); rng = np.random.default_rng(0)
    for i in (only if only else range(len(Q))):
        r.pose(Q[i], J[i]); S = (shadow(r, PT) / S0).reshape(yy.shape); S = cv2.resize(cv2.GaussianBlur(S, (0, 0), 1.0), (W, H), interpolation=cv2.INTER_CUBIC); fr = pf * S[..., None]
        g, t, N = r.cast(CAMPOS, D, True); hit = (g >= 0) & (r.kind[g] != 'tree'); base = np.isin(r.gname, STATIC); hit &= ~base[g]
        a = np.zeros(len(g), np.float32); C = np.zeros((len(g), 3), np.float32); DD = D.reshape(-1, 3)[hit]; a[hit] = 1; C[hit] = colours(r, g[hit], CAMPOS + DD * t[hit, None], N[hit], DD)
        a = cv2.resize(a.reshape(U.shape), (W, H), interpolation=cv2.INTER_AREA)[..., None]; C = cv2.resize(C.reshape(U.shape + (3,)), (W, H), interpolation=cv2.INTER_AREA)
        fr = np.clip(fr * (1 - a) + C, 0, 255).astype(np.uint8)
        if only: out.append(fr)
        else: w.send(np.ascontiguousarray(fr[..., ::-1]))
    if only: return out
    w.close()

def novel(path, plate, J, Q, r, tree, only=None):
    """a camera on the other side of the table, looking back over the mug to the tree"""
    pos = np.array([-1.42, .02, .44]); SS = 2; M, foc = lookat(pos, [-.50, -.26, .17], 480.); U, V = supers(SS)
    D = np.stack([(U - W/2 + .5) / foc, (V - H/2 + .5) / foc, np.ones_like(U)], -1) @ M; D /= np.linalg.norm(D, axis=-1, keepdims=True); DF = D.reshape(-1, 3)
    T, vis, (X, Y, res) = table_texture(plate, tree); t0 = np.where(DF[:, 2] < -1e-3, -pos[2] / np.minimum(DF[:, 2], -1e-3), np.nan); PT = pos + DF * t0[:, None]
    # static background: textured table plane, floor and wall
    r.pose(Q[0], None); foot = r
    # hide what the tree covers in the plate
    G, tt, _ = r.cast(CAMPOS, ((np.stack([X, Y, 0*X], -1) - CAMPOS) / np.linalg.norm(np.stack([X, Y, 0*X], -1) - CAMPOS, axis=-1, keepdims=True)).reshape(-1, 3)); cov = ((G >= 0) & (r.kind[G] == 'tree')).reshape(X.shape); cov = cv2.dilate(cov.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
    sat = T.max(2).astype(int) - T.min(2); blue = (T[..., 0].astype(int) - T[..., 2] > 25); mat = vis & (sat < 34) & (T.mean(2) > 55) & (T.mean(2) < 170) & ~cov; medm = np.median(T[mat], 0); medb = np.median(T[vis & blue & (X > -.6)], 0) if (vis & blue & (X > -.6)).any() else np.array([150., 110, 70])
    T = fill_cov(T, cov & vis, vis)
    tex, edge = table_model(T, vis, X, Y, medm, medb)
    ix = (PT[:, 0] - X[0, 0]) / res; iy = (PT[:, 1] - Y[0, 0]) / res; inside = (ix > 1) & (ix < X.shape[1] - 2) & (iy > 1) & (iy < X.shape[0] - 2) & np.isfinite(ix); ix = np.where(inside, ix, 0).astype(np.float32).reshape(U.shape); iy = np.where(inside, iy, 0).astype(np.float32).reshape(U.shape)
    bgc = cv2.remap(tex, ix, iy, cv2.INTER_LINEAR).reshape(-1, 3).astype(np.float32); on = inside & (cv2.remap(edge.astype(np.float32), ix, iy, cv2.INTER_LINEAR).ravel() > .5)
    sky = np.clip(178 + 60 * DF[:, 2], 90, 205)[:, None] * np.array([1.0, 1.0, .985]); bg = np.where(on[:, None], bgc, sky).astype(np.float32)
    LQ = 4; yy, xx = np.mgrid[LQ/2 - .5:H:LQ, LQ/2 - .5:W:LQ]; DL = (np.stack([(xx - W/2 + .5) / foc, (yy - H/2 + .5) / foc, np.ones_like(xx)], -1) @ M).reshape(-1, 3); DL /= np.linalg.norm(DL, axis=1, keepdims=True)
    tl = np.where(DL[:, 2] < -1e-3, -pos[2] / np.minimum(DL[:, 2], -1e-3), np.nan); PL = pos + DL * tl[:, None]; PL[(np.abs(PL) > 2.5).any(1)] = np.nan
    w = None if only else writer(path); out = []
    for i in (only if only else range(len(Q))):
        r.pose(Q[i], J[i]); S = shadow(r, PL, False).reshape(yy.shape); S = cv2.resize(cv2.GaussianBlur(np.nan_to_num(S, nan=1.), (0, 0), 1.), (W * SS, H * SS), interpolation=cv2.INTER_LINEAR).ravel()
        fr = bg * np.where(on, S, 1.)[:, None].astype(np.float32); g, t, N = r.cast(pos, D, True); hit = (g >= 0) & (~on | (t < t0 + 1e-3)); fr[hit] = colours(r, g[hit], pos + DF[hit] * t[hit, None], N[hit], DF[hit])
        fr = np.clip(cv2.resize(fr.reshape(U.shape + (3,)).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)
        if only: out.append(fr)
        else: w.send(np.ascontiguousarray(fr[..., ::-1]))
    if only: return out
    w.close()

MATX = (-1.75, -.13); MATY = (-.625, .305); TABX = (-1.75, .45); TABY = (-.655, .42)     # grey mat and metal table, base frame (m)
def fill_cov(T, cov, vis):
    """table behind the tree: smooth colour from around it plus the grain of the mat"""
    w = (vis & ~cov).astype(np.float32); F = T.astype(np.float32); lo = cv2.GaussianBlur(F * w[..., None], (0, 0), 14) / (cv2.GaussianBlur(w, (0, 0), 14)[..., None] + 1e-3); gr = F - lo; gr[w == 0] = 0
    src = np.roll(gr, (0, 90), (0, 1)); a = cv2.GaussianBlur(cov.astype(np.float32), (0, 0), 2)[..., None]; return np.clip(F * (1 - a) + (lo + src) * a, 0, 255).astype(np.uint8)
def table_model(T, ok, X, Y, medm, medb):
    """the table as seen in the first frame; parts it does not show get the median colours"""
    mat = (X > MATX[0]) & (X < MATX[1]) & (Y > MATY[0]) & (Y < MATY[1]); tab = (X > TABX[0]) & (X < TABX[1]) & (Y > TABY[0]) & (Y < TABY[1]); strip = tab & (Y >= MATY[1]) & (X < MATX[1])
    rng = np.random.default_rng(1); no = cv2.GaussianBlur(rng.normal(0, 1, X.shape), (0, 0), 1.5) * 9; F = np.where(mat[..., None], medm, medb); F[strip] = (78, 70, 62)
    # perforation of the metal
    dots = tab & ~mat & (np.hypot((X + 5) % .025 - .0125, (Y + 5) % .025 - .0125) < .003); F[dots] *= .5; F = F + no[..., None]
    a = cv2.GaussianBlur(cv2.erode((ok & tab).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 3)[..., None]; return np.clip(T * a + F * (1 - a), 0, 255).astype(np.uint8), tab
