"""Pictures: camera.mp4 (recorded camera) and novel.mp4 (another viewpoint). The table picture is made from the given first frame."""
import numpy as np, cv2, imageio_ffmpeg
import core, ren, robot

RED = np.array([20., 0, 150.]); LIGHT = np.array([.25, -.2, -1.]); LIGHT /= np.linalg.norm(LIGHT)

def fill(im, hole):
    """Smooth fill of holes (push-pull)."""
    im = im.astype(np.float32); w = (~hole).astype(np.float32); lv = [(im * w[..., None], w)]
    while min(lv[-1][1].shape) > 2:
        a, b = lv[-1]; s = ((b.shape[1] + 1) // 2, (b.shape[0] + 1) // 2)
        a2 = cv2.resize(cv2.GaussianBlur(a, (5, 5), 1), s, interpolation=cv2.INTER_AREA); b2 = cv2.resize(cv2.GaussianBlur(b, (5, 5), 1), s, interpolation=cv2.INTER_AREA)
        n = np.maximum(b2, 1e-6); g = np.minimum(1, b2 * 4); lv.append((a2 / n[..., None] * g[..., None], g))
    cur = lv[-1][0] / np.maximum(lv[-1][1], 1e-6)[..., None]
    for a, b in lv[-2::-1]:
        up = cv2.resize(cur, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR); cur = a + (1 - np.clip(b, 0, 1))[..., None] * up
    soft = cv2.GaussianBlur(cur, (0, 0), 3); m = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1)[..., None]; m = np.where(hole[..., None], m, 0)
    return cur * (1 - m) + soft * m

def line_mask(cam, P, shape=224, w=1):
    m = np.zeros((shape, shape), np.uint8); s = shape / 224; Q = np.c_[np.array(P['scene']['frame']), np.full(4, P['phys']['zt'])]
    u, v, _ = cam.project(Q); cv2.polylines(m, [np.round(np.c_[(u + .5) * s - .5, (v + .5) * s - .5] * 16).astype(np.int32)], True, 255, w, cv2.LINE_AA, 4); return m

def tape_mask(cam, P):
    m = np.zeros((224, 224), np.uint8)
    for t in P['scene']['tapes']:
        q = np.array(t); u, v, _ = cam.project(np.c_[q, np.full(4, P['phys']['zt'])]); cv2.fillPoly(m, [np.round(np.c_[u, v] * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return m

def plates(first, mask, F0, cam, P):
    """Empty table as the camera sees it, and the bare table colour (without lines, tapes, base plates)."""
    b, g, r = [first[..., c].astype(int) for c in range(3)]
    robot0 = cv2.dilate((F0.id > 0).astype(np.uint8), np.ones((9, 9))) > 0
    red = cv2.dilate(((mask > 0) | ((r - g > 25) & (r - b > 10))).astype(np.uint8), np.ones((7, 7))) > 0
    pale = cv2.dilate(((r > 135) & (g > 125)).astype(np.uint8), np.ones((5, 5))) > 0
    lines = line_mask(cam, P, w=2) > 0; tapes = cv2.dilate(tape_mask(cam, P), np.ones((5, 5))) > 0
    near = cv2.dilate((F0.id > 0).astype(np.uint8), np.ones((31, 31))) > 0
    wall = np.zeros((224, 224), bool); wall[:7] = True; low = np.zeros((224, 224), bool); low[188:] = True
    hole = (robot0 | red | (pale & near)) & ~low
    hole_wall = hole & wall
    bare = fill(first, hole | lines | tapes | pale | wall | low)
    # wall strip above the table edge: fill along the rows only
    plate = first.astype(np.float32).copy(); h = hole & ~wall; plate[h] = bare[h]
    if hole_wall.any():
        cols = ~hole_wall[:7].any(0)
        for y in range(7):
            for c in range(3): plate[y, hole_wall[y], c] = np.interp(np.nonzero(hole_wall[y])[0], np.nonzero(cols)[0], first[y, cols, c]) if cols.any() else 230
    # lines and tapes inside the filled part
    ln = (line_mask(cam, P, 224 * 4, 3).reshape(224, 4, 224, 4).mean((1, 3)) / 255 * h)[..., None]; plate = plate * (1 - .75 * ln) + np.array([60, 45, 25]) * .75 * ln
    tp = (tape_mask(cam, P) / 255. * h)[..., None]; plate = plate * (1 - tp) + np.array([140, 235, 235]) * tp
    return plate, bare

class Shadows:
    """Soft shadows on the table: what stands between the table and a light above it, blurred more the higher it is."""
    def __init__(s, P):
        s.h = .003; s.lo = np.array([-.25, -.45]); s.n = (int(1.35 / s.h), int(1.5 / s.h)); s.zt = P['phys']['zt']
    def uv(s, X):
        t = (X[..., 2] - s.zt) / -LIGHT[2]; return np.stack([(X[..., 0] + LIGHT[0] * t - s.lo[0]) / s.h, (X[..., 1] + LIGHT[1] * t - s.lo[1]) / s.h], -1)
    def make(s, V, X, R0):
        T = V.reshape(-1, 3, 3); z = T[..., 2].mean(1) - s.zt; q = s.uv(T); out = np.ones((s.n[1], s.n[0]), np.float32)
        for a, b, sig, k in ((-.05, .04, 3, .33), (.04, .12, 9, .20), (.12, .5, 26, .12)):
            m = np.zeros((s.n[1], s.n[0]), np.uint8); sel = (z >= a) & (z < b)
            if sel.any():
                for t in np.round(q[sel] * 16).astype(np.int32): cv2.fillConvexPoly(m, t, 255, cv2.LINE_8, 4)
                out *= 1 - k * cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), sig)
        m = np.zeros((s.n[1], s.n[0]), np.uint8)
        for a, b in np.round(s.uv(X) * 16).astype(np.int32): cv2.circle(m, (int(a), int(b)), int(R0 / s.h * 16), 255, -1, cv2.LINE_8, 4)
        s.red = np.clip(cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.6) * 1.5 - .35, 0, 1) * .9   # red light between close beads
        out *= 1 - .45 * cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.3); return out
    def look(s, S, xy, bv=1):
        return cv2.remap(S, ((xy[..., 0] - s.lo[0]) / s.h).astype(np.float32), ((xy[..., 1] - s.lo[1]) / s.h).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bv)

def table_rays(cam, W, H, S, zt, W0, H0):
    """World x, y where the ray of every pixel meets the table; valid where it does."""
    u, v = np.meshgrid((np.arange(W) + .5) / S - .5, (np.arange(H) + .5) / S - .5); uv = np.stack([u, v], -1).reshape(-1, 2)
    y = (uv - cam.c) / [cam.f, cam.f * cam.asp]; x = y.copy()
    for _ in range(4): x = y / (1 + cam.k1 * (x ** 2).sum(-1, keepdims=True))
    d = np.c_[x, np.ones(len(x))] @ cam.R; ok = d[:, 2] < -1e-3; t = np.where(ok, (zt - cam.C[2]) / np.where(ok, d[:, 2], -1), 0)
    return (cam.C[:2] + d[:, :2] * t[:, None]).reshape(H, W, 2).astype(np.float32), ok.reshape(H, W), d.reshape(H, W, 3)

def bead_colours(n):
    r = np.random.default_rng(5); c = np.array([36., 2., 252.]) + r.normal(0, 1, (n, 1)) * np.array([14, 8, 16]) ; return np.clip(c, 0, 255)

def bristle_colour(base):
    r = np.random.default_rng(3); tint = r.normal(0, 1, 512)
    def fn(M, B, L):
        nx, ny, nk = B.shape[:3]; s = np.linspace(0, 1, nk); f = lambda n: np.tile(1 - .10 * s, n)
        C = np.array(base, float)[None] * np.concatenate([f(nx), f(nx), f(ny), f(ny)])[:, None]
        i = np.concatenate([np.repeat(np.arange(nx), nk), np.repeat(np.arange(nx) + 100, nk), np.repeat(np.arange(ny) + 200, nk), np.repeat(np.arange(ny) + 300, nk)])
        return np.clip(C * (1 + .035 * tint[i])[:, None], 0, 255)
    return fn
COL = lambda n: dict(bead=bead_colours(n), bristle=dict(right=bristle_colour((246, 243, 242)), left=bristle_colour((190, 226, 240))))

class Writer:
    def __init__(s, path, W, H, fps=10):
        s.w = imageio_ffmpeg.write_frames(path, (W, H), fps=fps, codec='libx264', pix_fmt_in='rgb24', macro_block_size=1, output_params=['-crf', '16', '-preset', 'veryfast', '-threads', '1']); s.w.send(None)
    def add(s, im): s.w.send(np.ascontiguousarray(np.clip(im, 0, 255).astype(np.uint8)[..., ::-1]))
    def close(s): s.w.close()

def look_at(C, T, f, W, H):
    C, T = np.array(C, float), np.array(T, float); z = T - C; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x)
    from scipy.spatial.transform import Rotation as Ro
    return core.Camera(f, 1., [W / 2 - .5, H / 2 - .5], Ro.from_matrix(np.stack([x, np.cross(z, x), z])).as_rotvec(), C)

def static_scene(P):
    """Base plates of the two arms (only for the other viewpoint)."""
    V, N, C = [], [], []; zt = P['phys']['zt']
    for y0 in (0., P['left_base'][1]):
        v, f = robot.box([-.11, y0 - .145, zt], [.048, y0 + .145, zt + .010], (4, 6, 1)); v = v[f]; n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True)
        V.append(v.reshape(-1, 3)); N.append(np.repeat(n, 3, 0)); C.append(np.full((len(V[-1]), 3), 52.))
    V, N, C = map(np.concatenate, (V, N, C)); return V, N, C, np.full(len(V) // 3, 9)

FAR = ('base', 'shoulder', 'upper', 'elbow')
def videos(first, mask, X, B, R, P, out, budget=430.):
    import os, time
    t0 = time.time()
    cam = core.camera(P); zt = P['phys']['zt']; R0 = P['phys']['R0']; col = COL(X.shape[1]); n = len(X); sh = Shadows(P)
    F0 = ren.Frame(224, 224); V, N, C, I = R.mesh(0, FAR); F0.tris(ren.to_px(cam, V, 1), np.arange(len(V)).reshape(-1, 3), C, I)
    for b, s in enumerate(('right', 'left')): M, f = robot.bristle_mesh(B[0, b], P); F0.tris(ren.to_px(cam, M, 1), f, np.zeros_like(M), np.full(len(f), 2))
    plate, bare = plates(first, mask, F0, cam, P)
    S = 3; W = 224 * S; xy, ok, _ = table_rays(cam, W, W, S, zt, 224, 224); bg = cv2.resize(plate, (W, W), interpolation=cv2.INTER_CUBIC)
    keep = np.clip((xy[..., 0] - .06) / .16, 0, 1); keep[:7 * S] = 0; keep = np.where(ok, keep, 0)[..., None]   # near the arm bases the first frame has its own shadows
    # other viewpoint: low, from the left side of the table
    w2, h2, S2 = 640, 480, 2; nov = look_at(P['scene']['novel_from'], P['scene']['novel_to'], P['scene']['novel_f'], w2, h2)
    xy2, ok2, d2 = table_rays(nov, w2 * S2, h2 * S2, S2, zt, w2, h2); Q = np.concatenate([xy2, np.full(xy2.shape[:2] + (1,), zt, np.float32)], -1)
    u, v, z = cam.project(Q); inb = (z > .02); u = np.where(inb, u, 111); v = np.where(inb, v, 223)
    tb = cv2.GaussianBlur(bare, (0, 0), 1.5); bg2 = cv2.remap(tb, np.clip(u, 2, 221).astype(np.float32), np.clip(v, 9, 185).astype(np.float32), cv2.INTER_LINEAR).astype(np.float32)
    far = np.clip(np.hypot(xy2[..., 0] - .33, xy2[..., 1] - .3) - .38, 0, .6)[..., None] / .6; bg2 = bg2 * (1 - far) + np.array([150, 138, 62]) * far
    def onplane(q):  # table polygon -> pixels of the novel view
        a = ren.to_px(nov, np.c_[np.asarray(q), np.full(len(q), zt)], S2); return np.round(a[:, :2] * 16).astype(np.int32)
    m = np.zeros(bg2.shape[:2], np.uint8); fr = np.array(P['scene']['frame']); c0 = fr.mean(0); lw = .0009
    cv2.fillPoly(m, [onplane(c0 + (fr - c0) * (1 + lw / .155)), onplane(c0 + (fr - c0) * (1 - lw / .155))[::-1]], 255, cv2.LINE_AA, 4); a = (m / 255.)[..., None]; bg2 = bg2 * (1 - a * .85) + np.array([45, 35, 22]) * a * .85
    m[:] = 0; [cv2.fillPoly(m, [onplane(t)], 255, cv2.LINE_AA, 4) for t in P['scene']['tapes']]; a = (m / 255.)[..., None]; bg2 = bg2 * (1 - a) + np.array([140, 232, 235]) * a
    tableok = ok2 & (xy2[..., 0] < .80) & (xy2[..., 0] > -.45) & (xy2[..., 1] > -.55) & (xy2[..., 1] < 1.15)
    el = d2[..., 2] / np.linalg.norm(d2, axis=-1); room = (np.array([214, 216, 216]) + 25 * np.clip(el, -1, .6)[..., None]); bg2 = np.where(tableok[..., None], bg2, room).astype(np.float32)
    st = static_scene(P)
    w1 = Writer(os.path.join(out, 'camera.mp4'), 224, 224); wn = Writer(os.path.join(out, 'novel.mp4'), w2, h2); prev = None
    for k in range(n):
        if S2 == 2 and k >= 8 and (time.time() - t0) / k * n > budget:   # slow computer: less oversampling, same scene
            S2 = 1; bg2 = cv2.resize(bg2, (w2, h2), interpolation=cv2.INTER_AREA); xy2 = xy2[::2, ::2].copy(); tableok = tableok[::2, ::2]
        V = R.mesh(k)[0]; Bm = [robot.bristle_mesh(B[k, b], P) for b, s in enumerate(('right', 'left'))]
        T = np.concatenate([V] + [m_[f_].reshape(-1, 3) for m_, f_ in Bm]); shd = sh.make(T, X[k], R0); i_ = np.clip(((X[k, :, :2] - sh.lo) / sh.h).astype(int), 0, np.array(sh.n) - 1); sb = shd[i_[:, 1], i_[:, 0]]
        c = dict(col); c['bead'] = col['bead'] * np.clip(.35 + sb * 1.15, .5, 1)[:, None]
        F = ren.Frame(W, W); draw_scene(F, cam, S, R, k, X[k], B[k], P, c, LIGHT, skip=FAR)
        s = 1 - keep * (1 - sh.look(shd, xy)[..., None]); e = keep * sh.look(sh.red, xy, 0)[..., None]; im = np.where((F.id > 0)[..., None], F.col, bg * s * (1 - e) + RED * e); w1.add(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA))
        F = ren.Frame(w2 * S2, h2 * S2); draw_scene(F, nov, S2, R, k, X[k], B[k], P, c, LIGHT, extra=st)
        s = np.where(tableok, sh.look(shd, xy2), 1)[..., None]; e = np.where(tableok, sh.look(sh.red, xy2, 0), 0)[..., None]; im = np.where((F.id > 0)[..., None], F.col, bg2 * s * (1 - e) + RED * e); wn.add(cv2.resize(im, (w2, h2), interpolation=cv2.INTER_AREA))
    w1.close(); wn.close()

from scenedraw import draw_scene
