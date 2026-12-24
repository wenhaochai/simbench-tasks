"""Draws the simulated scene: camera.mp4 (recorded camera) and novel.mp4 (another viewpoint)."""
import os, subprocess
import numpy as np, cv2, imageio_ffmpeg
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro
import sim
from sim import K, H, CAM, Cam, MAT, MATS, raster, tube, capsule, xf

SUN = np.array([.25, -.55, .8]); SUN /= np.linalg.norm(SUN)
COL = dict(pot=(150, 142, 112), potin=(122, 112, 88), wood=(140, 172, 205), white=(238, 226, 214), black=(48, 42, 40), metal=(178, 182, 186), metal2=(225, 225, 225), pad=(112, 104, 94),
           counter=(165, 195, 225), stove=(50, 44, 36), post=(110, 125, 145), front=(248, 246, 240), sink=(98, 94, 88), faucet=(125, 118, 112), wall=(62, 54, 44), floor=(88, 98, 108), edge=(140, 168, 198))   # BGR


def arm_mesh(hp):
    """forearm and base; fitted to the look of the arm in the calibration video"""
    p = sim.PAR; o = np.array([.40 + 1.7 * (p['oz'] + 1.29) + p['dx'], .36 - 3.4 * (p['oz'] + 1.29) + p['dy'], p['oz']]); w = lambda x: CAM.C + p['rs'] * (np.array(x) - CAM.C)
    a = hp + p['rs'] * (np.array([-.835, .528, .985]) - o); e = w([.70, .21, 6.06]); b = w([.1, .35, 3.4]); top = hp + sim.TILT @ sim.AXIS
    return [capsule(a, e, .52, 'white', 40), capsule(a + [0, 0, .1], top, .40, 'white', 40), capsule(e, b, .5, 'white', 32), tube([b, [b[0], b[1], -6]], .55, 'white', 20)]


def noise_free_fill(img, bad, surf):
    """fill bad pixels from known pixels of the same surface"""
    out = img.astype(np.float32).copy()
    for s in np.unique(surf[bad]):
        good = (surf == s) & ~bad; q = np.argwhere(bad & (surf == s))
        if good.sum() < 20: out[bad & (surf == s)] = COL[MATS[s]] if s >= 0 else (60, 50, 40); continue
        if s == MAT['stove']:                                  # smooth glass: a plane through its dark pixels
            g = np.argwhere(good & (img.max(2) < 90)); A = lambda p: np.c_[p / 100., np.ones(len(p))]
            if len(g) > 50: out[q[:, 0], q[:, 1]] = A(q) @ np.linalg.lstsq(A(g), img[g[:, 0], g[:, 1]].astype(float), rcond=None)[0]; continue
        g = np.argwhere(good); w = np.array([.35, 1.]) if s == MAT['post'] else np.array([1., 1.]); d, i = cKDTree(g * w).query(q * w, k=24); wt = 1 / (d + 1.) ** 2
        c = img[g[i][..., 0], g[i][..., 1]].astype(np.float32); out[q[:, 0], q[:, 1]] = (c * wt[..., None]).sum(1) / wt.sum(1)[:, None]
    f = cv2.GaussianBlur(out, (0, 0), 1.); m = cv2.erode(bad.astype(np.uint8), np.ones((3, 3))) > 0; edge = cv2.dilate(cv2.morphologyEx(np.where(surf < 0, 0, surf).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)), np.ones((3, 3))) > 0
    out[m & ~edge] = f[m & ~edge]; return out


def burner(world, rgb, where):
    """the ring and the red lamp of the front burner, drawn where the pot hid them"""
    c = CAM.ground(57.2, 87.7)[:2]; r = np.hypot(world[..., 0] - c[0], world[..., 1] - c[1]); a = rgb.copy()
    k = np.clip(1 - abs(r - .56) / .02, 0, 1)[..., None] * .5; a = a * (1 - k) + k * np.array([165, 160, 150.])
    k = np.clip((.30 - r) / .05, 0, 1)[..., None] * (.55 + .35 * np.cos(r / .3 * 9)[..., None]); a = a * (1 - k) + k * np.array([62, 45, 185.])
    return np.where(where[..., None], a, rgb)


class View:
    def __init__(s, cam, ss, clean=None, first=None):
        s.cam, s.ss, s.clean, s.is_rec = cam, ss, clean, first is not None; s.base = raster(sim.static_mesh(), cam, ss); n = cam.size * ss
        v, u = np.mgrid[:n, :n]; s.dir = cam.rays((u + .5) / ss, (v + .5) / ss); s.world = s.at(s.base[0])
    def at(s, Z): return s.cam.C + s.dir * np.where(np.isfinite(Z), Z, 30.)[..., None]

    def frame(s, o, extra=()):
        M = sim.pose_meshes(o) + arm_mesh(o[2]) + list(extra); Z, I, N = raster(M, s.cam, s.ss, s.base); W = s.at(Z)
        dyn = Z < s.base[0]; img = s.clean.copy()
        # contact shadow and light shadow on the static scene: march towards the light through simple proxies
        P = W[~dyn]; sh = np.zeros(len(P)); pc = o[0] + o[1] @ [0, 0, sim.HP / 2]; near = np.abs(P - pc).max(1) < 2.2; Q = P[near]
        for lam, wt in ((SUN, .28), (np.array([.05, -.1, 1.]), .30)):
            t = ((pc - Q) @ lam) / (lam @ lam); d = np.linalg.norm(Q + lam * t[:, None] - pc, axis=1); g = np.clip((sim.R1 + .1 - d) / .3, 0, 1) * (t > .1) * np.clip(1.25 - t / 1.6, .0, 1); sh[near] = 1 - (1 - sh[near]) * (1 - wt * g)
        img[~dyn] *= (1 - sh)[:, None]
        L = .62 + .28 * np.clip(N @ SUN, 0, 1) + .14 * np.clip(-(N * s.dir / np.linalg.norm(s.dir, axis=-1, keepdims=True)).sum(-1), 0, 1); C = PAL[I]; H1 = np.zeros(I.shape)
        i = I == MAT['metal']; h = -s.dir / np.linalg.norm(s.dir, axis=-1, keepdims=True) + SUN; h /= np.linalg.norm(h, axis=-1, keepdims=True); H1[i] = 70 * np.clip((N * h).sum(-1)[i], 0, 1) ** 20
        pin = I == MAT['potin']; ax = ((W - o[0]) @ o[1])[..., 2]; L[I == MAT['white']] *= 1.12; L[pin] *= .72 + .42 * np.clip(ax[pin] / sim.HP, 0, 1)
        out = (I == MAT['pot']) | (I == MAT['wood']); L[out] *= .86 + .2 * np.clip(ax[out] / sim.HP, 0, 1)
        dk = np.clip((H + .05 - W[..., 2]) / .6, 0, 1); dk[~dyn] = 0; L *= 1 - .3 * dk       # darker inside the sink
        img[dyn] = np.clip(C * L[..., None] + H1[..., None], 0, 255)[dyn]
        return cv2.resize(img.astype(np.float32), None, fx=1 / s.ss, fy=1 / s.ss, interpolation=cv2.INTER_AREA)


def write(path, frames, size):
    p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (size, size), '-r', '5', '-i', '-', '-an', '-c:v', 'libx264', '-threads', '1', '-crf', '14', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
    for f in frames: p.stdin.write(np.clip(np.round(f), 0, 255).astype(np.uint8).tobytes())
    p.stdin.close(); assert p.wait() == 0


def look(eye, at, f, size):
    eye, at = np.array(eye, float), np.array(at, float); z = at - eye; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x); R = np.stack([x, np.cross(z, x), z]); return Cam(f, f, R, -R @ eye, 0., size)


def calibrate_colours(first, m0):
    """take the pot colours from the first frame"""
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV); m = cv2.erode(m0.astype(np.uint8), np.ones((3, 3))) > 0
    if m.sum() < 100: return
    y = np.nonzero(m)[0]; lo = np.percentile(y, 72); blue = m & (hsv[..., 0] > 60) & (hsv[..., 0] < 130); yy = np.mgrid[:224, :224][0]
    for n, s, g in (('pot', blue & (yy > lo), .98), ('potin', blue & (yy < np.percentile(y, 32)), .98), ('wood', m & (hsv[..., 0] < 30), .95)):
        if s.sum() > 15: COL[n] = tuple(np.median(first[s], 0) / g)


def render(first, m0, out, OUT, names=('camera', 'novel'), only=None):
    global PAL
    calibrate_colours(first, m0); PAL = np.array([COL[m] for m in MATS] + [(0, 0, 0)], np.float32); idx = range(len(out)) if only is None else only
    v = View(CAM, 3, first=first); n = v.base[1].shape[0]
    # clean plate: first frame without robot and pot
    _, I, _ = raster(sim.pose_meshes(out[0]) + arm_mesh(out[0][2]), CAM, 1); rob = cv2.dilate((I >= 0).astype(np.uint8), np.ones((3, 3)), iterations=2) > 0; bad = rob | (cv2.dilate(m0.astype(np.uint8), np.ones((3, 3)), iterations=2) > 0)
    surf = v.base[1][1::3, 1::3].copy(); surf[surf == MAT['edge']] = MAT['counter']; yy, xx = np.mgrid[:224, :224]; surf[(surf == MAT['floor']) & (yy < 100)] = MAT['wall']; wide = cv2.dilate(rob.astype(np.uint8), np.ones((3, 3)), iterations=5) > 0
    bad |= wide & np.isin(surf, [MAT['wall'], MAT['post'], MAT['floor']])
    if rob.any(): r = np.argwhere(rob & (surf == MAT['post'])); bad |= (surf == MAT['post']) & (yy <= (r[:, 0].max() + 4 if len(r) else -1))
    c = CAM.ground(57.2, 87.7)[:2]; ww = v.world[1::3, 1::3]; hob = (surf == MAT['stove']) & (np.hypot(ww[..., 0] - c[0], ww[..., 1] - c[1]) < .64)
    if (hob & bad).any(): bad |= hob
    clean = noise_free_fill(first, bad, surf); lit = bad & (surf == MAT['post']) & (abs(v.base[2][1::3, 1::3, 1]) > .5); clean[lit] = np.clip(clean[lit] * 1.35, 0, 225)
    clean = burner(ww, clean, bad & (surf == MAT['stove'])); fz = cv2.GaussianBlur(clean.astype(np.float32), (0, 0), .7); clean = np.where(bad[..., None], fz, clean)
    q = (surf == MAT['wall']) & (yy < 60); COL['wall'] = tuple(np.median(clean[q], 0)); PAL[MAT['wall']] = COL['wall']
    if 'camera' in names:
        v.clean = cv2.resize(clean.astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC); fr = [v.frame(out[i]) for i in idx]
        if only is not None: cam = fr
        else: write(os.path.join(OUT, 'camera.mp4'), fr, 224)
    if 'novel' in names:
        S = 448; nc = look((10.3, -1.6, 6.2), (3.3, 3.3, -.1), 520, S); w = View(nc, 2); W = w.world; P = CAM.proj(W.reshape(-1, 3)); m = w.base[1]
        uv = P[:, :2].reshape(W.shape[:2] + (2,)).astype(np.float32) - .5; tex = cv2.remap(clean.astype(np.float32), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        zr = v.base[0]; k = np.clip(np.round((uv + .5) * 3 - .5).astype(int), 0, n - 1); zz = zr[k[..., 1], k[..., 0]]; d = P[:, 2].reshape(m.shape)
        ok = (uv > 0).all(-1) & (uv < 222).all(-1) & (d > 0) & (d < zz + .06); ok &= (m != MAT['wall']) & (m != MAT['floor']); ok &= (v.base[1][k[..., 1], k[..., 0]] == m)
        L = .6 + .4 * np.clip(w.base[2] @ SUN, 0, 1); pc = PAL[m] * L[..., None]
        for q in np.unique(m):                                        # unseen parts continue in the mean colour of the seen ones
            a = (m == q) & ok
            if q >= 0 and a.sum() > 200 and q not in (MAT['front'], MAT['wall'], MAT['floor']): pc[m == q] = pc[m == q] * .35 + .65 * np.median(tex[a], 0)
        a = cv2.GaussianBlur(cv2.erode(ok.astype(np.float32), np.ones((5, 5))), (0, 0), 1.5)[..., None] * ok[..., None]; w.clean = tex * a + pc * (1 - a); fr = [w.frame(out[i]) for i in idx]
        if only is not None: return cam, fr, clean
        write(os.path.join(OUT, 'novel.mp4'), fr, S)
