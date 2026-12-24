"""camera.mp4 and novel.mp4: every body is a mesh or an ellipsoid in 3D; the still parts of the scene take their
texture from the first frame (projected on the meshes), everything else is lit by the fitted lamp with shadows."""
import os, time, subprocess, numpy as np, cv2
from scipy.interpolate import PchipInterpolator
from scene import *
from scene import _f, _u, _i
from view import *

def arm_mesh(J, base=True):
    """simple body of the YAM arm from the kinematics; hand parts are fitted by eye"""
    L = fk(J, links=True); p = [np.zeros(3)] + [l[1] for l in L]; R = [l[0] for l in L]; dk, md, lt = (0.075, 0.07, 0.065), (0.16, 0.15, 0.15), (0.62, 0.64, 0.66); m = []
    ax = lambda k: R[k] @ np.array([0, 1.0, 0])
    if base: m += [tube([[0, 0, ZB], [0, 0, 0.05]], 0.05, dk, 23, 20), tube([[0, 0, 0.05], p[1] * [0.5, 0.5, 1] - [0, 0, 0.02]], 0.042, md, 23, 20)]
    m += [tube([p[1] - ax(1) * 0.045, p[1] + ax(1) * 0.045], 0.036, dk, 23, 20), tube([p[2] - ax(1) * 0.042, p[2] + ax(1) * 0.042], 0.033, dk, 23, 20)]
    d = p[2] - p[1]; m.append(box_mesh((p[1] + p[2]) / 2, (np.linalg.norm(d) / 2, 0.022, 0.028), np.stack([d / np.linalg.norm(d), ax(1), np.cross(d / np.linalg.norm(d), ax(1))], 1), lt, 23))
    e = p[2] + R[2] @ np.array([0.03, 0, 0.06]); d = p[3] - e; dn = d / np.linalg.norm(d); m += [tube([p[2], e], 0.024, md, 23, 14), box_mesh((e + p[3]) / 2, (np.linalg.norm(d) / 2, 0.021, 0.025), np.stack([dn, ax(2), np.cross(dn, ax(2))], 1), lt, 23), tube([p[3] - ax(2) * 0.036, p[3] + ax(2) * 0.036], 0.029, dk, 23, 18)]
    m.append(tube([p[3], p[4]], 0.027, md, 23, 16)); m.append(tube([p[4] - R[3] @ np.array([0, 0, 0.034]), p[4] + R[3] @ np.array([0, 0, 0.034])], 0.029, dk, 23, 18))
    m.append(move(HAND, R[5], p[6])); return join(*m)

def _bracket():
    c = np.array([[-0.016, 0.003, -0.041], [-0.030, 0.003, -0.041], [-0.045, 0.002, -0.039], [-0.058, -0.004, -0.035], [-0.068, -0.016, -0.028], [-0.074, -0.030, -0.020], [-0.078, -0.046, -0.012]]); hw = np.array([0.013, 0.013, 0.012, 0.011, 0.010, 0.010, 0.010]); ht = 0.005; T = []
    for k in range(len(c)):
        d = c[min(k + 1, len(c) - 1)] - c[max(k - 1, 0)]; d /= np.linalg.norm(d); s = np.cross([0, 0, 1.0], d); s /= np.linalg.norm(s); u = np.cross(d, s); r = np.array([c[k] + s * ht + u * hw[k], c[k] - s * ht + u * hw[k], c[k] - s * ht - u * hw[k], c[k] + s * ht - u * hw[k]])
        if k: T.append(strip(last, r))
        if k in (0, len(c) - 1): T.append(np.array(quad(*r)))
        last = r
    m = [mesh(np.concatenate(T), (0.80, 0.80, 0.82), 21)]
    for x in (-0.028, -0.040): m.append(tube([[x, -0.0045, -0.040], [x, 0.0105, -0.040]], 0.0030, (0.33, 0.35, 0.37), 21, 8))
    return join(*m)
I3 = np.eye(3)
HAND = join(_bracket(), box_mesh((-0.128, 0.012, 0.002), (0.045, 0.046, 0.030), I3, (0.065, 0.06, 0.055), 22), box_mesh((-0.079, 0.030, -0.006), (0.012, 0.020, 0.022), I3, (0.07, 0.065, 0.06), 22), box_mesh((-0.086, -0.066, -0.004), (0.024, 0.021, 0.015), I3, (0.46, 0.45, 0.50), 22))

def random_quat(n, rng):
    a = rng.normal(0, 0.45, (n, 3)); a[:, 2] = rng.uniform(0, 6.28, n); q = np.stack([np.cos(a[:, 0] / 2) * np.cos(a[:, 1] / 2), np.sin(a[:, 0] / 2) * np.cos(a[:, 1] / 2), np.cos(a[:, 0] / 2) * np.sin(a[:, 1] / 2), np.zeros(n)], 1); z = np.stack([np.cos(a[:, 2] / 2), 0 * a[:, 2], 0 * a[:, 2], np.sin(a[:, 2] / 2)], 1); return qmul(z, q)
def qmul(a, b):
    w, x, y, z = a.T; W, X, Y, Z = b.T; return np.stack([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y, w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W], 1)
def qaxes(q):
    w, x, y, z = q.T; R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3); return R.transpose(0, 2, 1)

class Studio:
    def __init__(self, first, region, tray, rad, J0, x0, peas=None, seed=3):
        self.first = first; self.tray = tray; f = first.astype(np.float32) / 255; self.rad = rad; n = len(rad); rng = np.random.default_rng(seed)
        med = lambda x0, y0, x1, y1: np.median(f[y0:y1, x0:x1].reshape(-1, 3), 0)
        wood = med(190, 90, 240, 240); wood2 = med(5, 300, 60, 390); rail = med(150, 22, 240, 30); silver = med(260, 6, 360, 18); box = med(0, 235, 90, 250); boxin = med(2, 140, 22, 150); card = med(500, 120, 560, 190)
        gm = lambda uv: unproject(np.array(uv, float), ZB)
        P_ = lambda uv, col, dz: mesh([[a, b, c] for a, b, c in ((q[0], q[k], q[k + 1]) for q in [gm(uv) + [0, 0, dz]] for k in range(1, len(uv) - 1))], np.array(col) / 0.93, 0)
        big = mesh(quad([-3, -3, ZB - 0.0012], [4, -3, ZB - 0.0012], [4, 4, ZB - 0.0012], [-3, 4, ZB - 0.0012]), (0.10, 0.105, 0.10), 0)
        w = [(46, 40), (440, 41), (640, 405), (640, 420), (-164, 420)]
        m = [big, P_([(-90, 0), (392, 0), (392, 20), (-90, 20)], silver, 0.0002), P_([(-90, 20), (392, 20), (392, 40), (-90, 40)], rail, 0.0003), P_([(-90, 32), (392, 32), (392, 36), (-90, 36)], rail * 0.5, 0.0004), P_(w, wood2, 0.0006), P_([(40, 24), (52, 30), (-154, 420), (-176, 420)], np.array([0.25, 0.36, 0.47]), 0.0008)]
        nb = len(m)
        # scale under the tray, carton with the electronics
        t = tray; q = cup_world(t, np.array([[0.0, 0.0]]))[0]; cy, sy = np.cos(t['yaw']), np.sin(t['yaw']); Rt = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        m.append(box_mesh((q[0], q[1], (ZB + t['zf']) / 2 - 0.0015), (0.075, 0.05, (t['zf'] - ZB) / 2 - 0.002), Rt, (0.20, 0.20, 0.20), 3))
        zc = ZB + 0.055; c4 = unproject(np.array([(478, 97), (557, 91), (609, 199), (515, 206)], float), zc); lo = c4.copy(); lo[:, 2] = ZB; T = list(quad(*c4))
        for k in range(4): T += quad(c4[k], c4[(k + 1) % 4], lo[(k + 1) % 4], lo[k])
        m.append(mesh(T, card / 0.93, 4))
        bm = cup_mesh(BOX, (0.6 * boxin + 0.4 * box) / 0.84, 1); k = np.abs(bm[0][:, :, 2].max(1) - BOX['zr']) < 2e-3; trc = med(285, 135, 340, 200); m += [bm, tray_mesh(tray, trc / 0.90)]
        self.static = join(*m); self.kind = np.zeros(64, np.uint8); self.kind[:5] = 3; self.kind[0] = 2; self.kindn = self.kind.copy(); self.kindn[1:4] = 0; self.kindn[4] = 1
        # photo with its depth; pixels covered by moving bodies in the first frame give no texture
        self.photo = View(640, 480, False).cam(F, CX, CY, RC, C0).clear().tris(self.static); dyn = View(640, 480, False).cam(F, CX, CY, RC, C0).clear().tris(self.static).tris(self.robot(J0, False)); one = np.tile(np.eye(3), (n, 1, 1)); dyn.ell(x0, one, np.repeat(rad[:, None], 3, 1) * 1.15, np.zeros((n, 3)))
        i = dyn.ids(); mv = (i >= 20) & (i < PEA0); mv = cv2.dilate(mv.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0; pm = cv2.dilate(((i >= PEA0)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; pm |= (cv2.dilate(peas, np.ones((7, 7), np.uint8)) > 0) if peas is not None else False; self.ok = np.ascontiguousarray((~(mv | pm)).astype(np.uint8)); self.tex = f32(f)
        hole = cv2.dilate((mv | (self.photo.ids() > 0)).astype(np.uint8), np.ones((7, 7), np.uint8)); sm = cv2.resize(first, (320, 240), interpolation=cv2.INTER_AREA); hs = cv2.resize(hole, (320, 240), interpolation=cv2.INTER_NEAREST); hs = cv2.dilate(hs, np.ones((3, 3), np.uint8))
        fill = cv2.resize(cv2.inpaint(sm, hs, 4, cv2.INPAINT_TELEA), (640, 480), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255; fill = cv2.GaussianBlur(fill, (0, 0), 2)
        flat = View(640, 480).cam(F, CX, CY, RC, C0).clear().tris(join(*m[:nb])); fc = np.ctypeslib.as_array(L_.rv_alb(flat.p), (480, 640, 3)).copy() * 0.93; h1 = cv2.dilate(mv.astype(np.uint8), np.ones((3, 3), np.uint8)); h2 = h1.copy(); h2[:, :200] |= hole[:, :200];  fc = cv2.GaussianBlur(fc, (0, 0), 0.8)
        fill = np.where(h2[..., None] > 0, fc, fill); w = cv2.GaussianBlur(cv2.dilate(hole, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.5)[..., None]; w = np.where(hole[..., None] > 0, 1, w * 0); self.btex = f32(f * (1 - w) + fill * w); self.bcam = f32(np.where(h1[..., None] > 0, fc, f))
        # colour of the peas from the first frame
        r2 = region.copy(); r2[:, 200:] = 0; g = cv2.GaussianBlur(f, (0, 0), 0.8)[(r2 > 0) & ~mv]; lum = g.mean(1); base = np.median(g[lum > np.percentile(lum, 60)], 0); v = rng.normal(0, 1, (n, 3)); self.pcol = np.clip(base[None] * 1.06 * (1 + 0.07 * v[:, :1]) * (1 + np.array([0.06, 0.015, -0.015]) * v[:, 1:2]), 0.02, 1.0)
        self.q0 = random_quat(n, rng); s = 1 + 0.08 * v[:, 2]; self.axes = np.stack([1.25 * s, 1.25 * s, 0.64 / s ** 2], 1) * rad[:, None]  # a flat half pea with the volume of the sphere
        # lamp: depth maps for shadows
        Rl = look(LIGHT, (0.33, 0.08, 0.0), up=(1, 0, 0)); self.ls = View(900, 900, False).cam(1740., 450., 450., Rl, LIGHT).clear().tris(self.static); self.ld = View(900, 900, False).cam(1740., 450., 450., Rl, LIGHT); self.st = {}
    def match_colour(self, q, x, ax, region):
        """scale the pea colour so that the lit peas of the first rendered frame have the mean colour of the photo"""
        self.shadow(q, x, ax); a = self.frame('cam', CAM, q, x, ax).astype(float); b = self.first.astype(float); r = region.copy(); r[:, 200:] = 0; i = self.st['cam', 2][1].ids()[::2, ::2]; m = (i >= PEA0) & (r > 0); ga, gb = cv2.GaussianBlur(a, (0, 0), 2), cv2.GaussianBlur(b, (0, 0), 2)
        if m.sum() < 500: return
        la, lb = ga.mean(2), gb.mean(2); k = m & (la > np.median(la[m])) & (lb > np.median(lb[m]))
        if k.sum() > 100: self.pcol = np.clip(self.pcol * np.clip(1.13 * (gb[k].mean(0) + 1) / (ga[k].mean(0) + 1), 0.6, 1.8), 0.02, 1.3)
    def robot(self, J, base=True): return join(arm_mesh(J, base), move(SCM, *fk(J)))
    def shadow(self, J, x, ax): self.ld.copy(self.ls).tris(self.robot(J)).ell(x, ax, self.axes, self.pcol)
    def frame(self, key, cam, J, x, ax, ss=2, blur=0.55):
        if (key, ss) not in self.st: a = View(640 * ss, 480 * ss).cam(cam[0] * ss, (cam[1] + .5) * ss - .5, (cam[2] + .5) * ss - .5, cam[3], cam[4]); a.clear().tris(self.static); self.st[key, ss] = (a, View(640 * ss, 480 * ss).cam(cam[0] * ss, (cam[1] + .5) * ss - .5, (cam[2] + .5) * ss - .5, cam[3], cam[4]))
        a, v = self.st[key, ss]; v.copy(a).tris(self.robot(J, key != 'cam')).ell(x, ax, self.axes, self.pcol); buf = np.empty((480 * ss, 640 * ss, 3), np.float32); bg = f32([0.08, 0.08, 0.08]); L = f32(LIGHT)
        L_.rv_shade(v.p, P(buf, _f), self.photo.p, P(self.tex, _f), P(self.bcam if key == 'cam' else self.btex, _f), P(self.ok, _u), P(self.kind if key == 'cam' else self.kindn, _u), len(self.kind), self.ld.p, self.ls.p, P(L, _f), *((0.36, 0.66) if key == 'cam' else (0.48, 0.60)), 0.55, P(bg, _f))
        out = np.empty((480, 640, 3), np.uint8); L_.rv_down(P(buf, _f), 640 * ss, 480 * ss, ss, P(out, _u))
        if blur: d = cv2.dilate((v.ids()[::ss, ::ss] >= 20).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; b = cv2.GaussianBlur(out, (0, 0), blur); out[d] = b[d]
        return out
CAM = (F, CX, CY, RC, C0)
NC = np.array([0.74, -0.30, 0.50]); NOVEL = (470., 320., 240., look(NC, (0.30, 0.085, -0.01)), NC)

class Writer:
    def __init__(self, path):
        import imageio_ffmpeg
        self.p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '640x480', '-r', '10', '-i', '-', '-an', '-c:v', 'libx264', '-threads', '1', '-preset', 'veryfast', '-crf', '17', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
    def add(self, im): self.p.stdin.write(im.tobytes())
    def close(self): self.p.stdin.close(); self.p.wait()

def movies(OUT, first, peas, region, t, J, X, Q, rad, tray, lag, stop):
    """stop: wall clock time at which the videos must be ready; a slow computer gets less supersampling, then repeated frames"""
    S = Studio(first, region, tray, rad, J[0], X[0], peas); f = PchipInterpolator(t, J, axis=0) if len(t) > 1 else (lambda s: J[0]); a, b = Writer(os.path.join(OUT, 'camera.mp4')), Writer(os.path.join(OUT, 'novel.mp4')); S.match_colour(J[0], X[0], qaxes(qmul(Q[0].astype(float), S.q0)), region)
    N = len(t); ss, t1, k1, every = 2, time.time(), 0, 1; im = None
    for k in range(N):
        if k - k1 >= 12:
            need = (time.time() - t1) / (k - k1) * (N - k); left = stop - time.time()
            if need > left: ss, every = (1, 1) if ss == 2 else (1, every + 1); t1, k1 = time.time(), k
        if im is None or k % every == 0: q = f(np.clip(t[k] - lag, t[0], t[-1])); ax = qaxes(qmul(Q[k].astype(float), S.q0)); S.shadow(q, X[k], ax); im = (S.frame('cam', CAM, q, X[k], ax, ss), S.frame('nov', NOVEL, q, X[k], ax, ss))
        a.add(im[0]); b.add(im[1])
    a.close(); b.close()
