"""Pictures of one simulated run: camera.mp4 (recorded camera) and novel.mp4 (another viewpoint).
Software renderer: z-buffer, two lamps with shadow maps, 2x supersampling. table.png is a still photo of the empty table."""
import os
import numpy as np, cv2, imageio_ffmpeg
from raster import Camera, ZBuffer, cross, hull_faces
from scene import Scene
from simcore import block
from startfit import camera

HERE = os.path.dirname(os.path.abspath(__file__))
CTR = np.array([.45, -.05, .0])
SLOT = 9      # object number of the two holes in the floor of the box (drawn dark)


def direction(az, el): az, el = np.deg2rad(az), np.deg2rad(el); return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


LAMPS = [(direction(24, 57), .30), (direction(75, 62), .13)]       # direction to the lamp, how much of the table light it gives


class Lamp:
    """A far lamp: an own camera that looks at the scene and keeps the depth of what it sees (shadow map)."""
    def __init__(self, d, n=640):
        self.c = Camera.look_at(CTR + 6 * d, CTR, n * 6 / 1.5, up=(0, 1, .01), c=(n / 2, n / 2), size=(n, n)); self.n = n

    def update(self, solids):
        self.z = ZBuffer(self.c)
        for o, k, X, F, g in solids:
            for f in F: self.z.poly(X[list(f)], o, 0)
        self.depth = 1 / np.maximum(self.z.iz, 1e-6)

    def uvz(self, X):
        Y = self.c.cam(X); return (self.c.f * Y[:, :2] / Y[:, 2:] + self.c.c).astype(np.float32), Y[:, 2].astype(np.float32)

    def lit(self, uvz):
        """1 where the points see the lamp, 0 in shadow (smoothed over 2x2 texels)."""
        u, z = uvz; i0 = np.floor(u).astype(np.int32); f = u - i0; out = 0; z = z - .006
        for dx in (0, 1):
            for dy in (0, 1):
                j = np.clip(i0[:, 1] + dy, 0, self.n - 1) * self.n + np.clip(i0[:, 0] + dx, 0, self.n - 1)
                out = out + np.abs(1 - dx - f[:, 0]) * np.abs(1 - dy - f[:, 1]) * (self.depth.ravel()[j] > z)
        return np.array(out, np.float32)


def foam_color(n, s1, s2):
    """BGR of the foam for unit normals n and the light that arrives from each lamp."""
    up = np.clip(n[:, 2], 0, 1)[:, None]; left = np.clip(-n[:, 0], 0, 1)[:, None]
    amb = np.array([172., 156, 136]) * (1 - up) + np.array([196., 172, 118]) * up + left * np.array([38., 26, 2])
    d1 = np.clip(n @ LAMPS[0][0], 0, 1) * s1; d2 = np.clip(n @ LAMPS[1][0], 0, 1) * s2
    return amb + d1[:, None] * np.array([95., 125, 175]) + d2[:, None] * np.array([45., 50, 55])


def arm_color(n, g, s1, s2, view):
    d1 = np.clip(n @ LAMPS[0][0], 0, 1) * s1; d2 = np.clip(n @ LAMPS[1][0], 0, 1) * s2
    h = LAMPS[0][0] + view; h = h / np.linalg.norm(h, axis=1, keepdims=True); sp = np.clip((n * h).sum(1), 0, 1) ** 24 * s1
    k = g * (.42 + .75 * d1 + .3 * d2 + .15 * np.clip(n[:, 2], 0, 1)); return k[:, None] * np.array([1.0, .95, .62]) + sp[:, None] * 30


class View:
    """One camera with its fixed background (table and surroundings) and the 3D position of every table pixel."""
    def __init__(self, P, cam, back, table_mask, lamps, extra=(), gain=1.):
        self.P, self.cam, self.back, self.extra, self.lamps, self.gain = P, cam, back.astype(np.float32), list(extra), lamps, gain
        u, v = np.meshgrid(np.arange(cam.w), np.arange(cam.h)); self.ray = np.stack([(u - cam.c[0]) / cam.f, (v - cam.c[1]) / cam.f, np.ones(u.shape)], -1) @ cam.R
        self.tab = table_mask; d = self.ray[table_mask]; self.XT = cam.o + ((P['zt'] - cam.o[2]) / d[:, 2])[:, None] * d; self.uT = [l.uvz(self.XT) for l in lamps]

    def frame(self, S):
        """Picture of the solids S (world coordinates); the shadow maps of the lamps must be up to date."""
        cam = self.cam; allS = S + self.extra; sh = self.lamps
        z = ZBuffer(cam); N = []; G = []
        for o, k, X, F, g in allS:
            c = X.mean(0)
            for f in F:
                a = X[list(f)]; n = cross(a[1] - a[0], a[2] - a[1]); n = n / (np.sqrt(n @ n) + 1e-12)
                if n @ (a.mean(0) - c) < 0: n = -n
                z.poly(a, o, len(N)); N.append(n); G.append(g)
        N = np.array(N); G = np.array(G, float); img = self.back.copy()
        t = np.ones(len(self.XT))
        for s, uT, (d, w) in zip(sh, self.uT, LAMPS): t -= w * (1 - s.lit(uT))
        T = np.ones(img.shape[:2], np.float32); T[self.tab] = t; T = cv2.GaussianBlur(T, (0, 0), 2.2); img *= np.where(self.tab, T, 1)[..., None]
        m = z.obj >= 0; ii = z.face[m]; X = cam.o + self.ray[m] / z.iz[m][:, None]; n = N[ii]; X2 = X + .002 * n; s1, s2 = (s.lit(s.uvz(X2)) for s in sh); o = z.obj[m]
        fm = ((z.obj == 0) | (z.obj == SLOT)).astype(np.float32); wt = cv2.GaussianBlur(fm, (0, 0), 3) + 1e-3; f = o == 0      # foam scatters light: soft shadow edges on it
        for s in (s1, s2): q = np.zeros(fm.shape, np.float32); q[m] = s; s[f] = (cv2.GaussianBlur(q * fm, (0, 0), 3) / wt)[m][f]
        col = np.zeros((len(ii), 3)); f = o == 0; col[f] = foam_color(n[f], s1[f], s2[f])
        v = cam.o - X; v /= np.linalg.norm(v, axis=1, keepdims=True); a = ~f; col[a] = arm_color(n[a], G[ii[a]], s1[a], s2[a], v[a]) * self.gain
        slot = o == SLOT; col[slot] = np.array([90., 92, 88]) * (.92 + .2 * s1[slot])[:, None]
        img[m] = col; img = np.clip(img, 0, 255)
        soft = cv2.medianBlur(img.astype(np.uint8), 5).astype(np.float32); soft = cv2.GaussianBlur(soft * fm[..., None], (0, 0), 1.8) / (cv2.GaussianBlur(fm, (0, 0), 1.8) + 1e-3)[..., None]      # hides the seams between the foam parts
        fm = cv2.erode(fm, np.ones((3, 3), np.uint8)) > 0; img[fm] = soft[fm]
        return np.clip(cv2.resize(img, (cam.w // 2, cam.h // 2), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)


def table_polygon(P, plate_cam):
    """Corners of the wooden table top in the table plane (from its outline in the photo)."""
    uv = np.array([[133, 189], [519, 183], [586, 446], [80, 452]], float); d = np.c_[(uv - plate_cam.c) / plate_cam.f, np.ones(4)] @ plate_cam.R
    return plate_cam.o + ((P['zt'] - plate_cam.o[2]) / d[:, 2])[:, None] * d


def on_table(P, cam, uv):
    uv = np.array(uv, float); d = np.c_[(uv - cam.c) / cam.f, np.ones(len(uv))] @ cam.R; return cam.o + ((P['zt'] - cam.o[2]) / d[:, 2])[:, None] * d


def render_videos(P, first, pos, rot, joints, out, step=1):
    plate = cv2.imread(os.path.join(HERE, 'table.png')); c1 = camera(P); c2 = camera(P, 2.0)
    big = lambda a: cv2.resize(a, (1280, 960), interpolation=cv2.INTER_CUBIC)
    # recorded camera: the empty table, and around it the surroundings of this first frame
    poly = table_polygon(P, c1); tm = np.zeros((480, 640), np.uint8); cv2.fillPoly(tm, [np.round(c1.project(poly)).astype(np.int32)], 1)
    sc = Scene(P, c1); z = ZBuffer(c1)
    for o, k, X, F, g in sc.solids(pos[0], rot[0], joints[0]):
        for f in F: z.poly(X[list(f)], o, 0)
    busy = cv2.dilate((z.obj >= 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))) > 0
    r = (first.astype(float).mean(2) + 1) / (plate.astype(float).mean(2) + 1); free = (tm > 0) & ~busy & (plate.mean(2) > 90) & (plate.mean(2) < 235); gain = float(np.clip(np.percentile(r[free], 60), .85, 1.15)) if free.sum() > 500 else 1.
    bg = np.clip(plate.astype(np.float32) * np.where(tm[..., None] > 0, gain, 1), 0, 255); use = cv2.GaussianBlur(((tm == 0) & ~busy).astype(np.float32), (0, 0), 2)[..., None]; bg = first * use + bg * (1 - use)
    lamps = [Lamp(d) for d, _ in LAMPS]; V1 = View(P, c2, big(bg.astype(np.uint8)), big(tm) > 0, lamps)
    # other viewpoint: low, from the front right, so that the tipping is seen from the side
    n2 = Camera.look_at((.74, -1.02, .50), (.44, .0, .09), 560., scale=2.0)
    u, v = np.meshgrid(np.arange(n2.w), np.arange(n2.h)); ray = np.stack([(u - n2.c[0]) / n2.f, (v - n2.c[1]) / n2.f, np.ones(u.shape)], -1) @ n2.R
    tm2 = np.zeros((n2.h, n2.w), np.uint8); cv2.fillPoly(tm2, [np.round(n2.project(poly)).astype(np.int32)], 1); t2 = tm2 > 0
    XT = n2.o + ((P['zt'] - n2.o[2]) / np.minimum(ray[..., 2], -1e-6))[..., None] * ray; uv = c1.project(XT[t2]).astype(np.float32)
    g = np.linspace(0, 1, n2.h)[:, None, None]; back = np.ones((n2.h, n2.w, 3)) * (np.array([112., 98, 82]) * (1 - g) + np.array([58., 50, 42]) * g)
    tex = plate.astype(np.float32) * gain; sm = np.zeros((int(t2.sum()), 3), np.float32); CH = 30000
    for a in range(0, len(sm), CH): sm[a:a + CH] = cv2.remap(tex, uv[a:a + CH, 0:1], uv[a:a + CH, 1:2], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
    back[t2] = np.clip(sm, 0, 250)
    extra = []; lo = np.array([0, 0, -.03]); X = np.concatenate([poly - [0, 0, .001], poly + lo]); extra.append((3, 0, X, [f for f in hull_faces(X) if len(set(f) & {0, 1, 2, 3}) < 4], 95.))
    for a, b in (((162, 192), (118, 452)), ((181, 192), (142, 452)), ((458, 190), (505, 450)), ((473, 190), (533, 448)), ((160, 191), (475, 188)), ((120, 459), (560, 452))):      # aluminium rails on the table
        A, B = on_table(P, c1, [a, b]); d = B - A; q = np.array([-d[1], d[0], 0]) / np.linalg.norm(d) * .011
        X = np.array([p + s * q + [0, 0, h] for p in (A, B) for s in (-1, 1) for h in (0, .03)]); extra.append((3, len(extra), X, hull_faces(X), 26.))
    V2 = View(P, n2, back, t2, lamps, extra, 1.9)
    os.makedirs(out, exist_ok=True)
    slots = [block((x0, y0, P['floor'] - .002), (x1, y1, P['floor'] + .0008)) for x0, x1, y0, y1 in ((.0535, .0705, .087, .147), (.2515, .272, .090, .149))]; slots = [(X, hull_faces(X)) for X in slots]
    vid = []
    for name in ('camera', 'novel'):
        w = imageio_ffmpeg.write_frames(os.path.join(out, name + '.mp4'), (640, 480), fps=10, codec='libx264', quality=None, bitrate=None, macro_block_size=1, output_params=['-crf', '16', '-preset', 'medium', '-threads', '1'], ffmpeg_log_level='error'); w.send(None); vid.append(w)
    for i in range(0, len(pos), step):
        S = list(sc.solids(pos[i], rot[i], joints[i]))
        for l in lamps: l.update(S)
        S += [(SLOT, 0, X @ rot[i].T + pos[i], F, 255) for X, F in slots]
        for V, w in zip((V1, V2), vid): w.send(cv2.cvtColor(V.frame(S), cv2.COLOR_BGR2RGB).tobytes())
    for w in vid: w.close()
    return V1, V2
