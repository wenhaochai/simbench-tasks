"""CPU renderer: analytic ray casting of the moving bodies over a background that is rebuilt from the first frame."""
import os
import subprocess
import numpy as np
import cv2
import mujoco

import model
import sim
from model import G

W, H, SS = 640, 480, 2
LIGHT = np.array([0.38, -0.10, 1.0]); LIGHT /= np.linalg.norm(LIGHT)
TZ = G['table_z']
RES = 0.0015                                       # table texture, m per pixel
X0, X1, Y0, Y1 = 0.36, 1.26, -0.56, 0.62           # extent of the table texture


class Cam:
    def __init__(self, R, C, f=600.):
        self.R, self.C, self.f = np.asarray(R, float), np.asarray(C, float), f
        w, h = W * SS, H * SS
        x = ((np.arange(w) + .5) / SS - .5 - 320) / f; y = ((np.arange(h) + .5) / SS - .5 - 240) / f
        d = np.stack([np.repeat(x[None], h, 0), np.repeat(y[:, None], w, 1), np.ones((h, w))], -1)
        self.D = (d @ self.R.T).astype(np.float32); self.DD = (self.D ** 2).sum(-1)
        yy, xx = np.mgrid[0:H, 0:W]; d1 = np.stack([(xx - 320) / f, (yy - 240) / f, np.ones((H, W))], -1) @ self.R.T
        t = np.where(d1[..., 2] < -1e-3, (TZ - self.C[2]) / np.minimum(d1[..., 2], -1e-3), 50.)
        self.tab = (self.C + d1 * t[..., None]); self.ttab = t

    @staticmethod
    def look(C, at, f=600.):
        C, at = np.array(C, float), np.array(at, float); z = at - C; z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); return Cam(np.stack([x, np.cross(z, x), z], 1), C, f)

    def proj(self, X):
        x = (np.asarray(X) - self.C) @ self.R; return x[..., :2] / x[..., 2:] * self.f + [320, 240], x[..., 2]


def bbox(cam, pts, r):
    u, z = cam.proj(pts)
    if (z < 0.02).all():
        return None
    z = np.maximum(z, 0.03); x = (np.asarray(pts) - cam.C) @ cam.R; u = x[:, :2] / z[:, None] * cam.f + [320, 240]
    m = 1.25 * cam.f * r / z + 2
    a = np.floor(((u - m[:, None]).min(0) + .5) * SS).astype(int); b = np.ceil(((u + m[:, None]).max(0) + .5) * SS).astype(int) + 1
    x0, y0, x1, y1 = max(a[0], 0), max(a[1], 0), min(b[0], W * SS), min(b[1], H * SS)
    return (slice(y0, y1), slice(x0, x1)) if x1 > x0 and y1 > y0 else None


def hit_capsule(d, dd, o, a, b, r):
    ba = (b - a); L2 = ba @ ba
    if L2 < 1e-12:
        oc = (o - a); B = d @ oc.astype(np.float32); c = oc @ oc - r * r; h = B * B - dd * c; t = np.where(h > 0, (-B - np.sqrt(np.maximum(h, 0))) / dd, np.inf)
        return t, None
    ro = o - a; bard = d @ ba.astype(np.float32); rdoa = d @ ro.astype(np.float32); baoa = ba @ ro
    A = L2 * dd - bard ** 2; B = L2 * rdoa - baoa * bard; c = L2 * (ro @ ro) - baoa ** 2 - r * r * L2; h = B * B - A * c
    t = np.where(h > 0, (-B - np.sqrt(np.maximum(h, 0))) / np.maximum(A, 1e-12), np.inf); y = baoa + np.where(np.isfinite(t), t, 0) * bard
    body = (h > 0) & (y > 0) & (y < L2)
    end = np.where(y <= 0, 0., 1.); oc_b = rdoa - end * bard; occ = (ro @ ro) - 2 * end * baoa + end * L2 - r * r
    h2 = oc_b ** 2 - dd * occ; tc = np.where(h2 > 0, (-oc_b - np.sqrt(np.maximum(h2, 0))) / dd, np.inf)
    return np.where(body, t, np.where(h > -1, tc, np.inf)), np.clip(y / L2, 0, 1)


def hit_convex(d, o, P, N):
    """half-spaces N.(x-P) <= 0"""
    tn = np.full(d.shape[:-1], -np.inf, np.float32); tf = np.full(d.shape[:-1], np.inf, np.float32); idx = np.zeros(d.shape[:-1], int)
    for i in range(len(N)):
        nd = d @ N[i].astype(np.float32); s = (P[i] - o) @ N[i]; q = s / np.where(np.abs(nd) < 1e-9, 1e-9, nd)
        en = nd < 0; up = en & (q > tn); tn = np.where(up, q, tn); idx = np.where(up, i, idx); tf = np.where(~en, np.minimum(tf, q), tf)
    return np.where((tn < tf) & (tn > 0.02), tn, np.inf), idx


def shade(n, base, v, lit=1., spec=0.12, amb=0.50, dif=0.62):
    nl = np.maximum(n @ LIGHT.astype(np.float32), 0); up = 0.5 + 0.5 * n[..., 2]
    hv = LIGHT - v; hv = hv / np.linalg.norm(hv, axis=-1, keepdims=True); sp = np.maximum((n * hv).sum(-1), 0) ** 30
    return base * (amb * (0.55 + 0.45 * up) + dif * nl * lit)[..., None] + 255 * (spec * sp * lit)[..., None]


# ---------------------------------------------------------------- colours (BGR)
WHITE = np.array([232, 232, 238.]); BLACK = np.array([42, 38, 40.]); RIM = np.array([240, 196, 148.]); GRIP = np.array([178, 118, 22.])
YEL = np.array([14, 200, 250.]); NET = np.array([236, 236, 232.]); GREEN = np.array([90, 235, 70.])


class Scene:
    """drawable parts, attached to the bodies of the physics model"""

    def __init__(self, m):
        self.m = m; bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n); self.parts = []
        add = lambda body, a, b, r, mat, dors=None, **k: self.parts.append(dict(b=bid(body), a=np.array(a, float), e=np.array(b, float), r=r, mat=mat, dors=dors, **k))
        R = G['R']; rt = 0.0088 * R / 0.1
        for g in range(m.ngeom):                                      # racket and ball: the physical shapes
            b = m.geom_bodyid[g]; nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
            if b == bid('racket') and nm != 'net':
                p = m.geom_pos[g]; q = np.zeros(9); mujoco.mju_quat2Mat(q, m.geom_quat[g]); z = q.reshape(3, 3)[:, 2] * (m.geom_size[g][1] if m.geom_type[g] == 3 else 0)
                if nm in ('grip', 'gripb'):
                    continue
                self.parts.append(dict(b=b, a=p - z, e=p + z, r=m.geom_size[g][0], mat='butt' if nm == 'butt' else 'rim', dors=None))
        gz = m.geom_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'grip')][2]; [add('racket', [-1.62 * R, sg * .0036, gz], [-2.36 * R, sg * .0036, gz], 0.0136, 'grip') for sg in (1, 0, -1)]
        add('racket', [-1.46 * R, 0, 0], [-1.54 * R, 0, 0], 0.0118, 'rim')
        self.parts.append(dict(b=bid('ball'), a=np.zeros(3), e=np.zeros(3), r=G['rb'], mat='ball', dors=None))
        for sd in ('left', 'right'):
            n = sd[0]; S = np.array([-1., 1, 1]) if sd == 'left' else np.ones(3); up = np.array([0, 1., 0]) if sd == 'left' else np.array([.80, .60, 0]); th = G['thumb']
            for x in np.linspace(-0.030, 0.026, 5):                   # palm: white back shell, dark inside
                add(n + 'palm', S * [x, 0.004, 0.012], S * [x * 1.02, 0.004, 0.090 - 0.10 * abs(x)], 0.0155, 'shell', up)
                add(n + 'palm', S * [x, -0.007, 0.016], S * [x, -0.007, 0.092 - 0.10 * abs(x)], 0.0110, 'dark')
            for f in model.FINGERS:
                add(n + f + '1', [0, 0, 0], [0, 0, 0], 0.0092, 'dark'); add(n + f + '1', [0, 0, .008], [0, 0, .048], 0.0088, 'shell', up)
                add(n + f + '2', [0, 0, 0], [0, 0, 0], 0.0088, 'dark'); add(n + f + '2', [0, 0, .006], [0, 0, .0225], 0.0084, 'shell', up)
            u = np.array(th['u']); u /= np.linalg.norm(u); a1 = np.array(th['a1']); a1 /= np.linalg.norm(a1); dors = -np.cross(a1, u) * S; u = u * S
            add(n + 'thumb0', [0, 0, 0], S * np.array(th['p1']), 0.0125, 'dark'); add(n + 'thumb1', [0, 0, 0], u * 0.012, 0.0125, 'dark')
            add(n + 'thumb1', u * .020, u * (th['L2'] - .012), 0.0112, 'shell', dors); add(n + 'thumb2', [0, 0, 0], [0, 0, 0], 0.0106, 'dark')
            add(n + 'thumb2', u * .010, u * (th['L3'] - .003), 0.0100, 'shell', dors); add(n + 'thumb1', u * .034 + dors * .0085, u * .034 + dors * .0085, 0.0042, 'led')
            add(n + 'palm', [0, 0, 0.004], [0, 0, -0.045], 0.026, 'dark')
        rk = bid('racket'); self.rk = rk
        self.A = np.array(G['A'])

    def arms(self, rob, i):
        """wrist and forearm segments in the world, from the recorded arm joints"""
        out = []
        for sd in ('left', 'right'):
            a = G['arm_' + sd]; ax, pt = np.array(a['ax']), np.array(a['pt']); q = rob['joints_' + sd][i]; w, e, s = (np.array(a[k]) for k in ('wrist', 'elbow', 'shoulder'))
            for j in (2, 1, 0):
                Rj = model.rot(ax[j], q[j]); w = Rj @ (w - pt[j]) + pt[j]; e = Rj @ (e - pt[j]) + pt[j] if j < 2 else e
            out += [(self.A @ w, self.A @ e, 0.036, 'shellarm'), (self.A @ e, self.A @ s, 0.042, 'shellarm')]
        return out

    def world(self, d, rob, i):
        L = []
        for p in self.parts:
            x, R = d.xpos[p['b']], d.xmat[p['b']].reshape(3, 3)
            L.append((x + R @ p['a'], x + R @ p['e'], p['r'], p['mat'], None if p['dors'] is None else R @ p['dors'], R, x))
        arms = self.arms(rob, i)
        for k, sd in enumerate(('l', 'r')):
            b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, sd + 'palm'); x, R = d.xpos[b], d.xmat[b].reshape(3, 3)
            w = arms[2 * k][0]; L.append((x + R @ np.array([0, 0, -.045]), w, 0.030, 'dark', None, R, x))
        for a, b, r, mt in arms:
            L.append((a, b, r, mt, np.array([0, 0, 1.]), None, None))
        return L


def light_factor(L):
    """soft shadow per part: how much the other parts cover its line to the light"""
    a = np.array([p[0] for p in L]); b = np.array([p[1] for p in L]); r = np.array([p[2] for p in L]); c = (a + b) / 2; out = np.ones(len(L))
    s = np.linspace(0, 1, 5)
    P = (a[:, None] + (b - a)[:, None] * s[None, :, None])            # sample points along each occluder
    solid = np.array([p[3] not in ('rim', 'led') for p in L])
    for i in range(len(L)):
        if L[i][3] not in ('ball', 'rim', 'grip', 'butt'):
            continue
        v = P - c[i]; h = v @ LIGHT; dist = np.linalg.norm(v - h[..., None] * LIGHT, axis=-1)
        cov = np.clip((r[:, None] + r[i] * .8 + 0.10 * np.maximum(h, 0) - dist) / (r[i] * 1.6 + 0.2 * np.maximum(h, 0) + 1e-3), 0, 1) * (h > r[i] * .8) * solid[:, None]
        cov[i] = 0; k = cov.max(1); out[i] = 1 - 0.55 * min(1., k.max() * .7 + 0.12 * k.sum())
    return out


def draw(cam, img, dep, L, lf, rk, net=True):
    """img: float32 supersampled background (modified), dep: its depth along the ray"""
    o = cam.C
    for (a, b, r, mat, dors, R, x), lit in zip(L, lf):
        if (a - b) @ (a - b) < 1e-12:
            pts = np.array([a])
        else:
            pts = np.array([a, b])
        z = (pts - cam.C) @ cam.R[:, 2]
        if (z < 0.05).any():
            if (z < 0.05).all():
                continue
            k = int(np.argmin(z)); q = pts[1 - k]; s = (z[1 - k] - 0.055) / (z[1 - k] - z[k]); pts[k] = q + (pts[k] - q) * s; a, b = pts
        bb = bbox(cam, pts, r)
        if bb is None:
            continue
        d, dd = cam.D[bb], cam.DD[bb]; t, y = hit_capsule(d, dd, o, a, b, r); m = t < dep[bb]
        if not m.any():
            continue
        tm = t[m].astype(np.float32); dm = d[m]; p = o + dm * tm[:, None]
        cc = a if y is None else a + (b - a) * y[m][:, None]; n = (p - cc) / r; v = dm / np.sqrt(dd[m])[:, None]; n = n / np.linalg.norm(n, axis=1, keepdims=True)
        if mat == 'ball':
            col = shade(n, YEL, v, lit, .10, .56, .60)
        elif mat == 'rim':
            loc = (p - x) @ R; base = np.repeat(RIM[None], len(p), 0); ph = np.degrees(np.arctan2(loc[:, 1], loc[:, 0])) - 20; dph = np.abs((ph + 20) % 40 - 20)
            rad = np.hypot(loc[:, 0], loc[:, 1]); dot = (np.hypot(np.radians(dph) * rad, rad - G['R'] * .998) < 0.0017) & (loc[:, 2] > 0.004) & (rad < 1.12 * G['R'])
            base[dot] = [120, 80, 45]; seam = np.abs(loc[:, 2] + 0.001) < 0.0006; base[seam] *= .8; col = shade(n, base, v, lit, .16, .58, .52)
        elif mat == 'butt':
            col = shade(n, RIM * .95, v, lit, .15, .55, .5)
        elif mat == 'grip':
            s = ((p - a) @ (b - a)) / np.linalg.norm(b - a); col = shade(n, GRIP, v, lit, .06) * (1 - .22 * (np.mod(s, .0105) < .0018))[:, None]
        elif mat == 'led':
            col = np.repeat(GREEN[None], len(p), 0)
        elif mat == 'dark':
            col = shade(n, BLACK, v, lit, .10)
        else:                                                          # white shell on the back, dark padding inside
            w = np.clip((n @ dors + (0.10 if mat == 'shell' else 0.35)) / .10, 0, 1)[:, None]; col = shade(n, BLACK, v, lit, .08) * (1 - w) + shade(n, WHITE, v, lit, .10, .52, .60) * w
        sub = img[bb]; sub[m] = col; ds = dep[bb]; ds[m] = tm
    if net:                                                            # white hexagonal net, alpha-blended
        _, _, _, _, _, R, x = [q for q in L if q[3] == 'rim'][0]; n = R[:, 2]; Rn = 0.955 * G['R']; ang = np.linspace(0, 2 * np.pi, 24)
        ring = x + (np.stack([np.cos(ang), np.sin(ang), 0 * ang], 1) * Rn) @ R.T; bb = bbox(cam, ring, 0.001)
        if bb is not None:
            d = cam.D[bb]; t = ((x - o) @ n) / (d @ n.astype(np.float32)); m = (t > .05) & (t < dep[bb]); p = (o + d[m] * t[m][:, None] - x) @ R; ok = np.hypot(p[:, 0], p[:, 1]) < Rn
            px = t[m] / cam.f * 1.0; s = 0.0052; u, v = p[:, 1] / s, p[:, 0] / (s * 0.866)
            row = np.round(v); du = u - 0.5 * (row % 2); cu = du - np.round(du); cv = (v - row) * 0.866
            q = np.maximum(np.abs(cu), 0.5 * np.abs(cu) + 0.866 * np.abs(cv)); e = (0.5 - q) * s   # distance to the cell border
            wd = 0.00058; al = np.clip((wd - e) / np.maximum(px, 2e-4) + .5, 0, 1) * 0.86 * ok; al = np.maximum(al, .10 * ok)
            sub = img[bb]; c = NET * (0.80 + 0.2 * abs(n @ LIGHT)); sub[m] = sub[m] * (1 - al[:, None]) + c * al[:, None]
    return img


# ---------------------------------------------------------------- background from the first frame
def tex_xy():
    x = np.arange(X1, X0, -RES); y = np.arange(Y1, Y0, -RES); return x, y      # rows: far -> near, columns: left -> right


def shadow_map(L):
    """soft shadow of the moving parts on the table (coarse top view), 1 = fully covered"""
    s = 0.004; h, w = int((X1 - X0) / s), int((Y1 - Y0) / s); acc = np.zeros((h, w), np.float32)
    lev = {}
    for a, b, r, mat, *_ in L:
        if mat == 'led':
            continue
        hh = max((a[2] + b[2]) / 2 - TZ, 0); k = min(int(hh / 0.03), 6); im = lev.setdefault(k, np.zeros((h, w), np.uint8))
        q = [p[:2] - LIGHT[:2] / LIGHT[2] * (p[2] - TZ) for p in (a, b)]; pt = [(int((Y1 - v[1]) / s * 8), int((X1 - v[0]) / s * 8)) for v in q]
        cv2.line(im, pt[0], pt[1], 255, max(1, int(round(2 * r / s))), cv2.LINE_AA, 3)
    for k, im in lev.items():
        hh = (k + .5) * 0.03; acc = 1 - (1 - acc) * (1 - cv2.GaussianBlur(im.astype(np.float32) / 255, (0, 0), 1.2 + 0.20 * hh / s) * (0.50 if k == 0 else 0.42 / (1 + 2.0 * hh)))
    return acc, s


def shadow_image(cam, sm):
    acc, s = sm; mx = ((Y1 - cam.tab[..., 1]) / s).astype(np.float32); my = ((X1 - cam.tab[..., 0]) / s).astype(np.float32)
    return cv2.remap(acc, mx, my, cv2.INTER_LINEAR, borderValue=0)


def silhouette(cam, L, grow=0.0):
    m = np.zeros((H, W), np.uint8)
    dep = np.full((H * SS, W * SS), np.inf, np.float32)
    for a, b, r, mat, *_ in L:
        z = np.array([(a - cam.C) @ cam.R[:, 2], (b - cam.C) @ cam.R[:, 2]])
        if (z < .06).any():
            continue
        bb = bbox(cam, np.array([a, b]), r + grow)
        if bb is None:
            continue
        t, _ = hit_capsule(cam.D[bb], cam.DD[bb], cam.C, a, b, r + grow); dep[bb] = np.minimum(dep[bb], t)
    return cv2.resize(np.isfinite(dep).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0


def rebuild_background(im, cam, L0, mask_ball):
    """removes racket, ball and hands from the first frame; the cloth below is filled with the plaid pattern fitted to its visible part"""
    rack = [p for p in L0 if p[3] in ('rim', 'grip', 'butt')]; robot = [p for p in L0 if p[3] in ('shell', 'dark', 'led', 'shellarm')]; ball = [p for p in L0 if p[3] == 'ball']
    hole = silhouette(cam, rack, .003).astype(np.uint8); ct = np.zeros((H, W), np.uint8)
    rim = np.array([p[0] for p in rack if abs(np.linalg.norm(p[0] - rack[0][6]) - G['R']) < .003]); u, _ = cam.proj(rim); cv2.fillConvexPoly(ct, cv2.convexHull(u.astype(np.float32)).astype(np.int32), 1)
    sh = shadow_image(cam, shadow_map(rack + ball)) > 0.04
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    near_edge = np.zeros((H, W), np.uint8); near_edge[:, :110] = 1; near_edge[:, 560:] = 1
    rob = cv2.dilate(silhouette(cam, robot, .006).astype(np.uint8), np.ones((33, 33), np.uint8)); bright = ((hsv[..., 2] > 95) & (hsv[..., 1] < 60)).astype(np.uint8)
    dark = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 4) < 60
    hole = cv2.dilate(hole | ct, np.ones((17, 17), np.uint8)) | cv2.dilate(mask_ball.astype(np.uint8), np.ones((25, 25), np.uint8)) | sh.astype(np.uint8) | rob
    hole = hole > 0
    # top view of the table
    x, y = tex_xy(); Xg, Yg = np.meshgrid(x, y, indexing='ij'); u, _ = cam.proj(np.stack([Xg, Yg, np.full(Xg.shape, TZ)], -1)); mu, mv = u[..., 0].astype(np.float32), u[..., 1].astype(np.float32)
    top = cv2.remap(im, mu, mv, cv2.INTER_LINEAR, borderValue=0).astype(np.float32); inside = (mu > 1) & (mu < W - 2) & (mv > 1) & (mv < H - 2)
    known = inside & (cv2.remap(hole.astype(np.uint8), mu, mv, cv2.INTER_NEAREST, borderValue=1) == 0)
    th = cv2.cvtColor(top.astype(np.uint8), cv2.COLOR_BGR2HSV); gray = top.mean(-1)
    cloth = known & (cv2.GaussianBlur(gray, (0, 0), 5) > 70) & (th[..., 1] < 105) & (th[..., 2] > 60)
    cloth = cv2.erode(cloth.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    el, er = np.array(G['edge_line'][0]), np.array(G['edge_line'][1])          # straight borders of the table, fixed scene geometry
    on = (Yg < np.polyval(el, Xg)) & (Yg > np.polyval(er, Xg)); hid = inside & (cv2.remap(hole.astype(np.uint8), mu, mv, cv2.INTER_NEAREST, borderValue=1) > 0)
    # plaid: average the visible cloth along both weave directions; their product over the local mean continues the stripes across the hole
    sat = cv2.cvtColor(top.astype(np.uint8), cv2.COLOR_BGR2HSV)[..., 1]; kn = (on & inside & ~hid & (sat < 110) & (top.mean(-1) > 55)).astype(np.uint8); kn = cv2.erode(kn, np.ones((3, 3), np.uint8)).astype(np.float32)
    lt = np.log(np.maximum(top, 6)).astype(np.float32); avg = lambda sx, sy: cv2.GaussianBlur(lt * kn[..., None], (0, 0), sigmaX=sx, sigmaY=sy) / (cv2.GaussianBlur(kn, (0, 0), sigmaX=sx, sigmaY=sy)[..., None] + 1e-6)
    est = np.exp(np.clip(avg(1.2, 42) + avg(42, 1.2) - avg(42, 42), 1.8, 5.5)); fill = np.where((hid & on)[..., None], est, top); lost = hid
    rng = np.random.default_rng(1); fill = fill + cv2.GaussianBlur(rng.normal(0, 1, fill.shape[:2]).astype(np.float32), (0, 0), 1.0)[..., None] * 4 * lost[..., None]
    # back into the camera image
    tx, ty = cam.tab[..., 0], cam.tab[..., 1]; mx, my = ((Y1 - ty) / RES).astype(np.float32), ((X1 - tx) / RES).astype(np.float32)
    f_im = cv2.remap(fill.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); on_im = cv2.GaussianBlur(cv2.remap(on.astype(np.float32), mx, my, cv2.INTER_LINEAR), (0, 0), .8)[..., None]
    g1 = im.astype(np.float32).mean(-1); off = on_im[..., 0] < .02; stray = off & (g1 > 62) & (np.arange(H)[:, None] > 60) & ((np.arange(W)[None] < 100) | (np.arange(W)[None] > 575))   # robot outside the table: the room is dark
    hole = hole | (cv2.dilate(stray.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (on_im[..., 0] < .5); w = (~hole & off & (g1 < 62)).astype(np.float32)[..., None]
    med = np.array([30, 27, 29.], np.float32); small = (cv2.GaussianBlur(im * w, (0, 0), 14) + med * .02) / (cv2.GaussianBlur(w, (0, 0), 14)[..., None] + .02)
    fillim = f_im * on_im + small * (1 - on_im); a = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.6)[..., None]; a = np.maximum(a, 0) * (cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)[..., None]
    a = np.where(hole[..., None], np.maximum(a, .75), a); plate = im * (1 - a) + fillim * a
    tex = np.where(known[..., None], top, fill); soft = cv2.GaussianBlur(known.astype(np.float32), (0, 0), 1.5)[..., None]; tex = np.where(known[..., None], top * soft + fill * (1 - soft), fill)
    tex = np.where(on[..., None], tex, np.where(known[..., None], top, 34.)); return plate.astype(np.float32), tex.astype(np.float32), (el, er), fill


def upsample(img):
    return cv2.resize(img, (W * SS, H * SS), interpolation=cv2.INTER_LINEAR)


def writer(path):
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    return subprocess.Popen([exe, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '10', '-i', '-', '-an', '-threads', '1',
                             '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)


def render_all(m, d, Q, im, mask, racket, ball, outp, rob, frames=None, novel=True, t0=None, limit=520.):
    """camera.mp4 first, then novel.mp4; if the machine is slow, frames are held so that the time limit is kept"""
    import time
    t0 = time.time() if t0 is None else t0; cam = Cam(sim.RCAM, sim.CCAM); sc = Scene(m)

    def setup(i):
        d.qpos[:] = Q[i]; mujoco.mj_kinematics(m, d); return sc.world(d, rob, i)
    plate, tex, edges, fill = rebuild_background(im, cam, setup(0), mask); idx = list(range(len(Q)) if frames is None else frames); out = {}

    def view(name, c, bg, dep, stop):
        w = writer(os.path.join(outp, name + '.mp4')) if frames is None else None; keep = out.setdefault(name, []); fr, skip, cost = None, 0, 0.
        for n, i in enumerate(idx):
            left = stop - (time.time() - t0); need = cost * (len(idx) - n)
            if fr is not None and (need > left and skip < int(np.ceil(need / max(left, 1e-3))) - 1 or left < cost):
                skip += 1                                              # too slow: hold the last picture
            else:
                t1 = time.time(); skip = 0; L = setup(i); lf = light_factor(L); sh = shadow_image(c, shadow_map(L))[..., None]
                big = upsample(bg * (1 - sh)).astype(np.float32); dp = np.full((H * SS, W * SS), np.inf, np.float32) if dep is None else dep.copy()
                fr = np.clip(cv2.resize(draw(c, big, dp, L, lf, sc.rk), (W, H), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8); dt = time.time() - t1; cost = dt if cost == 0 else .7 * cost + .3 * dt
            if w:
                w.stdin.write(fr.tobytes())
            else:
                keep.append(fr)
        if w:
            w.stdin.close(); w.wait()
    view('camera', cam, plate, None, limit * .62)
    if novel:
        import novel as nv
        nc, nimg, ndep = nv.static_view(tex, edges, fill, im, cam); view('novel', nc, nimg, ndep, limit)
    return out
