"""Pictures of the finished simulation: a small numpy ray caster (z-buffer, analytic cylinders and boxes).
background.png is one still picture of the empty scene (no arm, no block), used as texture."""
import json
import os
import cv2
import imageio_ffmpeg
import numpy as np
import robot
import scene

HERE = os.path.dirname(os.path.abspath(__file__))
#          B    G    R   diffuse gain, gloss, sharpness
MAT = dict(blue=((188, 166, 122), .74, .12, 12), grey=((92, 96, 99), .78, .12, 10), silver=((118, 124, 128), .72, .95, 16),
           black=((26, 26, 28), .8, .12, 20), stick=((58, 48, 46), .8, .10, 14), cable=((18, 18, 20), .7, .1, 10), dark=((40, 40, 42), .8, .1, 10), pillar=((44, 50, 54), .85, .05, 8))
LIGHTS = [(np.array([.25, -.35, 1.]), .62), (np.array([.9, .5, .75]), .30)]
LIGHTS = [(d / np.linalg.norm(d), w) for d, w in LIGHTS]
TABLE = (.262, .845, -.623, .52)      # x0, x1, y0, y1 of the table top
RED = np.array([27., 31., 158.])


class View:
    def __init__(self, cam, w, h, ss):
        self.cam, self.w, self.h, self.ss = cam, w, h, ss
        self.W, self.H = w * ss, h * ss
        u = (np.arange(self.W) + .5) / ss - .5
        v = (np.arange(self.H) + .5) / ss - .5
        self.u, self.v = np.meshgrid(u, v)
        d = np.stack([(self.u - cam.cx) / cam.f, (self.v - cam.cy) / cam.f, np.ones_like(self.u)], -1)
        self.d = d @ cam.R                      # ray direction, unit depth along the optical axis
        self.dn = np.linalg.norm(self.d, axis=-1)

    def box(self, P, pad=1.5):
        Q = P @ self.cam.R.T + self.cam.t
        if (Q[:, 2] < .05).all():
            return None
        if (Q[:, 2] < .05).any():
            return 0, self.W, 0, self.H
        p = self.cam.project(P)
        x0, y0 = np.floor((p.min(0) - pad) * self.ss).astype(int)
        x1, y1 = np.ceil((p.max(0) + pad + 1) * self.ss).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.W), min(y1, self.H)
        return (x0, x1, y0, y1) if x1 > x0 and y1 > y0 else None


def shade(col, n, view_dir, gloss, sharp):
    amb = .48 + .14 * n[..., 2]
    s = np.zeros(n.shape[:-1])
    for l, w in LIGHTS:
        amb = amb + w * np.clip(n @ l, 0, None)
        hv = l - view_dir
        hv = hv / np.linalg.norm(hv, axis=-1, keepdims=True)
        s = s + gloss * w * np.clip((n * hv).sum(-1), 0, 1) ** sharp
    return col * amb[..., None] + 190 * s[..., None]


def draw_cylinder(V, img, zb, p0, p1, r, mat):
    ax = p1 - p0
    L = np.linalg.norm(ax)
    if L < 1e-6:
        return
    ax = ax / L
    e = np.sqrt(np.clip(1 - ax ** 2, 0, 1)) * r
    lo, hi = np.minimum(p0, p1) - e, np.maximum(p0, p1) + e
    b = V.box(np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]))
    if b is None:
        return
    x0, x1, y0, y1 = b
    d = V.d[y0:y1, x0:x1]
    o = V.cam.C - p0
    da, oa = d @ ax, o @ ax
    dp, op = d - da[..., None] * ax, o - oa * ax
    A, B, C = (dp * dp).sum(-1), dp @ op, op @ op - r * r
    D = B * B - A * C
    with np.errstate(all='ignore'):
        t = np.where(D >= 0, (-B - np.sqrt(np.maximum(D, 0))) / np.maximum(A, 1e-12), np.inf)
        s = oa + t * da
        t = np.where((s >= 0) & (s <= L) & (t > .02), t, np.inf)
        n = (op + t[..., None] * dp) / r
        for h, sg in ((0., -1.), (L, 1.)):
            tc = (h - oa) / da
            q = op + tc[..., None] * dp
            ok = ((q * q).sum(-1) <= r * r) & (tc > .02) & (tc < t) & (da * sg < 0)
            t = np.where(ok, tc, t)
            n = np.where(ok[..., None], ax * sg, n)
    Z = zb[y0:y1, x0:x1]
    m = t < Z
    if m.any():
        Z[m] = t[m]
        col, k, gloss, sharp = MAT[mat]
        img[y0:y1, x0:x1][m] = shade(np.array(col, float) * k, n[m], d[m] / V.dn[y0:y1, x0:x1][m][:, None], gloss, sharp)


def draw_block(V, img, zb, geo, pose, ao):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    L, W, S, Ws, H = geo
    b = V.box(scene.block_boxes(geo, pose).reshape(-1, 3))
    if b is None:
        return
    x0, x1, y0, y1 = b
    d = V.d[y0:y1, x0:x1] @ R
    o = (V.cam.C - [pose[0], pose[1], 0]) @ R
    Z = zb[y0:y1, x0:x1]
    for lo, hi in (((-L / 2, 0, 0), (L / 2, W, H)), ((-Ws / 2, -S, 0), (Ws / 2, W / 2, H))):
        with np.errstate(all='ignore'):
            ta, tb = (np.array(lo) - o) / d, (np.array(hi) - o) / d
        tn, tf = np.minimum(ta, tb), np.maximum(ta, tb)
        k, t0 = tn.argmax(-1), tn.max(-1)
        m = (t0 < tf.min(-1)) & (t0 > .02) & (t0 < Z)
        if not m.any():
            continue
        Z[m] = t0[m]
        n = np.zeros(d.shape)
        np.put_along_axis(n, k[..., None], -np.sign(np.take_along_axis(d, k[..., None], -1)), -1)
        nw = n[m] @ R.T
        p = o + t0[m][:, None] * d[m]
        # top bright; sides facing the camera side of the room a bit brighter than those to the left/right
        g = np.where(nw[:, 2] > .5, 1., .70 + .06 * nw[:, 0] - .04 * nw[:, 1])
        g = g * np.where(nw[:, 2] > .5, 1., .86 + .14 * np.clip(p[:, 2] / H, 0, 1))
        pw = p @ R.T + [pose[0], pose[1], 0]
        g = g * (1 - .55 * sample(ao, pw))
        img[y0:y1, x0:x1][m] = RED * g[:, None] + (1 - np.minimum(g, 1))[:, None] * 6


GX, GY, GS = np.arange(.0, 1.2, .02), np.arange(-.9, .9, .02), .02


def bilinear(im, u, v):
    """im at (column u, row v); 0 outside."""
    h, w = im.shape[:2]
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    ok = (u0 >= 0) & (v0 >= 0) & (u0 < w - 1) & (v0 < h - 1)
    u0, v0 = np.where(ok, u0, 0), np.where(ok, v0, 0)
    a, b = np.where(ok, u - u0, 0), np.where(ok, v - v0, 0)
    if im.ndim == 3:
        a, b, ok = a[..., None], b[..., None], ok[..., None]
    return ok * ((1 - b) * ((1 - a) * im[v0, u0] + a * im[v0, u0 + 1]) + b * ((1 - a) * im[v0 + 1, u0] + a * im[v0 + 1, u0 + 1]))


def sample(ao, p):
    return bilinear(ao, (p[..., 1] - GY[0]) / GS, (p[..., 0] - GX[0]) / GS)


def occlusion(parts):
    """How much of the diffuse ceiling light the arm takes from each spot of the table."""
    X, Y = np.meshgrid(GX, GY, indexing='ij')
    a = np.zeros(X.shape)
    for p0, p1, r, m in parts:
        L = np.linalg.norm(p1 - p0)
        if min(p0[2], p1[2]) > .75 or m in ('cable', 'pillar', 'dome') or L < 1e-6:
            continue
        n = max(1, int(np.ceil(L / .04)))
        for k in range(n):
            q = p0 + (p1 - p0) * (k + .5) / n
            h = max(q[2], .012)
            d2 = (X - q[0]) ** 2 + (Y - q[1]) ** 2 + h * h
            a += (2 * r * min(L / n, 2 * r) / np.pi) * h * h / (d2 * d2) * 1.25
    return 1 - np.exp(-a)


class Set:
    """Static surroundings: table, wall, floor and the pedestal of the arm."""
    def __init__(self, bg, cam0, V, same):
        self.V, H0, W0 = V, *bg.shape[:2]
        C, d = V.cam.C, V.d
        with np.errstate(all='ignore'):
            tt = -C[2] / d[..., 2]
        P = C + tt[..., None] * d
        x0, x1, y0, y1 = TABLE
        self.on = (tt > 0) & (P[..., 0] > x0) & (P[..., 0] < x1) & (P[..., 1] > y0) & (P[..., 1] < y1)
        self.P = np.where(self.on[..., None], P, 9.)
        bgf = bg.astype(np.float32)
        if same:
            self.img = cv2.remap(bgf, V.u.astype(np.float32), V.v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)
            self.z = np.where(self.on, tt, 1e6)      # everything else is behind the arm
            return
        z = np.full(d.shape[:2], 1e6)
        img = np.full(d.shape, 40.)
        def surface(t, ok, plain, tex, shade_=1.):
            m = ok & (t > 0) & (t < z)
            z[m] = t[m]
            q = C + t[m][:, None] * d[m]
            col = np.tile(np.array(plain, float), (len(q), 1))
            if tex:
                u = cam0.project(q)
                uc, vc = np.clip(u[:, 0], 14, W0 - 16), np.clip(u[:, 1], 78, H0 - 16)
                f = np.clip(1 - np.hypot(u[:, 0] - uc, u[:, 1] - vc) / 10, 0, 1)[:, None]
                col = f * bilinear(bgf, uc, vc) + (1 - f) * bilinear(cv2.GaussianBlur(bgf[74:], (0, 0), 9), uc, vc - 74)
            img[m] = col * shade_
        def plane(axis, val):
            with np.errstate(all='ignore'):
                t = (val - C[axis]) / d[..., axis]
            return t, C + np.where(np.isfinite(t), t, 0)[..., None] * d
        with np.errstate(all='ignore'):
            surface(tt, self.on, (196, 192, 192), True)
            for axis, val in ((0, x1), (0, x0), (1, y0), (1, y1)):
                t, p = plane(axis, val)
                o = p[..., 1 - axis]
                lim = (y0, y1) if axis == 0 else (x0, x1)
                surface(t, (p[..., 2] < 0) & (p[..., 2] > -.03) & (o > lim[0]) & (o < lim[1]), (120, 118, 118), False)
            FLOOR, WALL = -.75, -.92
            t, p = plane(0, WALL)
            surface(t, p[..., 2] > FLOOR + .1, (74, 82, 86), False)
            surface(t, (p[..., 2] <= FLOOR + .1) & (p[..., 2] > FLOOR), (34, 38, 42), False)
            t, p = plane(2, FLOOR)
            surface(t, p[..., 0] > WALL, (58, 62, 66), False)
        self.img, self.z = img, z
        for lx in (x0 + .05, x1 - .05):
            for ly in (y0 + .06, y1 - .06):
                draw_cylinder(V, img, z, np.array([lx, ly, -.75]), np.array([lx, ly, -.03]), .025, 'dark')


def frame(st, geo, pose, tip, q, g):
    V = st.V
    img, z = st.img.copy(), st.z.copy()
    parts = robot.arm(tip, g)[0]
    ao = occlusion(parts)
    # shadows on the table: the arm, and a soft contact shadow of the block
    sh = np.zeros(z.shape)
    sh[st.on] = .44 * sample(ao, st.P[st.on])
    c, s = np.cos(pose[2]), np.sin(pose[2])
    X, Y = st.P[..., 0] - pose[0], st.P[..., 1] - pose[1]
    x, y = c * X + s * Y, -s * X + c * Y
    L, W, S, Ws, H = geo
    dist = np.minimum(np.hypot(np.maximum(abs(x) - L / 2, 0), np.maximum(abs(y - W / 2) - W / 2, 0)),
                      np.hypot(np.maximum(abs(x) - Ws / 2, 0), np.maximum(abs(y + S / 2) - S / 2, 0)))
    sh = 1 - (1 - sh) * np.where(st.on, 1 - .30 * np.exp(-dist / .008), 1)
    img *= (1 - sh)[..., None] * np.array([.985, .99, 1.0]) ** (sh * 6)[..., None]
    draw_block(V, img, z, geo, pose, ao)
    for p0, p1, r, m in parts:
        if m == 'dome':
            draw_ellipsoid(V, img, z, p0, p1 - p0, r, 'blue')
            continue
        draw_cylinder(V, img, z, p0, p1, r, m)
        if m == 'stick':                            # rounded end
            draw_ellipsoid(V, img, z, p1, np.array([0, 0, r]), r, m)
    small = cv2.resize(np.clip(img, 0, 255).astype(np.float32), (V.w, V.h), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (0, 0), .45 * V.w / 320).round().astype(np.uint8)


def draw_ellipsoid(V, img, zb, c, semi, r, mat):
    """Ellipsoid of revolution: semi-axis vector `semi`, radius r across it."""
    h = np.linalg.norm(semi)
    ax = semi / h
    b = V.box(np.array([c + max(r, h) * (2 * np.array(s) - 1) for s in np.ndindex(2, 2, 2)]))
    if b is None:
        return
    x0, x1, y0, y1 = b
    d = V.d[y0:y1, x0:x1]
    o = V.cam.C - c
    k = r / h - 1                                   # stretch along the axis makes it a ball
    ds, os_ = d + k * (d @ ax)[..., None] * ax, o + k * (o @ ax) * ax
    A, B = (ds * ds).sum(-1), ds @ os_
    D = B * B - A * (os_ @ os_ - r * r)
    t = np.where(D > 0, (-B - np.sqrt(np.maximum(D, 0))) / A, np.inf)
    Z = zb[y0:y1, x0:x1]
    m = (t < Z) & (t > .02)
    if m.any():
        Z[m] = t[m]
        col, g, gloss, sharp = MAT[mat]
        n = (os_ + t[m][:, None] * ds[m]) / r
        n = n + k * (n @ ax)[:, None] * ax
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        img[y0:y1, x0:x1][m] = shade(np.array(col, float) * g, n, d[m] / V.dn[y0:y1, x0:x1][m][:, None], gloss, sharp)


def look_at(eye, target, f, w, h):
    eye, z = np.array(eye, float), np.array(target, float) - np.array(eye, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return scene.Camera(f, (w - 1) / 2, (h - 1) / 2, cv2.Rodrigues(R)[0][:, 0], -R @ eye)


def background(first, cam, geo, pose, tip, g):
    """The still background with the brightness of this recording."""
    bg = cv2.imread(os.path.join(HERE, 'background.png')).astype(np.float32)
    free = np.ones(bg.shape[:2], np.uint8)
    for p0, p1, r, m in robot.arm(tip, g)[0]:
        n = np.linalg.norm(p1 - p0)
        p = p0 + (p1 - p0) * np.linspace(0, 1, 12)[:, None]
        Q = p @ cam.R.T + cam.t
        for u, z in zip(cam.project(p), Q[:, 2]):
            if z > .1 and np.abs(u).max() < 2000:
                cv2.circle(free, tuple(int(k) for k in u), int(cam.f * r / z * 1.5 + 14), 0, -1)
    free[cv2.dilate(scene.silhouette(cam, geo, pose, free.shape).astype(np.uint8), np.ones((15, 15))) > 0] = 0
    ys = np.arange(len(free)) > 76
    m = (free > 0) & ys[:, None] & (bg.min(-1) > 120)
    if m.sum() > 2000:
        bg *= np.clip(np.median(first[m].astype(float) / np.maximum(bg[m], 1), 0) * 1.02, .7, 1.4)
    return np.clip(bg, 0, 255)


def writer(path, w, h):
    o = imageio_ffmpeg.write_frames(path, (w, h), pix_fmt_in='bgr24', fps=10, codec='libx264', macro_block_size=1, output_params=['-crf', '16', '-threads', '1'])
    o.send(None)
    return o


def videos(IN, OUT, cam, geo, poses, tips, q, P):
    g = dict(P['arm'], stick_r=q['rs'])
    first = cv2.imread(os.path.join(IN, 'first.png'))
    h, w = first.shape[:2]
    bg = background(first, cam, geo, poses[0], tips[0], g)
    n = P['novel']
    nw, nh = n['size']
    ncam = look_at(n['eye'], n['target'], n['f'], nw, nh)
    for name, c, a, b, same, ss in (('camera.mp4', cam, w, h, True, 3), ('novel.mp4', ncam, nw, nh, False, 2)):
        st = Set(bg, cam, View(c, a, b, ss), same)
        o = writer(os.path.join(OUT, name), a, b)
        for pose, tip in zip(poses, tips):
            o.send(frame(st, geo, pose, tip, q, g).tobytes())
        o.close()
