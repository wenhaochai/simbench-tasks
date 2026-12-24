"""Static part of the second viewpoint: table with the cloth seen in the first frame and simple 3D versions of the toys."""
import numpy as np
import cv2

import render as rd
import sim
from model import G

TZ = G['table_z']
XN, XF = 0.49, 0.98                                 # near and far end of the drawn table, m


def ground(cam, u, v):
    d = cam.R @ np.array([(u - 320) / cam.f, (v - 240) / cam.f, 1.]); return (cam.C + d * (TZ - cam.C[2]) / d[2])[:2]


# toys: kind, base centre in the first frame (px), image box (px: x0,y0,x1,y1) that is cleared from the cloth texture
TOYS = [('cupcake', (147, 88), (106, 12, 186, 116)), ('block', (213, 72), (180, 32, 246, 100)), ('cookie', (293, 92), (268, 68, 322, 110)),
        ('wheels', (353, 80), (326, 34, 384, 100)), ('tri', (412, 82), (380, 50, 442, 104), (170, 110, 40)), ('cupcake', (497, 74), (455, 0, 540, 104)),
        ('tri3', (73, 412), (30, 370, 118, 455), (30, 205, 245)), ('bar', (135, 465), (92, 442, 182, 479), (50, 40, 205)), ('disc', (193, 470), (160, 440, 222, 479), (38, 46, 62)),
        ('disc', (238, 470), (208, 440, 272, 479), (70, 215, 190)), ('tri3', (478, 445), (438, 406, 520, 479), (60, 110, 40)), ('can', (537, 405), (508, 366, 590, 430), (40, 34, 190))]


def ngon(c, r, n=20, a0=0.):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) + a0; return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


def toys(cam):
    P, S = [], []                                   # prisms (polygon, z0, z1, colour), spheres (centre, radius, colour)
    for t in TOYS:
        k, c = t[0], ground(cam, *t[1]); z = TZ
        if k == 'cupcake':
            P += [(ngon(c, .027), z, z + .020, (70, 120, 190)), (ngon(c, .031), z + .020, z + .036, (95, 150, 215))]
            S += [((*c, z + .038), .026, (185, 225, 240)), ((c[0] - .008, c[1] + .008, z + .054), .015, (40, 200, 245)), ((c[0] + .006, c[1] - .008, z + .064), .010, (45, 40, 200))]
        elif k == 'block':
            P.append((ngon(c, .030, 4, .55) , z, z + .026, (70, 65, 205)))
        elif k == 'cookie':
            P.append((ngon(c, .021), z, z + .012, (120, 175, 225)))
        elif k == 'wheels':
            P += [(ngon(c, .022), z, z + .014, (200, 150, 60)), (ngon(c, .022), z + .014, z + .026, (60, 210, 235)), (ngon(c, .022), z + .026, z + .042, (110, 175, 90)), (ngon(c, .008), z + .042, z + .0425, (50, 80, 45))]
        elif k in ('tri', 'tri3'):
            r = .027 if k == 'tri' else .036; P.append((ngon(c, r, 3, 0.), z, z + .014, t[3]))
            P += [(ngon(c + np.array([np.cos(a), np.sin(a)]) * r * .42, r * .19, 14), z + .014, z + .0143, tuple(.25 * q for q in t[3])) for a in (0, 2.094, 4.189)]
        elif k == 'bar':
            P.append((np.array([[.018, .032], [-.018, .032], [-.018, -.032], [.018, -.032]]) + c, z, z + .014, t[3])); P += [(ngon(c + np.array([0, s]), .008, 14), z + .014, z + .0143, (20, 16, 70)) for s in (-.015, .015)]
        elif k == 'disc':
            P.append((ngon(c, .025), z, z + .012, t[3]))
        else:
            P += [(ngon(c, .020), z, z + .030, t[3]), (ngon(c, .012), z + .030, z + .0303, (225, 225, 235)), (ngon(c, .008), z + .0303, z + .0306, t[3])]
    return P, S


def prism_planes(poly, z0, z1):
    c = poly.mean(0); Pt, N = [np.r_[c, z1], np.r_[c, z0]], [np.array([0, 0, 1.]), np.array([0, 0, -1.])]
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]; e = b - a; n = np.array([e[1], -e[0]]) / np.linalg.norm(e); n = n if n @ (a - c) > 0 else -n
        Pt.append(np.r_[a, z0]); N.append(np.r_[n, 0.])
    return Pt, N


def static_view(tex, edges, fill, im, cam):
    C = np.array([1.36, -0.12, 1.56]); nc = rd.Cam.look(C, [0.665, 0.030, TZ + 0.040], 700.)
    x, y = rd.tex_xy(); Xg, Yg = np.meshgrid(x, y, indexing='ij'); u, _ = cam.proj(np.stack([Xg, Yg, np.full(Xg.shape, TZ)], -1)); toy = np.zeros(Xg.shape, np.uint8)
    for t in TOYS:
        a, b, c, d = t[2]; toy |= ((u[..., 0] > a - 4) & (u[..., 0] < c + 4) & (u[..., 1] > b - 4) & (u[..., 1] < d + 40 * (d >= 479))).astype(np.uint8)
    seen = (u[..., 0] > 2) & (u[..., 0] < rd.W - 3) & (u[..., 1] > 2) & (u[..., 1] < rd.H - 3); y0, y1 = G['edge']; on = (Yg > y0 + .006) & (Yg < y1 - .006)
    bad = ((toy > 0) | ~seen | (Xg > .935)) & on; good = ~bad & on                       # toys, parts outside the first frame and the hazy far end are filled along the weave
    src = np.where(good[..., None], tex, 0).astype(np.float32); k = 1 / 3; h, w = Xg.shape; wh = (int(w * k), int(h * k))
    num, den = cv2.resize(src, wh, interpolation=cv2.INTER_AREA), cv2.resize(good.astype(np.float32), wh, interpolation=cv2.INTER_AREA)
    row = lambda q, r: cv2.GaussianBlur(q, (0, 0), sigmaX=r[0], sigmaY=r[1])
    st = [(row(num, r), row(den, r)[..., None]) for r in ((1, 45), (45, 1), (45, 45))]; f = [a / np.maximum(c, 1e-4) for a, c in st]
    rt = np.where(st[1][1] > .02, f[1] / np.maximum(f[2], 8), 1.); f0 = np.where(st[0][1] > .02, f[0], f[2]); f0 = np.where((st[0][1] > .02) | (st[2][1] > .02), f0, src[good].mean(0)); cloth = cv2.resize(np.clip(f0 * rt, 0, 245).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    wt = cv2.GaussianBlur(bad.astype(np.float32), (0, 0), 3)[..., None]; wt = np.where(bad[..., None], np.maximum(wt, .85), wt); top = np.where(on[..., None], tex, cloth) * (1 - wt) + cloth * wt
    P, S = toys(cam); sh = np.zeros(Xg.shape, np.float32)          # contact shadows of the toys
    pix = lambda q: np.stack([(rd.Y1 - q[:, 1]) / rd.RES, (rd.X1 - q[:, 0]) / rd.RES], 1).astype(np.int32)
    for poly, z0, z1, _ in P:
        if z0 <= TZ + 1e-6:
            lay = np.zeros(Xg.shape, np.float32); cv2.fillConvexPoly(lay, pix(poly - rd.LIGHT[:2] * .02), 1.); sh = np.maximum(sh, cv2.GaussianBlur(lay, (0, 0), 5))
    top = top * (1 - .45 * sh[..., None])
    D, dd = nc.D, nc.DD; h, w = D.shape[:2]; dep = np.full((h, w), np.inf, np.float32); img = np.zeros((h, w, 3), np.float32)
    dz = np.where(np.abs(D[..., 2]) < 1e-6, -1e-6, D[..., 2]); zf = TZ - .75; tf = (zf - C[2]) / dz; X = C + D * tf[..., None]     # floor and dark room
    fl = (tf > 0); r2 = np.hypot(X[..., 0] - .7, X[..., 1]); img[:] = (62, 58, 58); img[fl] = (np.array([46, 44, 46.])[None] * (1.15 - .45 * np.clip(r2[fl] / 2.5, 0, 1))[:, None]); dep[fl] = tf[fl]
    y0, y1 = G['edge']; quad = np.array([[XF, y1], [XN, y1], [XN, y0], [XF, y0]]); Pt, N = prism_planes(quad, TZ - .022, TZ); t, k = rd.hit_convex(D, C, Pt, N); m = t < dep
    q = C + D[m] * t[m][:, None]; mx = ((rd.Y1 - q[:, 1]) / rd.RES).astype(np.float32)[None]; my = ((rd.X1 - q[:, 0]) / rd.RES).astype(np.float32)[None]
    col = np.concatenate([cv2.remap(top.astype(np.float32), mx[:, i:i + 30000], my[:, i:i + 30000], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0] for i in range(0, mx.shape[1], 30000)])
    img[m] = col * np.where(k[m] == 0, 1., .55)[:, None]; dep[m] = t[m]
    for poly, z0, z1, c in P:
        ce = np.r_[poly.mean(0), (z0 + z1) / 2]; bb = rd.bbox(nc, ce[None], np.linalg.norm(poly - ce[:2], axis=1).max() + (z1 - z0))
        if bb is None:
            continue
        Pt, N = prism_planes(poly, z0, z1); d = D[bb]; t, k = rd.hit_convex(d, C, Pt, N); m = t < dep[bb] - 1e-5
        if m.any():
            n = np.array(N, np.float32)[k[m]]; v = d[m] / np.sqrt(dd[bb][m])[:, None]; img[bb][m] = rd.shade(n, np.array(c, np.float32), v, 1., .08); dep[bb][m] = t[m]
    for c, r, colr in S:
        c = np.array(c); bb = rd.bbox(nc, c[None], r); 
        if bb is None:
            continue
        d = D[bb]; t, _ = rd.hit_capsule(d, dd[bb], C, c, c, r); m = t < dep[bb]
        if m.any():
            n = (C + d[m] * t[m][:, None] - c) / r; v = d[m] / np.sqrt(dd[bb][m])[:, None]; img[bb][m] = rd.shade(n, np.array(colr, np.float32), v, 1., .10); dep[bb][m] = t[m]
    return nc, cv2.resize(np.clip(img, 0, 255), (rd.W, rd.H), interpolation=cv2.INTER_AREA).astype(np.float32), dep.astype(np.float32)
