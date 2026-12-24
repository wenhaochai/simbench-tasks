"""Small numpy ray caster: table, wall, block, UR5-like arm with the stick. Two views."""
import os
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
W, H, SS = 320, 240, 2
LIGHT = np.array([.25, .15, 1.]) / np.linalg.norm([.25, .15, 1.])
# BGR
BLUE, GREY, SILVER, DARK, BLACK = (168, 150, 112), (72, 77, 83), (165, 168, 172), (52, 48, 50), (28, 26, 28)
ARM = dict(base=(0., 0., .0), flange=.2, d1=.089159, a2=.425, a3=.39225, d4=.10915, d5=.09465, d6=.0823)
if os.path.exists(HERE + '/arm.json'):
    import json
    ARM.update(json.load(open(HERE + '/arm.json')))


class Cam:
    def __init__(s, R, t, f, cx, cy):
        s.R, s.t, s.f, s.cx, s.cy = np.asarray(R, float), np.asarray(t, float), f, cx, cy
        s.C = -s.R.T @ s.t
        u, v = np.meshgrid((np.arange(W * SS) + .5) / SS - .5, (np.arange(H * SS) + .5) / SS - .5)
        s.D = np.stack([(u - cx) / f, (v - cy) / f, np.ones_like(u)], -1) @ s.R    # depth along axis = t

    def project(s, X):
        Y = X @ s.R.T + s.t
        z = np.maximum(Y[..., 2], 1e-3)
        return np.stack([s.f * Y[..., 0] / z + s.cx, s.f * Y[..., 1] / z + s.cy], -1), Y[..., 2]

    @staticmethod
    def look(eye, at, f):
        eye, at = np.array(eye, float), np.array(at, float)
        k = (at - eye) / np.linalg.norm(at - eye)
        r = np.cross(k, [0, 0, 1.])
        r /= np.linalg.norm(r)
        R = np.stack([r, np.cross(k, r), k])
        return Cam(R, -R @ eye, f, 159.5, 119.5)


# ---------- robot
def arm(tip):
    """Closed-form inverse kinematics (vertical tool, elbow up) -> list of primitives (type, a, b, ra, rb, colour, metal)"""
    P = ARM
    base = np.array(P['base'])
    up = np.array([0, 0, 1.])
    T = np.r_[tip, 0.]
    F = T + up * P['flange']                    # tool flange
    P5 = F + up * P['d6']
    d = P5[:2] - base[:2]
    rho = np.sqrt(max(d @ d - P['d4'] ** 2, 1e-4))
    a = np.arctan2(d[1], d[0]) + np.arctan2(P['d4'], rho)
    e = np.array([np.cos(a), np.sin(a), 0])     # radial direction of the arm plane
    n = np.array([np.sin(a), -np.cos(a), 0])    # joint 2-4 axis
    S = base + up * P['d1']
    reach, hgt = rho - P['d5'], P5[2] - S[2]
    D = min(np.hypot(reach, hgt), .999 * (P['a2'] + P['a3']))
    al = np.arctan2(hgt, reach) + np.arccos((P['a2'] ** 2 + D * D - P['a3'] ** 2) / (2 * P['a2'] * D))
    E = S + P['a2'] * (np.cos(al) * e + np.sin(al) * up)
    w = S + reach * e + hgt * up                # joint 4 centre in the shoulder plane
    P4 = w + P['d4'] * n
    o1, o2 = .13585, .016
    A, E1, E0, W0 = S + o1 * n, E + o1 * n, E + o2 * n, w + o2 * n
    fd = (W0 - E0) / np.linalg.norm(W0 - E0)
    cyl = lambda a, b, r, c, m=0, r2=None: ('c', a, b, r, r if r2 is None else r2, c, m)
    ell = lambda c, ax, r, h, col: ('e', c, ax, r, h, col, 0)
    q = [cyl(S - .09 * up, S + .055 * up, .06, GREY, 1),
         cyl(S - .05 * n, A + .055 * n, .058, GREY, 1), ell(S - .05 * n, n, .058, .03, BLUE), ell(A + .055 * n, n, .058, .03, BLUE),
         cyl(A, E1, .052, SILVER, 1), cyl(E0 - .045 * n, E1 + .05 * n, .056, GREY, 1),
         ell(E1 + .05 * n, n, .056, .028, BLUE), ell(E0 - .045 * n, n, .056, .025, BLUE),
         cyl(E0, W0 - .125 * fd, .036, SILVER, 1), cyl(W0 - .125 * fd, W0 - .095 * fd, .039, BLACK), cyl(W0 - .095 * fd, W0 - .05 * fd, .036, SILVER, 1),
         cyl(W0 - .05 * fd, W0, .036, GREY, 1), cyl(W0 - .035 * n, P4 + .025 * n, .037, GREY, 1),
         ell(W0 - .035 * n, n, .037, .027, BLUE), ell(P4 + .025 * n, n, .037, .022, BLUE),
         cyl(P4 - .01 * e, P5, .036, GREY, 1), ell(P5 + .012 * e + .004 * up, (e + up) / 2 ** .5, .040, .037, BLUE),
         cyl(P5 + .0 * up, F + .03 * up, .037, GREY, 1),
         cyl(F + .03 * up, F + .006 * up, .0365, SILVER, 1), cyl(F + .006 * up, F - .012 * up, .041, BLACK),
         cyl(F - .012 * up, T + .012 * up, .0135, DARK), ell(T + .012 * up, up, .0135, .012, DARK)]
    # cable from joint 4 to the tool
    p0, p3 = W0 - .13 * fd - .045 * n, P5 - .03 * up - .045 * n
    p1, p2 = p0 - .10 * n + .06 * e, p3 - .16 * n
    tt = np.linspace(0, 1, 11)[:, None]
    c = (1 - tt) ** 3 * p0 + 3 * (1 - tt) ** 2 * tt * p1 + 3 * (1 - tt) * tt ** 2 * p2 + tt ** 3 * p3
    q += [cyl(c[i], c[i + 1], .005, BLACK) for i in range(10)]
    return q


def hit_cyl(O, D, a, b, ra, rb):
    ax = b - a
    L = np.linalg.norm(ax)
    ax = ax / L
    oc = O - a
    dz, oz = D @ ax, oc @ ax
    dp, op = D - dz[..., None] * ax, oc - oz * ax
    A, B, C = (dp * dp).sum(-1) + 1e-12, dp @ op, op @ op - ra * ra
    disc = B * B - A * C
    t = np.where(disc > 0, (-B - np.sqrt(np.maximum(disc, 0))) / A, np.inf)
    z = oz + np.where(np.isfinite(t), t, 0) * dz
    t = np.where((z >= 0) & (z <= L) & (t > 0), t, np.inf)
    N = (op + np.where(np.isfinite(t), t, 0)[..., None] * dp) / ra
    for zc, s in ((0, -1.), (L, 1.)):
        tc = (zc - oz) / np.where(abs(dz) < 1e-9, 1e-9, dz)
        q = op + tc[..., None] * dp
        ok = ((q * q).sum(-1) < ra * ra) & (tc > 0) & (tc < t)
        t = np.where(ok, tc, t)
        N[ok] = s * ax
    return t, N


def hit_ell(O, D, c, ax, r, h):
    M = np.eye(3) / r + np.outer(ax, ax) * (1 / h - 1 / r)
    o, d = M @ (O - c), D @ M
    A, B, C = (d * d).sum(-1), d @ o, o @ o - 1
    disc = B * B - A * C
    t = np.where(disc > 0, (-B - np.sqrt(np.maximum(disc, 0))) / A, np.inf)
    t = np.where(t > 0, t, np.inf)
    N = (o + np.where(np.isfinite(t), t, 0)[..., None] * d) @ M
    return t, N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)


def hit_box(O, D, R, c, lo, hi):
    o, d = R.T @ (O - c), D @ R
    d = np.where(abs(d) < 1e-9, 1e-9, d)
    t1, t2 = (lo - o) / d, (hi - o) / d
    tn, tf = np.minimum(t1, t2), np.maximum(t1, t2)
    k = tn.argmax(-1)
    t = tn.max(-1)
    t = np.where((t < tf.min(-1)) & (t > 0), t, np.inf)
    return t, -np.sign(np.take_along_axis(d, k[..., None], -1)) * R.T[k]


class Scene:
    def __init__(s, params, first):
        c = params['camera']
        s.real = Cam(cv2.Rodrigues(np.array(c[:3]))[0], c[3:6], c[6], c[7], c[8])
        s.block = params['block']
        s.zt = s.block[5]
        s.novel = Cam.look((1.15, -.95, .95), (.43, -.02, .06), 330.)
        s.plate, s.wall = [cv2.imread(f'{HERE}/{f}.png').astype(np.float32) for f in ('plate', 'wall')]
        # exposure of this recording, from the empty near side of the table
        g = [np.median(i[205:224, 20:300].reshape(-1, 3), 0) for i in (first.astype(np.float32), s.plate)]
        gain = np.clip(g[0] / g[1], .85, 1.18)
        s.plate, s.wall = s.plate * gain, s.wall * gain
        s.gain = gain
        s.bg = {id(s.real): s.background(s.real, True), id(s.novel): s.background(s.novel, False)}

    def background(s, cam, same):
        """colour, depth, table coordinates of the static scene"""
        O, D = cam.C, cam.D
        t = (s.zt - O[2]) / np.minimum(D[..., 2], -1e-9)
        t = np.where(D[..., 2] < -1e-6, t, np.inf)
        X = O + np.where(np.isfinite(t), t, 0)[..., None] * D
        on = np.isfinite(t) & (X[..., 0] > s.edge(71.5)) & (X[..., 0] < s.edge(228.5)) & (abs(X[..., 1] + .03) < .80)
        depth = np.where(on, t, 50.)
        look = lambda img, P, top, bot: cv2.remap(img, np.clip(P[..., 0], 12, 307).astype(np.float32), np.clip(P[..., 1], top, bot).astype(np.float32), cv2.INTER_LINEAR)
        if same:
            uv = np.stack(np.meshgrid((np.arange(W * SS) + .5) / SS - .5, (np.arange(H * SS) + .5) / SS - .5), -1).astype(np.float32)
            col = cv2.remap(s.plate, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            return col, depth, X, on
        # wall behind the robot, side wall and floor
        col = np.full(D.shape, 40., np.float32)
        tb = np.full(t.shape, np.inf)
        xw, yw, zf = -.75, 1.9, -.75
        for ax, val in ((0, xw), (1, yw), (2, zf)):
            q = (val - O[ax]) / np.where(abs(D[..., ax]) < 1e-9, 1e-9, D[..., ax])
            q = np.where(q > 0, q, np.inf)
            Y = O + np.where(np.isfinite(q), q, 0)[..., None] * D
            m = q < tb
            if ax == 0:
                v = np.clip(s.real.project(Y)[0][..., 1], 0, 69).astype(np.float32)      # wall and skirting colours by height
                c = cv2.remap(s.wall[:, 238:262].mean(1, keepdims=True), np.zeros_like(v), v, cv2.INTER_LINEAR)
            elif ax == 1:
                c = np.where(Y[..., 2:] < -.6, 55., np.array([78., 88., 92.])) * np.ones(3)
            else:
                c = np.array([62., 70., 74.]) * np.ones(Y.shape)
            col[m] = c[m]
            tb = np.where(m, q, tb)
        # table edge (4 cm board) and top
        lo, hi = np.array([s.edge(71.5), -.83, s.zt - .035]), np.array([s.edge(228.5), .77, s.zt - .0005])
        q, N = hit_box(O, D, np.eye(3), np.zeros(3), lo, hi)
        m = np.isfinite(q)
        col[m] = 95
        depth = np.where(m, q, depth)
        top = look(s.plate, s.real.project(X)[0], 74, 226)
        # fade to the mean table colour where the camera never saw the table
        P = s.real.project(X)[0]
        k = np.clip((P[..., 0] - 14) / 45, 0, 1) * np.clip((300 - P[..., 0]) / 45, 0, 1) * np.clip((P[..., 1] - 72) / 4, 0, 1)
        top = k[..., None] * top + (1 - k[..., None]) * s.plate[150:220, 20:300].mean((0, 1))
        col[on] = top[on]
        depth = np.where(on, t, depth)
        return col, depth, X, on

    def edge(s, v):
        d = np.array([0, (v - s.real.cy) / s.real.f, 1.]) @ s.real.R
        return (s.real.C + d * (s.zt - s.real.C[2]) / d[2])[0]

    def shadow(s, q, prims, blockq):
        """soft overhead-light shadow on a 1 cm table grid"""
        gx, gy = np.arange(.0, 1.3, .01), np.arange(-1., 1., .01)
        img = np.zeros((len(gx), len(gy)), np.float32)
        for p in prims:
            if p[0] != 'c':
                continue
            a, b, r = p[1], p[2], p[3]
            for u in np.linspace(0, 1, 6):
                c = a + u * (b - a)
                h = max(c[2] - s.zt, 0)
                if h > .4:
                    continue
                sg = .6 * r + .45 * h + .008
                Ln = max(np.linalg.norm(b - a) / 6, .5 * r)
                amp = .12 * min(1., r * Ln * 2 / (sg * sg * 2))
                img += amp * np.exp(-((gx - c[0]) ** 2) / (2 * sg * sg))[:, None] * np.exp(-((gy - c[1]) ** 2) / (2 * sg * sg))[None]
        m = np.zeros((len(gx) * 4, len(gy) * 4), np.uint8)
        L, W1, SL, W2 = s.block[:4]
        c, sn = np.cos(blockq[2]), np.sin(blockq[2])
        for a, b, e, d in ((-L / 2, L / 2, -W1 / 2, W1 / 2), (-W2 / 2, W2 / 2, 0, W1 / 2 + SL)):
            P = np.array([(a, e), (b, e), (b, d), (a, d)]) @ np.array([[c, sn], [-sn, c]]) + blockq[:2]
            cv2.fillConvexPoly(m, np.round(np.c_[(P[:, 1] + 1) * 400, P[:, 0] * 400]).astype(np.int32), 255)
        m = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 4.5)
        img = cv2.resize(img, (m.shape[1], m.shape[0])) * .8 + .35 * m
        return 1 - np.minimum(img, .55)

    def frame(s, cam, tip, blockq, only=None):
        col0, depth0, X, on = s.bg[id(cam)]
        prims = arm(tip)
        col, depth, seg = col0.copy(), depth0.copy(), np.zeros(depth0.shape, np.uint8)
        if only is None:
            sh = s.shadow(None, prims, blockq)
            k = cv2.remap(sh, ((X[..., 1] + 1) * 400).astype(np.float32), (X[..., 0] * 400).astype(np.float32), cv2.INTER_LINEAR, borderValue=1.)
            col[on] *= k[on][:, None]
        O = cam.C
        c, sn = np.cos(blockq[2]), np.sin(blockq[2])
        R = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1.]])
        L, W1, SL, W2, TH, z0 = s.block
        ctr = np.array([blockq[0], blockq[1], z0])
        items = [('b', ctr, np.array([-L / 2, -W1 / 2, 0]), np.array([L / 2, W1 / 2, TH])),
                 ('b', ctr, np.array([-W2 / 2, 0, 0]), np.array([W2 / 2, W1 / 2 + SL, TH]))] + prims
        if cam is s.novel:
            b = np.array(ARM['base'])
            items += [('c', np.array([b[0], b[1], -.75]), b, .062, .062, GREY, 1), ('c', b - [0, 0, .012], b + [0, 0, .012], .085, .085, SILVER, 1)]
        for p in items:
            # screen bounding box
            if p[0] == 'b':
                V = np.array([[x, y, z] for x in (p[2][0], p[3][0]) for y in (p[2][1], p[3][1]) for z in (0, TH)]) @ R.T + ctr
                pad = 1
                uv, zz = cam.project(V)
            else:
                V = np.array([p[1], p[2]]) if p[0] == 'c' else np.array([p[1], p[1]])
                uv, zz = cam.project(V)
                if zz.max() < .05:
                    continue
                pad = cam.f * p[3] * 1.5 / max(zz.min(), .1) + 2
            x0, y0 = np.floor((uv.min(0) - pad) * SS).astype(int)
            x1, y1 = np.ceil((uv.max(0) + pad) * SS).astype(int)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W * SS), min(y1, H * SS)
            if x1 <= x0 or y1 <= y0:
                continue
            sl = np.s_[y0:y1, x0:x1]
            D = cam.D[sl]
            if p[0] == 'b':
                t, N = hit_box(O, D, R, ctr, p[2], p[3])
                base, metal = np.array([38., 41., 163.]) * s.gain, 0
            elif p[0] == 'c':
                t, N = hit_cyl(O, D, p[1], p[2], p[3], p[4])
                base, metal = np.array(p[5], float), p[6]
            else:
                t, N = hit_ell(O, D, p[1], p[2], p[3], p[4])
                base, metal = np.array(p[5], float), 0
            m = t < depth[sl]
            if not m.any():
                continue
            N, d = N[m], D[m]
            d = d / np.linalg.norm(d, axis=1, keepdims=True)
            lam = np.maximum(N @ LIGHT, 0)
            if p[0] == 'b':
                sh = .60 + .42 * lam
                spec = 0
            else:
                face = np.maximum(-(N * d).sum(1), 0)
                sh = .42 + .42 * lam + .28 * face
                h = LIGHT - d
                h /= np.linalg.norm(h, axis=1, keepdims=True)
                spec = (70 if metal else 14) * np.maximum((N * h).sum(1), 0) ** (30 if metal else 20)
            c_ = col[sl]
            c_[m] = np.clip(base * sh[:, None] + np.reshape(spec, (-1, 1)), 0, 255)
            q = depth[sl]
            q[m] = t[m]
            seg[sl][m] = 1 if p[0] == 'b' else 2
        if only:
            return seg
        return cv2.resize(col, (W, H), interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8)


def silhouette(params, q):
    """full block mask from pose, calibrated camera"""
    c = params['camera']
    R = cv2.Rodrigues(np.array(c[:3]))[0]
    L, W1, SL, W2, TH, z0 = params['block']
    im = np.zeros((H * 4, W * 4), np.uint8)
    cs, sn = np.cos(q[2]), np.sin(q[2])
    for a, b, e, d in ((-L / 2, L / 2, -W1 / 2, W1 / 2), (-W2 / 2, W2 / 2, 0, W1 / 2 + SL)):
        C = np.array([(u, v) for u in (a, b) for v in (e, d)]) @ np.array([[cs, sn], [-sn, cs]]) + q[:2]
        Y = np.vstack([np.c_[C, np.full(4, z0)], np.c_[C, np.full(4, z0 + TH)]]) @ R.T + c[3:6]
        p = (Y[:, :2] / Y[:, 2:] * c[6] + c[7:9] + .5) * 4 - .5
        cv2.fillConvexPoly(im, np.round(cv2.convexHull(p.astype(np.float32)) * 256).astype(np.int32), 255, shift=8, lineType=cv2.LINE_AA)
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
