"""Rendering of the simulated scene: recorded-camera view (camera.mp4) and a novel view (novel.mp4).
Pure numpy/OpenCV painter's-algorithm renderer (no OpenGL needed)."""
import numpy as np, cv2, os
from camera import Camera, SHAPE, t_outline, body_to_world

# ------------------------------------------------------------------ background from the first frame
def clean_background(img, maskT):
    """first frame (RGB) with the block and most of the robot removed (table filled from a smooth colour model)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(int); H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(int)
    tab = ((g > 120) & (S < 45)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(tab)
    if n < 2:
        return img.copy(), np.zeros(img.shape[:2], bool)
    i = 1 + np.argmax(st[1:, 4]); tab = (lab == i).astype(np.uint8)
    cs, _ = cv2.findContours(tab, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = np.zeros_like(tab); cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cs))], 1)
    hull = cv2.erode(hull, np.ones((3, 3), np.uint8)) > 0
    vv, uu = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    A = np.stack([np.ones_like(uu), uu, vv, uu * uu, uu * vv, vv * vv], -1).reshape(-1, 6).astype(float) \
        / np.array([1, 320, 240, 320 ** 2, 320 * 240, 240 ** 2])
    X = img.reshape(-1, 3).astype(float); sel = (hull & (tab > 0)).ravel()
    for _ in range(3):
        coef, _, _, _ = np.linalg.lstsq(A[sel], X[sel], rcond=None)
        model = A @ coef; dev = np.abs(X - model).max(1)
        sel = hull.ravel() & (dev < 12)
    model = model.reshape(img.shape); dev = dev.reshape(img.shape[:2])
    non = cv2.morphologyEx((hull & (dev > 22)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(non)
    rob = np.zeros(img.shape[:2], np.uint8)
    for i in range(1, n):
        if st[i, 4] >= 40: rob[lab == i] = 1
    Tm = cv2.dilate(maskT.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    blueish = (H >= 85) & (H <= 125) & (S > 25) & (V > 60) & ~hull
    above = cv2.morphologyEx(blueish.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(above)
    for i in range(1, n):
        if st[i, 4] >= 40: rob[lab == i] = 1
    rob = cv2.dilate(rob, np.ones((5, 5), np.uint8)) > 0
    fill = hull & (rob | Tm)
    # table: smooth model + inpainted residual (no seams)
    res = np.clip(img.astype(float) - model + 128, 0, 255).astype(np.uint8)
    res = cv2.inpaint(res, fill.astype(np.uint8), 9, cv2.INPAINT_TELEA).astype(float) - 128
    out = img.copy()
    out[fill] = np.clip(model[fill] + res[fill], 0, 255).astype(np.uint8)
    out = cv2.inpaint(out, (rob & ~hull).astype(np.uint8), 7, cv2.INPAINT_TELEA)
    return out, rob


def block_colours(img, maskT):
    px = img[maskT].astype(float)
    if len(px) < 10:
        return np.array([200, 40, 35.]), np.array([150, 25, 25.])
    lum = px.mean(1); hi = px[lum >= np.median(lum)]; lo = px[lum < np.median(lum)]
    return np.median(hi, 0), np.median(lo, 0)


# ------------------------------------------------------------------ primitives
class Painter:
    def __init__(self, cam, ss=2):
        self.cam = cam; self.items = []; self.ss = ss

    def poly(self, X, colour, edge=None):
        """planar polygon in 3D (n,3)."""
        self.items.append((self.cam.depth(X).mean(), 'poly', X, np.asarray(colour, float), edge))

    def cyl(self, p0, p1, r, colour, depth_bias=0.0):
        p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
        d = self.cam.depth(np.vstack([p0, p1])).mean() + depth_bias
        self.items.append((d, 'cyl', (p0, p1, r), np.asarray(colour, float), None))

    def sphere(self, c, r, colour):
        self.items.append((self.cam.depth(c)[0] - r, 'sph', (np.asarray(c, float), r), np.asarray(colour, float), None))

    def draw(self, img):
        ss = self.ss; cam = self.cam
        big = cv2.resize(img, (img.shape[1] * ss, img.shape[0] * ss), interpolation=cv2.INTER_LINEAR)
        for d, kind, geo, col, edge in sorted(self.items, key=lambda it: -it[0]):
            if kind == 'poly':
                if (cam.depth(geo) <= 0.01).any(): continue
                P = np.round(cam.project(geo) * ss).astype(np.int32)
                cv2.fillPoly(big, [P], tuple(float(c) for c in col), lineType=cv2.LINE_AA)
                if edge is not None:
                    cv2.polylines(big, [P], True, tuple(float(c) for c in edge), 1, lineType=cv2.LINE_AA)
            elif kind == 'cyl':
                p0, p1, r = geo
                if (cam.depth(np.vstack([p0, p1])) <= 0.01).any(): continue
                a, b = cam.project(np.vstack([p0, p1])) * ss
                za, zb = cam.depth(np.vstack([p0, p1]))
                ra = cam.K[0, 0] * r / za * ss; rb = cam.K[0, 0] * r / zb * ss
                ax = b - a; L = np.linalg.norm(ax)
                nrm = np.array([-ax[1], ax[0]]) / L if L > 1e-6 else np.array([1.0, 0.0])
                quad = np.array([a + nrm * ra, b + nrm * rb, b - nrm * rb, a - nrm * ra])
                dark = col * 0.55
                cv2.ellipse(big, tuple(np.round(a).astype(int)), (max(1, int(ra)), max(1, int(ra * 0.5))), 0, 0, 360,
                            tuple(float(c) for c in dark), -1, cv2.LINE_AA)
                cv2.fillPoly(big, [np.round(quad).astype(np.int32)], tuple(float(c) for c in col * 0.8), cv2.LINE_AA)
                hl = np.array([a + nrm * ra * 0.45, b + nrm * rb * 0.45, b - nrm * rb * 0.05, a - nrm * ra * 0.05])
                cv2.fillPoly(big, [np.round(hl).astype(np.int32)], tuple(float(c) for c in np.minimum(col * 1.1 + 10, 255)), cv2.LINE_AA)
                cv2.ellipse(big, tuple(np.round(b).astype(int)), (max(1, int(rb)), max(1, int(rb * 0.5))), 0, 0, 360,
                            tuple(float(c) for c in np.minimum(col * 1.15 + 10, 255)), -1, cv2.LINE_AA)
            elif kind == 'sph':
                c, r = geo
                if cam.depth(c)[0] <= 0.01: continue
                p = cam.project(c)[0] * ss; rr = cam.K[0, 0] * r / cam.depth(c)[0] * ss
                cv2.circle(big, tuple(np.round(p).astype(int)), max(1, int(rr)), tuple(float(x) for x in col * 0.8), -1, cv2.LINE_AA)
                cv2.circle(big, tuple(np.round(p - rr * 0.25).astype(int)), max(1, int(rr * 0.6)),
                           tuple(float(x) for x in np.minimum(col * 1.1 + 10, 255)), -1, cv2.LINE_AA)
        return cv2.resize(big, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)


LIGHT = np.array([0.3, -0.4, 1.0]); LIGHT /= np.linalg.norm(LIGHT)


def add_block(P, pose, top_col, side_col, shape=SHAPE, cam=None):
    h = shape[4]
    O = body_to_world(t_outline(shape), pose)
    n = len(O); C = cam.center()
    for i in range(n):
        a, b = O[i], O[(i + 1) % n]
        e = b - a; nrm = np.array([e[1], -e[0]]); nrm /= np.linalg.norm(nrm)   # outward for CCW outline
        mid = np.r_[(a + b) / 2, h / 2]
        if np.dot(np.r_[nrm, 0], C - mid) <= 0: continue
        shade = 0.75 + 0.25 * max(0.0, float(np.dot(np.r_[nrm, 0.0], LIGHT)))
        X = np.array([[a[0], a[1], 0], [b[0], b[1], 0], [b[0], b[1], h], [a[0], a[1], h]])
        P.poly(X, np.clip(side_col * shade, 0, 255))
    top = np.c_[O, np.full(n, h)]
    P.items.append((P.cam.depth(top).mean() - 0.02, 'poly', top, np.asarray(top_col, float), None))


def arm_points(tip):
    """stylised UR5-like arm (base at the robot origin) reaching the stick, from planar IK."""
    x, y = tip
    z_tip = 0.004; z_grip = 0.17; z_flange = 0.25; z_wrist = z_flange + 0.09
    sh = np.array([0.0, 0.0, 0.10])
    wr = np.array([x, y, z_wrist])
    a2, a3 = 0.425, 0.392
    v = wr - sh; D = np.linalg.norm(v)
    D2 = min(D, a2 + a3 - 1e-3)
    hor = np.array([v[0], v[1], 0.0]); hn = np.linalg.norm(hor[:2])
    hdir = hor / hn if hn > 1e-6 else np.array([1.0, 0, 0])
    phi = np.arctan2(v[2], hn)
    cosb = np.clip((a2 ** 2 + D2 ** 2 - a3 ** 2) / (2 * a2 * D2), -1, 1)
    beta = np.arccos(cosb)
    el = sh + a2 * (np.cos(phi + beta) * hdir + np.array([0, 0, np.sin(phi + beta)]))
    return dict(base=np.array([0, 0, 0.0]), sh=sh, el=el, wr=wr, flange=np.array([x, y, z_flange]),
                grip=np.array([x, y, z_grip]), tip=np.array([x, y, z_tip]), hdir=hdir)


GREY = np.array([150, 150, 155.]); BLUE = np.array([140, 185, 205.]); DARK = np.array([55, 62, 75.])


def add_robot(P, tip, stick_r):
    a = arm_points(tip)
    side = np.cross(a['hdir'], [0, 0, 1.0]) * 0.12
    P.cyl(a['base'] + [0, 0, -0.02], a['sh'], 0.06, GREY)
    P.sphere(a['sh'] + side * 0.6, 0.06, BLUE)
    P.cyl(a['sh'] + side, a['el'] + side, 0.045, GREY)
    P.sphere(a['el'] + side * 0.6, 0.05, BLUE)
    P.cyl(a['el'], a['wr'], 0.035, GREY)
    P.sphere(a['wr'], 0.045, BLUE)
    P.cyl(a['wr'], a['flange'], 0.04, GREY)
    P.cyl(a['flange'], a['grip'], 0.035, np.array([70, 70, 75.]))
    P.cyl(a['grip'], a['tip'], stick_r, DARK, depth_bias=0.0)


def add_shadow(P, pose, shape=SHAPE, tip=None, r=0.012):
    O = body_to_world(t_outline(shape), pose)
    sh = O + 0.012 * np.array([-LIGHT[0], -LIGHT[1]]) / LIGHT[2] * 2
    P.items.append((P.cam.depth(np.c_[sh, np.zeros(len(sh))]).mean() + 0.5, 'poly', np.c_[sh, np.zeros(len(sh))],
                    np.array([150, 150, 155.]), None))


# ------------------------------------------------------------------ videos
def _writer(path):
    import imageio.v2 as iio
    return iio.get_writer(path, fps=10, codec='libx264', quality=8, macro_block_size=8, pixelformat='yuv420p')


def novel_background(cam):
    img = np.zeros((cam.H, cam.W, 3), np.uint8)
    for v in range(cam.H):
        img[v] = (np.array([70, 72, 80]) + (np.array([140, 140, 145]) - [70, 72, 80]) * v / cam.H).astype(np.uint8)
    P = Painter(cam)
    x0, x1, y0, y1 = 0.27, 0.83, -0.52, 0.52
    top = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]])
    P.items.append((10.0, 'poly', top, np.array([222, 222, 226.]), np.array([120, 120, 125.])))
    front = np.array([[x1, y0, 0], [x1, y1, 0], [x1, y1, -0.03], [x1, y0, -0.03]])
    P.items.append((9.0, 'poly', front, np.array([170, 170, 175.]), None))
    left = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y0, -0.03], [x0, y0, -0.03]])
    P.items.append((9.0, 'poly', left, np.array([160, 160, 165.]), None))
    P.cyl([0, 0, -0.75], [0, 0, -0.02], 0.055, np.array([45, 45, 50.]), depth_bias=60)   # robot pedestal
    for (lx, ly) in ((x0 + 0.03, y0 + 0.03), (x1 - 0.03, y0 + 0.03), (x1 - 0.03, y1 - 0.03)):
        P.cyl([lx, ly, -0.03], [lx, ly, -0.7], 0.02, np.array([90, 90, 95.]), depth_bias=50)
    # grid lines (10 cm) to show motion
    img = P.draw(img)
    for gx in np.arange(0.3, 0.83, 0.1):
        a, b = cam.project(np.array([[gx, y0, 0], [gx, y1, 0]]))
        cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), (205, 205, 210), 1, cv2.LINE_AA)
    for gy in np.arange(-0.5, 0.52, 0.1):
        a, b = cam.project(np.array([[x0, gy, 0], [x1, gy, 0]]))
        cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), (205, 205, 210), 1, cv2.LINE_AA)
    return img


def render_videos(OUT, first, maskT, cam, poses, tips, t, P):
    bg, _ = clean_background(first, maskT)
    top_col, side_col = block_colours(first, maskT)
    ncam = Camera.look_at(eye=[1.0, -0.62, 0.55], target=[0.5, 0.02, 0.05], f=250)
    nbg = novel_background(ncam)
    w1 = _writer(os.path.join(OUT, 'camera.mp4')); w2 = _writer(os.path.join(OUT, 'novel.mp4'))
    for i in range(len(poses)):
        Pa = Painter(cam)
        add_block(Pa, poses[i], top_col, side_col, cam=cam)
        add_robot(Pa, tips[i], P['r'])
        w1.append_data(Pa.draw(bg))
        Pb = Painter(ncam)
        add_shadow(Pb, poses[i])
        add_block(Pb, poses[i], top_col, side_col, cam=ncam)
        add_robot(Pb, tips[i], P['r'])
        fr = Pb.draw(nbg)
        cv2.putText(fr, 'novel view  t=%.1fs' % t[i], (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        w2.append_data(fr)
    w1.close(); w2.close()
