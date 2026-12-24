"""Start state: height map of the peas in the box, fitted to the first frame only.
Cues: (1) line where the peas meet the left and the far wall, (2) outline of the scoop's shadow on the peas
(light, scoop and camera are known, so every outline pixel fixes the height there), (3) smoothness and a slope limit."""
import numpy as np, cv2
from scipy.optimize import least_squares
from scene import *
NX, NY = 9, 6
GX = np.linspace(-0.126, 0.126, NX); GY = np.linspace(-0.084, 0.084, NY)
# usual shape of the heap (m), a weak prior where the first frame says little
PRIOR = np.array([[19, 22, 25, 27, 28, 29], [19, 22, 26, 28, 31, 33], [19, 23, 27, 30, 33, 37], [18, 24, 29, 33, 37, 41], [17, 25, 32, 37, 41, 45], [19, 28, 35, 41, 45, 49], [23, 31, 38, 44, 49, 53], [28, 35, 41, 47, 52, 56], [32, 38, 44, 50, 55, 59]]) * 1e-3
def height(H, q):
    a = np.clip((q[..., 0] - GX[0]) / (GX[1] - GX[0]), 0, NX - 1.0001); b = np.clip((q[..., 1] - GY[0]) / (GY[1] - GY[0]), 0, NY - 1.0001); i = a.astype(int); j = b.astype(int); u = a - i; v = b - j
    return (1 - u) * (1 - v) * H[i, j] + u * (1 - v) * H[i + 1, j] + (1 - u) * v * H[i, j + 1] + u * v * H[i + 1, j + 1]
def rays(uv): uv = np.asarray(uv, float); return np.stack([(uv[..., 0] - CX) / F, (uv[..., 1] - CY) / F, np.ones(uv.shape[:-1])], -1) @ RC
def wallpt(uv, side):
    d = rays(uv); c, s = np.cos(BOX['yaw']), np.sin(BOX['yaw']); ex = np.array([c, s, 0]); ey = np.array([-s, c, 0]); O = np.array([BOX['cx'], BOX['cy'], BOX['zr']])
    n, h = {'L': (-ey, BOX['ay']), 'F': (-ex, BOX['ax'])}[side]; nn = n + np.array([0, 0, -BOX['tp']]); t = ((O + n * h - C0) @ nn) / (d @ nn); return C0 + d * t[..., None]
def cues(img, mask, W):
    sm = cv2.GaussianBlur(img, (0, 0), 1.2); lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(float); b = lab[..., 2]; uvS, _ = project(W)
    hull = cv2.convexHull(uvS.astype(np.float32)); sc = np.zeros(img.shape[:2], np.uint8); cv2.fillConvexPoly(sc, hull.astype(np.int32), 1); sc = cv2.dilate(sc, np.ones((9, 9), np.uint8)) > 0
    thr = (np.median(b[180:210, 40:100]) + np.median(b[135:145, 2:8])) / 2; L = []; Fa = []
    for y in range(120, 206, 4):
        k = [q for q in range(0, 100) if (b[y, q:q + 5] > thr).all()]
        if k and k[0] > 1 and not sc[y, max(0, k[0] - 6):k[0] + 3].any(): L.append((k[0], y))
    for x in range(118, 158, 3):
        base = np.median(b[60:70, x]); k = [q for q in range(70, 95) if (b[q:q + 4, x] > base + 7).all()]
        if k and k[0] > 71 and not sc[k[0] - 4:k[0] + 3, x].any(): Fa.append((x, k[0]))
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.8); m = (mask > 0) & ~sc; m = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    v = np.clip(g[m], 0, 255).astype(np.uint8); t, _ = cv2.threshold(v.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU); lo, hi = np.median(v[v <= t]), np.median(v[v > t])
    dark = np.clip((hi - g) / (hi - lo + 1e-6), 0, 1); return L, Fa, dark, m, (float(lo), float(hi))
def hull2d(p):
    h = cv2.convexHull(p.astype(np.float32))[:, 0].astype(float); a = h; e = np.roll(h, -1, 0) - h; n = np.stack([e[:, 1], -e[:, 0]], 1); n /= np.linalg.norm(n, axis=1)[:, None]; s = np.sign(((h.mean(0) - a) * n).sum(1)); n *= s[:, None]; return a, n
# the tip is rounded: two points instead of one for the shadow outline
SHAPE = np.array([SCOOP[0], SCOOP[1], SCOOP[2], SCOOP[4], SCOOP[3] + [-0.005, 0.0055, 0], SCOOP[3] + [-0.005, -0.0055, 0], SCOOP[3] + [-0.0005, 0.002, 0], SCOOP[3] + [-0.0005, -0.002, 0]])
def fit_surface(img, mask, J0, step=3, debug=False, ws=0.014, wp=0.8, prior=PRIOR, wprior=0.25):
    R, p = fk(J0); W = SHAPE @ R.T + p; L, Fa, dark, m, lv = cues(img, mask, W)
    ys, xs = np.nonzero(m); k = (ys % step == 0) & (xs % step == 0); uv = np.stack([xs[k], ys[k]], 1); D = dark[ys[k], xs[k]]; d = rays(uv)
    lp = lambda X: LIGHT[:2] + (X[..., :2] - LIGHT[:2]) * ((0.05 - LIGHT[2]) / (X[..., 2] - LIGHT[2]))[..., None]  # central projection from the light
    a, n = hull2d(lp(W) * 1000)
    PL = wallpt(np.array(L), 'L') if L else np.zeros((0, 3)); PF = wallpt(np.array(Fa), 'F') if Fa else np.zeros((0, 3)); qL = cup_local(BOX, PL); qF = cup_local(BOX, PF)
    c, s = np.cos(BOX['yaw']), np.sin(BOX['yaw']); hx, hy = GX[1] - GX[0], GY[1] - GY[0]; H0 = np.full((NX, NY), np.median(np.r_[PL[:, 2], PF[:, 2], 0.025]) + 0.005)
    def res(h, full=False):
        H = h.reshape(NX, NY) * 0.01; z = np.full(len(d), H.mean())
        for _ in range(5): X = C0 + d * ((z - C0[2]) / d[:, 2])[:, None]; z = 0.35 * z + 0.65 * height(H, cup_local(BOX, X))
        X = C0 + d * ((z - C0[2]) / d[:, 2])[:, None]; q = lp(X) * 1000; sd = np.min(((q[:, None] - a[None]) * n[None]).sum(-1), 1); pr = 1 / (1 + np.exp(-np.clip(sd / 2.0, -30, 30)))
        if full: return pr, uv
        gx = np.diff(H, axis=0) / hx; gy = np.diff(H, axis=1) / hy; sl = lambda g: np.maximum(np.abs(g) - 0.55, 0).ravel() * 12
        sm = [np.diff(H, 2, axis=0).ravel() / ws, np.diff(H, 2, axis=1).ravel() / ws, (np.diff(np.diff(H, axis=0), axis=1)).ravel() / ws]
        return np.concatenate([(pr - D) * wp, (height(H, qL) - PL[:, 2]) / 0.004 * 0.5, (height(H, qF) - PF[:, 2]) / 0.004 * 0.5, *sm, sl(gx), sl(gy), *([(H - H.mean() - prior + prior.mean()).ravel() / 0.01 * wprior] if prior is not None else []), np.maximum(H - 0.066, 0).ravel() / 0.002, (H[:, -1] - H[:, -2]) / 0.02, (H[-1] - H[-2]) / 0.02])
    r = least_squares(res, (H0 * 100).ravel(), max_nfev=25, diff_step=1e-3); agree = np.mean((res(r.x, True)[0] > 0.5) == (D > 0.5)) if len(D) else 1.0
    if agree < 0.85: wp, wprior = 0.0, 1.0; r = least_squares(res, (H0 * 100).ravel(), max_nfev=25, diff_step=1e-3)  # the logged pose is not the one in the picture: do not use the shadow
    H = r.x.reshape(NX, NY) * 0.01; print('heap fit: shadow agreement %.3f, height %.0f..%.0f mm' % (agree, H.min() * 1000, H.max() * 1000), flush=True)
    if debug: return H, dict(cost=r.cost, L=L, F=Fa, zL=PL, zF=PF, pr=res(r.x, True), dark=dark, lv=lv, D=D)
    return H

def red_mask(img):
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1.0), cv2.COLOR_BGR2HSV); h, s, v = [hsv[..., k].astype(int) for k in range(3)]
    m = (((h < 9) | (h > 168)) & (s > 135) & (v > 45)).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n, l, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2: return m > 0
    m = (l == 1 + np.argmax(st[1:, 4])).astype(np.uint8); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); o = np.zeros_like(m); cv2.drawContours(o, cs, -1, 1, -1); return o > 0
def fit_tray(img):
    """tray pose (x, y, yaw) from its red outline in the first frame"""
    from view import View, tray_mesh
    from scipy.optimize import minimize
    m = red_mask(img); v = View(640, 480, False).cam(F, CX, CY, RC, C0); ys, xs = np.nonzero(m); t0 = dict(TRAY)
    if len(ys) < 5000 or len(ys) > 40000: return t0
    dm = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) + cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
    def cost(q):
        t = dict(t0, cx=t0['cx'] + q[0] * .01, cy=t0['cy'] + q[1] * .01, yaw=t0['yaw'] + q[2] * .05); s = v.clear().tris(tray_mesh(t)).ids() >= 0; e = s != m; return np.minimum(dm[e], 6).sum() / 1000 + 0.02 * q[2] ** 2
    a = unproject(np.array([xs.mean(), ys.mean()]), 0.0); s = v.clear().tris(tray_mesh(t0)).ids() >= 0; yy, xx = np.nonzero(s); b = unproject(np.array([xx.mean(), yy.mean()]), 0.0); q0 = np.r_[(a - b)[:2] * 100, 0]
    best = min((minimize(cost, q0 + [0, 0, w], method='Nelder-Mead', options=dict(initial_simplex=q0 + [0, 0, w] + np.array([[0, 0, 0], [.4, 0, 0], [0, .4, 0], [0, 0, .8]]), maxfev=90, xatol=.01, fatol=1e-3)) for w in (0,)), key=lambda r: r.fun)
    q = best.x; return dict(t0, cx=t0['cx'] + q[0] * .01, cy=t0['cy'] + q[1] * .01, yaw=t0['yaw'] + q[2] * .05, cost=float(best.fun))
