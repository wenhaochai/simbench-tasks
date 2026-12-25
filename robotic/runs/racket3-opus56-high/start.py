"""Start state from the first frame: ball centre from its mask, racket pose (x, y, yaw) from the nine screw holes and the rim."""
import numpy as np, cv2
from scipy.optimize import least_squares, minimize
from model import project, pixel_rays, HOLES, ARMS, CAL, CAM_T, CAM_R, CAM_F, P


def ball_xy(mask, p=P):
    """fit the outline of a sphere lying on the table"""
    c, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    h = max(c, key=len)[:, 0].astype(float); D = pixel_rays(h); r = p['ball_r']; z = p['table_z'] + r
    yy, xx = np.nonzero(mask > 0); d = pixel_rays([xx.mean(), yy.mean()]); x0 = (CAM_T + d * (z - CAM_T[2]) / d[2])[:2]

    def f(q):
        v = np.array([q[0], q[1], z]) - CAM_T; L = np.linalg.norm(v)
        return (np.arccos(np.clip(D @ v / L, -1, 1)) - np.arcsin(r / L)) * CAM_F - .5
    return least_squares(f, x0, loss='soft_l1', f_scale=.7).x


def racket_pose(img, p=P):
    up = 2
    g = cv2.resize(img, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    v = cv2.GaussianBlur(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    bh = np.clip(cv2.morphologyEx(v, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(2, (17, 17))).astype(np.float32), 0, 60)
    yy, xx = np.mgrid[-14:15, -14:15]; an = ((np.hypot(xx, yy) > 7.5) & (np.hypot(xx, yy) < 14)).astype(np.uint8)
    bh = np.clip(bh - .8 * cv2.dilate(bh, an), 0, 40)          # isolated dark spots only: the holes of the net have neighbours
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1), cv2.COLOR_BGR2HSV).astype(float)
    blue = ((hsv[..., 0] > 95) & (hsv[..., 0] < 115) & (hsv[..., 1] > 50) & (hsv[..., 2] > 70)).astype(np.float32)
    blue = cv2.GaussianBlur(blue, (0, 0), 2)
    h = CAL['h_hole']; a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring = np.c_[np.cos(a), np.sin(a)] * p['rim_R']; arm = np.vstack([A[i] + (A[i + 1] - A[i]) * t for A in ARMS for i in range(len(A) - 1) for t in (0, .33, .67)])

    def px(q, X):
        c, s = np.cos(q[2]), np.sin(q[2]); W = X @ np.array([[c, s], [-s, c]]) + q[:2]
        return project(np.c_[W, np.full(len(W), h)])[0].astype(np.float32)

    def samp(im, uv):
        return cv2.remap(im, uv[:, None, 0], uv[:, None, 1], cv2.INTER_LINEAR, borderValue=0)[:, 0]
    bhs = cv2.GaussianBlur(bh, (0, 0), 3) * 2.5

    def score(q, sm):
        u = px(q, HOLES); s = np.clip(samp(sm, u * up + (up - 1) / 2), 0, 30)
        return s.sum() / 9 + 12 * samp(blue, px(q, ring)).mean() + 12 * samp(blue, px(q, arm)).mean() - 2 * ((q[2] + 1.5) / .3) ** 2
    best = []
    for x in np.arange(.56, .78, .008):
        for y in np.arange(.06, .26, .008):
            for w in np.radians(np.arange(-35, 36, 3.)) - np.pi / 2:
                q = (x, y, w); u = samp(blue, px(q, ring[::3])).mean()
                if u > .25: best.append((score(q, bhs), q))
    if not best:
        return np.array([.665, .165, -1.5])
    best.sort(key=lambda b: -b[0]); fin = []; seeds = []
    for _, q in best:
        if all(abs(q[0] - s[0]) + abs(q[1] - s[1]) > .014 or abs(q[2] - s[2]) > .13 for s in seeds): seeds.append(q)
        if len(seeds) == 16: break
    for q in seeds:
        r = minimize(lambda z: -score(z, bhs), q, method='Nelder-Mead', options=dict(initial_simplex=np.array(q) + np.vstack([np.zeros(3), np.diag([.005, .005, .04])]), maxiter=120))
        r = minimize(lambda z: -score(z, bh), r.x, method='Nelder-Mead', options=dict(initial_simplex=r.x + np.vstack([np.zeros(3), np.diag([.002, .002, .015])]), maxiter=120))
        fin.append((r.fun, r.x))
    q = min(fin, key=lambda b: b[0])[1]
    # refine on the located hole centres
    for _ in range(4):
        u = px(q, HOLES) * up + (up - 1) / 2; T = []; I = []
        for k, (x, y) in enumerate(u):
            x0, y0 = int(round(x)), int(round(y))
            if x0 < 12 or y0 < 12 or x0 > bh.shape[1] - 13 or y0 > bh.shape[0] - 13: continue
            w = bh[y0 - 8:y0 + 9, x0 - 8:x0 + 9]; w = np.clip(w - .35 * w.max(), 0, None) if w.max() > 6 else None
            if w is None: continue
            yy, xx = np.mgrid[-8:9, -8:9]; T.append([((w * xx).sum() / w.sum() + x0 - (up - 1) / 2) / up, ((w * yy).sum() / w.sum() + y0 - (up - 1) / 2) / up]); I.append(k)
        if len(I) < 4: break
        q = least_squares(lambda z: (px(z, HOLES[I]) - np.array(T)).ravel(), q, loss='soft_l1', f_scale=.5, x_scale=[.01, .01, .05], diff_step=1e-3).x
    return q


def start_state(img, mask, p=P):
    return ball_xy(mask, p), racket_pose(img, p)
