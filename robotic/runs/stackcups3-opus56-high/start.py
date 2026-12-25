"""start state: positions of the three standing cups from the first mask"""
import numpy as np, cv2
from scipy.optimize import least_squares
import scene as S
TH = np.linspace(0, 2*np.pi, 64, endpoint=False); CI = np.c_[np.cos(TH), np.sin(TH)]
Rl, Rw, Rt, H, hl = S.CUP
OUT = np.vstack([np.c_[Rl*CI, 0*TH+.001], np.c_[Rl*CI, 0*TH+.0025], np.c_[Rw*CI, 0*TH+.0035], np.c_[Rt*CI, 0*TH+H]])
fz = lambda x, y: S.FLOOR[0]+S.FLOOR[1]*x+S.FLOOR[2]*y
def hulls(x, y):
    u, _ = S.CAM.project(OUT+[x, y, fz(x, y)]); u = u.astype(np.float32); return [cv2.convexHull(q.reshape(-1, 1, 2))[:, 0].astype(float) for q in (u[:128], u[128:])]
def resample(h, n):
    h = np.vstack([h, h[:1]]); s = np.r_[0, np.cumsum(np.hypot(*np.diff(h, axis=0).T))]; t = np.linspace(0, s[-1], n, endpoint=False); return np.c_[np.interp(t, s, h[:, 0]), np.interp(t, s, h[:, 1])]
def inside(q, h):
    e = np.roll(h, -1, 0)-h; L = np.hypot(*e.T); k = L > 1e-6; h, e, L = h[k], e[k], L[k]; n = np.c_[e[:, 1], -e[:, 0]]/L[:, None]
    if (h.mean(0)-h[0])@n[0] > 0: n = -n
    return -((q[:, None]-h[None])*n[None]).sum(2).max(1)
def sdf(m):
    m = m.astype(np.uint8); return (cv2.distanceTransform(1-m, cv2.DIST_L2, 5)-cv2.distanceTransform(m, cv2.DIST_L2, 5)+np.where(m > 0, .5, -.5)).astype(np.float32)
def samp(I, q): return cv2.remap(I, q[:, 0].astype(np.float32).reshape(-1, 1), q[:, 1].astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
def draw(xy, sc=1.):
    m = np.zeros((int(480*sc), int(640*sc)), np.uint8)
    for x, y in np.reshape(xy, (-1, 2)):
        for h in hulls(x, y): cv2.fillConvexPoly(m, np.round(h*sc).astype(np.int32), 1)
    return m > 0
def fit(mask):
    mask = mask > 127 if mask.dtype != bool else mask; sm = mask[::4, ::4]; D = sdf(mask)
    ys, xs = np.nonzero(mask); r = S.CAM.rays(np.c_[xs, ys]); P = S.CAM.C+r*((S.FLOOR[0]-S.CAM.C[2])/r[:, 2:]); lo, hi = P[:, :2].min(0)-.02, P[:, :2].max(0)+.02
    A0 = []
    for x in np.arange(lo[0], hi[0], .006):
        for y in np.arange(lo[1], hi[1], .006):
            m = draw([x, y], .25)
            if m.sum() > 50 and (m & sm).sum() > .6*m.sum(): A0.append((x, y, m, (m & sm).sum()/m.sum()))
    best = []; ms = sm.ravel()
    for thr, dmin in ((.93, .080), (.88, .074), (.80, .068), (.60, .050)): # loosen until three cups fit
        C = [c for c in A0 if c[3] > thr]
        while len(C) > 260: C = C[::2]
        if len(C) < 3: continue
        XY = np.array([c[:2] for c in C]); M = np.array([c[2].ravel() for c in C]).astype(np.float32); A = M.sum(1); Mm = M@ms; I2 = M@M.T; dist = np.linalg.norm(XY[:, None]-XY[None], axis=2)
        for i in range(len(C)):
            J = np.nonzero((np.arange(len(C)) > i) & (dist[i] > dmin))[0]
            if len(J) < 2: continue
            R1 = M[J]*(1-M[i]); O = R1@R1.T; O1 = (R1*ms)@R1.T; a1 = R1.sum(1); h1 = R1@ms # inclusion-exclusion on what cup i leaves free
            un = A[i]+a1[:, None]+a1[None]-O; hit = Mm[i]+h1[:, None]+h1[None]-O1; iou = hit/(un+ms.sum()-hit); iou[dist[np.ix_(J, J)] < dmin] = -1
            for q in np.argsort(iou, axis=None)[-3:]:
                j, k = np.unravel_index(q, iou.shape)
                if iou[j, k] > 0: best.append((iou[j, k], i, J[j], J[k], XY[[i, J[j], J[k]]]))
        if best and max(b[0] for b in best) > .9: break
    if not best: # odd mask: three centres by clustering the pixels on the table
        p = P[:, :2].astype(np.float32); cv2.setRNGSeed(0); c = cv2.kmeans(p, 3, None, (3, 50, 1e-5), 5, cv2.KMEANS_PP_CENTERS)[2]; best.append((0., 0, 0, 0, c.astype(float)))
    best.sort(key=lambda b: -b[0]); done = []; res = []
    for b in best:
        q = b[4]
        if any(np.abs(q-d).max() < .02 for d in done): continue
        done.append(q); res.append(refine(q, D, mask))
        if len(done) >= 3: break
    res.sort(key=lambda r: -r[1]); return res[0]
def refine(xy, D, mask):
    def f(v):
        hs = [hulls(*q) for q in v.reshape(3, 2)]; e = []
        for j in range(3):
            for a in range(2):
                q = resample(hs[j][a], 60); w = np.ones(60)
                for jj in range(3):
                    for aa in range(2):
                        if (jj, aa) != (j, a): w *= np.clip(1-inside(q, hs[jj][aa]), 0, 1)
                e.append(np.clip(samp(D, q), -15, 15)*w)
        return np.concatenate(e)
    h = 2e-5; jac = lambda v: np.array([(f(v+d)-f(v-d))/(2*h) for d in np.eye(6)*h]).T
    s = least_squares(f, np.ravel(xy), jac=jac, loss='soft_l1', x_scale=.01, max_nfev=30); m = draw(s.x); return s.x.reshape(3, 2), (m & mask).sum()/(m | mask).sum()
