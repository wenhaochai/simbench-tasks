"""Start state of the block (x, y, yaw on the table) from the first frame: analysis by synthesis of a hexagonal prism and its reflection."""
import numpy as np, cv2
from scipy.optimize import least_squares
from camera import RECORDED
from physics import H, hex_vertices

FACES = [list(range(6, 12))] + [[i, (i+1) % 6, (i+1) % 6+6, i+6] for i in range(6)]
Y_BIAS = -0.0015                 # the fit sits 0.35 px too high on the dev videos (contact shadow under the block)
SS = 6

def _cover(poly, win):
    x0, y0, w, h = win; im = np.zeros((h*SS, w*SS), np.float32); q = (np.asarray(poly)-[x0, y0]+0.5)*SS-0.5
    cv2.fillPoly(im, [np.round(q*256).astype(np.int32)], 1.0, cv2.LINE_8, 8); return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)

def _layers(pose, win, cam):
    x, y, yaw = pose; c, s = np.cos(yaw), np.sin(yaw); V = hex_vertices() @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])+[x, y, H/2]; uv = cam.project(V); C = cam.pos; L = []; tot = 0
    for f in FACES:
        P = V[f]
        if np.cross(P[1]-P[0], P[2]-P[0]) @ (C-P[0]) > 0: k = _cover(uv[f], win); L.append(cv2.GaussianBlur(k, (0, 0), 0.8)); tot = tot+k
    M = V.copy(); M[:, 2] *= -1; r = _cover(cv2.convexHull(cam.project(M).astype(np.float32))[:, 0], win)*(1-np.clip(tot, 0, 1)); r = cv2.GaussianBlur(r, (0, 0), 1.2)
    h, w = win[3], win[2]; yy, xx = np.mgrid[0:h, 0:w]; base = cam.project(np.array([[x, y, 0.]]))[0]
    return L+[r, r*np.clip((yy+win[1]-base[1])/20., 0, 3), np.ones((h, w)), xx/w-.5, yy/h-.5]

def _blob(first, mask):
    """x, y, w, h of the red or orange patch under the mask: the whole block with its lit top, without the reflection (None: not found)"""
    b = first.astype(int); warm = (b[..., 2] > 150) & (b[..., 2]-b[..., 0] > 80); n, l, s, _ = cv2.connectedComponentsWithStats(warm.astype(np.uint8), connectivity=4)
    hit = np.bincount(l[mask > 127], minlength=n)[1:]
    if not hit.any(): return None
    x, y, w, h = s[1+np.argmax(hit), :4]; return (x, y, w, h) if 11 <= w <= 30 and 15 <= h <= 42 else None

def _guess(box, cam):
    """block position whose outline has the same centre as the patch"""
    c = np.array([box[0]+(box[2]-1)/2, box[1]+(box[3]-1)/2]); aim = c.copy()
    for _ in range(5):
        g = cam.ray_plane([aim], 2, H/2)[0, :2]; uv = cam.project(hex_vertices()+[g[0], g[1], H/2]); aim = aim+c-(uv.min(0)+uv.max(0))/2
    return g

def fit_start(first, mask, cam=RECORDED):
    """first: BGR image, mask: 0/255 mask of the block.  Returns (x, y, yaw)."""
    ys, xs = np.nonzero(mask > 127); hh, ww = first.shape[:2]
    if len(xs) == 0:             # no mask: look for red
        hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV); mask = np.uint8(255*((hsv[..., 0] <= 9) & (hsv[..., 1] >= 140) & (hsv[..., 2] >= 90))); ys, xs = np.nonzero(mask)
    box = _blob(first, mask); top = np.percentile(ys, 1); u = np.median(xs)
    if box: top, u, guess = box[1], box[0]+(box[2]-1)/2, _guess(box, cam)
    else: guess = cam.ray_plane([[u, top+15.5]], 2, H/2)[0, :2]       # from the mask alone
    x0, y0 = int(np.clip(round(u)-20, 0, ww-40)), int(np.clip(round(top)-13, 0, hh-66)); win = (x0, y0, 40, min(66, hh-y0)); I = first[y0:y0+win[3], x0:x0+40].astype(float).reshape(-1, 3)
    blue = I[:, 0]-I[:, 2] > 25; dull = ~blue & (I.max(1) < 90)
    if blue.any() and dull.sum() > 20: I[blue] = np.median(I[dull], 0)          # tape next to the block: treat it as bare table
    def res(p):
        A = np.stack([l.ravel() for l in _layers(p, win, cam)], 1); co = np.linalg.solve(A.T @ A+1e-3*np.eye(A.shape[1]), A.T @ I); return ((A @ co-I)/20).ravel()
    st = np.array([1e-3, 2e-3, 0.1]); best = None
    for yaw in np.deg2rad(np.arange(0, 60, 12)):
        p0 = np.r_[guess, yaw]; g = lambda q: res(p0+q*st)
        jac = lambda q: np.stack([(g(q+e)-g(q-e))/0.4 for e in 0.2*np.eye(3)], 1)
        s = least_squares(g, np.zeros(3), jac=jac, loss='soft_l1', max_nfev=25)
        if best is None or s.cost < best[0]: best = (s.cost, p0+s.x*st)
    p = best[1]
    if np.hypot(*(p[:2]-guess)) > 0.015: p = np.r_[guess, p[2]]   # fit ran away: trust the outline
    return np.array([p[0], p[1]+Y_BIAS, p[2]])
