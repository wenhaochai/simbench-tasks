"""Empty-scene background from the first frame alone: racket, ball and hands are cut out and the woven plaid
(warp profile + weft profile in table coordinates) is continued underneath."""
import numpy as np, cv2
from model import project, pixel_rays, CAM_T, P, HOLES, ARMS, AX, CAL

X0, X1, Y0, Y1, RES = .44, 1.02, -.42, .42, 1000.   # table window (m), px per m


def plane_uv(z):
    x = X0 + (np.arange(int((X1 - X0) * RES)) + .5) / RES; y = Y0 + (np.arange(int((Y1 - Y0) * RES)) + .5) / RES
    gx, gy = np.meshgrid(x, y, indexing='ij')
    return project(np.stack([gx, gy, np.full_like(gx, z)], -1))[0].astype(np.float32)


def rectify(img, z):
    uv = plane_uv(z); return cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0), \
        (uv[..., 0] > 1) & (uv[..., 0] < 638) & (uv[..., 1] > 1) & (uv[..., 1] < 478)


def back(tex, z, shape=(480, 640)):
    """table texture -> camera image"""
    v, u = np.mgrid[:shape[0], :shape[1]]; d = pixel_rays(np.stack([u, v], -1)); k = (z - CAM_T[2]) / np.minimum(d[..., 2], -1e-3)
    p = CAM_T + d * k[..., None]
    mx = ((p[..., 0] - X0) * RES - .5).astype(np.float32); my = ((p[..., 1] - Y0) * RES - .5).astype(np.float32)
    return cv2.remap(tex, my, mx, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), (mx > 0) & (my > 0) & (mx < tex.shape[0] - 1) & (my < tex.shape[1] - 1), p


def smooth_fill(a, w, s):
    """normalised blur of a (known where w>0), coarse to fine"""
    out = None
    for q in (s * 8, s * 3, s):
        n = cv2.GaussianBlur(w, (0, 0), q); v = cv2.GaussianBlur(a * w[..., None], (0, 0), q) / np.maximum(n, 1e-6)[..., None]
        c = np.clip(n / .15, 0, 1)[..., None]; out = v if out is None else out * (1 - c) + v * c
    return out


def cloth_model(T, W, it=6):
    """T(x,y) ~ a(x|slow y) + b(y|slow x): profiles are running averages along the stripes"""
    T = T.astype(np.float32); W = W.astype(np.float32); low = smooth_fill(T, W, 40); D = T - low; A = np.zeros_like(D); B = np.zeros_like(D)

    def run(Z, ax):                          # weighted average along one axis (long window, then everything)
        k = (0, 45.) if ax == 1 else (45., 0)
        f = lambda q: cv2.GaussianBlur(q, (0, 0), sigmaX=max(k[1], .01), sigmaY=max(k[0], .01))
        n = f(W); loc = f(Z * W[..., None]) / np.maximum(n, 1e-6)[..., None]
        g = (Z * W[..., None]).sum(ax, keepdims=True) / np.maximum(W.sum(ax, keepdims=True), 1)[..., None]; c = np.clip(n / .1, 0, 1)[..., None]
        return loc * c + g * (1 - c)
    for _ in range(it):
        A = run(D - B, 1); B = run(D - A, 0)
    return A, B, low


def object_mask(ball, rack, hands_uv, shape=(480, 640)):
    """pixels of the first frame that show (or are shaded by) things that will move"""
    m = np.zeros(shape, np.uint8); c, s = np.cos(rack[2]), np.sin(rack[2]); Rz = np.array([[c, s], [-s, c]]); h = CAL['h_hole']

    def poly(X, z=h):
        uv = project(np.c_[X @ Rz + rack[:2], np.full(len(X), z)])[0]; cv2.fillPoly(m, [np.round(uv).astype(np.int32)], 1)
    a = np.linspace(0, 2 * np.pi, 80); r = P['rim_R'] + .017; C = np.c_[np.cos(a), np.sin(a)]
    poly(C * r); poly(C * r + [0, 0], P['table_z']); poly(C * r + np.array([-.012, 0]) @ Rz.T, P['table_z'])
    for A in ARMS + [np.array([AX(-.30), AX(-.18)])]:
        for i in range(len(A) - 1):
            d = A[i + 1] - A[i]; d = d / np.linalg.norm(d); n = np.array([-d[1], d[0]]) * (.024 if len(A) == 2 else .017); e = d * .012
            for z in (h + .004, P['table_z']): poly(np.array([A[i] - n - e, A[i] + n - e, A[i + 1] + n + e, A[i + 1] - n + e]), z)
    b = np.zeros(shape, np.uint8); b[ball > 0] = 1; b = cv2.dilate(b, np.ones((9, 9), np.uint8)); m |= b
    k = np.zeros((41, 41), np.uint8); k[20:, 14:30] = 1; m |= cv2.dilate(b, k[::-1, ::-1])      # its shadow, below
    H = np.zeros(shape, np.uint8)
    for q in hands_uv: cv2.fillConvexPoly(H, cv2.convexHull(np.round(q).astype(np.int32)), 1)
    return m, cv2.dilate(H, np.ones((25, 25), np.uint8))


# where the toys stand in the picture (x0, y0, x1, y1); only used to keep them out of the cloth texture
TOYS = [(105, 15, 184, 112), (180, 34, 246, 102), (268, 68, 320, 112), (326, 34, 382, 102), (380, 48, 442, 102), (452, 0, 538, 104), (28, 370, 114, 452), (90, 442, 178, 480),
        (158, 438, 226, 480), (210, 438, 268, 480), (436, 402, 522, 480), (500, 345, 592, 446)]


def make(img, ball, rack, hands_uv):
    """returns plate (480,640,3) and the completed table texture (nx, ny, 3), its validity"""
    z = P['table_z']; mo, mh = object_mask(ball, rack, hands_uv); H, Wd = ball.shape; v, u = np.mgrid[:H, :Wd]
    on = on_cloth(img, (mo | mh) > 0, None); gray = cv2.GaussianBlur(img, (0, 0), 1.5).max(-1).astype(float)
    # beside the cloth everything is dark: bright things there are the robot
    lit = ((~on) & (gray > np.where(v < 110, 100, 78)) & (v > 62)).astype(np.uint8)
    lit = cv2.dilate(cv2.morphologyEx(lit, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.getStructuringElement(2, (31, 31)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(np.maximum(lit, mh)); keep = np.unique(lab[mh > 0]); keep = keep[keep > 0]
    mh = (np.isin(lab, keep) | ((lit > 0) & ~on)).astype(np.uint8); mh[(cv2.erode(on.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & (cv2.dilate(object_mask(ball, rack, hands_uv)[1], np.ones((3, 3), np.uint8)) == 0)] = 0
    bad = (mo | mh).astype(bool)
    T, inside = rectify(img, z); Wb = rectify(bad.astype(np.float32), z)[0] < .01; Wo = rectify(cv2.erode(on.astype(np.float32), np.ones((5, 5))), z)[0] > .99
    hsv = cv2.cvtColor(T, cv2.COLOR_BGR2HSV).astype(float); g = T.astype(float).mean(-1)
    prop = ((hsv[..., 1] > 95) & (hsv[..., 0] > 32)) | ((hsv[..., 1] > 120)) | (g < 45)      # toys / off the table
    prop = cv2.dilate(cv2.morphologyEx(prop.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5))), np.ones((13, 13))).astype(bool)
    toy = np.zeros((H, Wd), np.float32)
    for x0, y0, x1, y1 in TOYS: toy[y0:y1, x0:x1] = 1
    prop |= rectify(toy, z)[0] > .01
    W = inside & Wb & Wo & ~prop
    A, B, low = cloth_model(T, W); M = A + B + low; M = np.clip(M + smooth_fill(T.astype(np.float32) - M, W.astype(np.float32), 7), 0, 255)
    f = cv2.GaussianBlur(W.astype(np.float32), (0, 0), 2.5)[..., None] * W[..., None]; full = T * f + M * (1 - f)
    im = back(full.astype(np.float32), z)[0]
    known = ((~bad) & (~on) & (gray < 110)).astype(np.float32); dark = smooth_fill(img.astype(np.float32), known, 9)
    onb = cv2.GaussianBlur(on.astype(np.float32), (0, 0), 1.2)[..., None]; fill = im * onb + dark * (1 - onb)
    a = cv2.GaussianBlur(cv2.dilate(bad.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32), (0, 0), 2)[..., None]
    plate = img * (1 - a) + fill * a
    return np.clip(plate, 0, 255).astype(np.uint8), np.clip(M, 0, 255).astype(np.uint8), np.clip(full, 0, 255).astype(np.uint8), on


def on_cloth(img, bad, p):
    """left / right border of the cloth in the image as straight lines fitted to the unmasked rows"""
    g = cv2.GaussianBlur(img, (0, 0), 2).astype(float); bright = (g.min(-1) > 62); H, Wd = bright.shape; L = []; Rr = []
    for y in range(60, H - 5, 4):
        r = bright[y] & ~bad[y]
        xs = np.nonzero(np.convolve(r, np.ones(15), 'valid') >= 13)[0]
        if len(xs):
            if xs[0] > 3 and not bad[y, max(0, xs[0] - 12):xs[0] + 3].any(): L.append((y, xs[0]))
            e = xs[-1] + 14
            if e < Wd - 4 and not bad[y, e - 3:min(Wd, e + 12)].any(): Rr.append((y, e))
    v, u = np.mgrid[:H, :Wd]; m = np.ones((H, Wd), bool)
    for S, sg, dflt in ((L, 1, (-.17, 103.)), (Rr, -1, (.40, 535.))):
        k = dflt
        if len(S) > 12:
            S = np.array(S, float); w = np.ones(len(S))
            for _ in range(15):
                q = np.polyfit(S[:, 0], S[:, 1], 1, w=w); r = np.abs(np.polyval(q, S[:, 0]) - S[:, 1]); w = 1 / (1 + (r / 4) ** 2)
            if (r < 6).sum() > 10: k = q
        m &= sg * (u - (k[0] * v + k[1])) > 0
    return m & (v > 40)
