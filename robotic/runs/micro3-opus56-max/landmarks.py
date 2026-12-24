"""Landmarks of the microwave front in the first frame (display, start key, door window), sub-pixel."""
import numpy as np, cv2


def _blob(w, x0, y0, s, amin, amax):
    n, lab, st, cen = cv2.connectedComponentsWithStats(w.astype(np.uint8), connectivity=8)
    best = None
    for i in range(1, n):
        if amin * s * s <= st[i, 4] <= amax * s * s and (best is None or st[i, 4] > st[best, 4]):
            best = i
    if best is None:
        return None
    cs, _ = cv2.findContours((lab == best).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    h = cv2.convexHull(max(cs, key=len))
    m = cv2.moments(h)
    c = np.array([m['m10'] / m['m00'], m['m01'] / m['m00']])
    p = h[:, 0].astype(float)
    # extreme corners along the two diagonals
    d1, d2 = p @ [1, 1], p @ [1, -1]
    cor = np.array([p[d1.argmin()], p[d2.argmax()], p[d1.argmax()], p[d2.argmin()]])   # TL, TR, BR, BL
    f = lambda q: (q + .5) / s - .5 + [x0, y0]
    return f(c), f(cor)


def detect(img, mask):
    """returns {name: (u, v)}; img BGR first frame, mask of the door"""
    ys, xs = np.nonzero(mask)
    xr, yt, yb, xl = xs.max(), ys.min(), ys.max(), xs.min()
    out = {}
    s = 4
    # window: dark glass inside the door mask
    x0, y0, x1, y1 = xl + 30, yt + 30, xr - 40, yb - 15
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    g = cv2.resize(cv2.GaussianBlur(g, (0, 0), .8), None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    b = _blob(g < 85, x0, y0, s, 6000, 25000)
    if b:
        for k, n in enumerate(('wTL', 'wTR', 'wBR', 'wBL')):
            out[n] = b[1][k]
        out['wC'] = b[0]
    # control panel right of the seam
    x0, y0, x1, y1 = xr - 25, yt + 10, min(xr + 95, 640), yb
    roi = img[y0:y1, x0:x1]
    g = cv2.resize(cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (0, 0), .6), None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    b = _blob(g < 75, x0, y0, s, 200, 2000)
    if b:
        out['disp'] = b[0]
    f = cv2.GaussianBlur(roi.astype(np.float32), (0, 0), .7)
    o = cv2.resize(f[..., 2] - f[..., 0], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)      # red minus blue
    b = _blob(o > 0.5 * (o.max() + np.median(o)), x0, y0, s, 200, 2500)
    if b:
        out['key'] = b[0]
    return {k: np.asarray(v, float) for k, v in out.items()}
