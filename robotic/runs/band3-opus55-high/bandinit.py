"""Initial band state from the first-frame mask: a closed centre curve found by an active
contour on the mask's distance transform, back-projected onto the table plane."""
import numpy as np
import cv2


def resample_closed(P, n):
    Q = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, Q[:, k]) for k in range(Q.shape[1])], 1)


def centerline(mask, n=80, iters=150):
    m = (mask > 0).astype(np.uint8)
    ys, xs = np.nonzero(m)
    pts = np.c_[xs, ys].astype(np.float32)
    # initial ellipse
    (cx, cy), (a, b), ang = cv2.fitEllipse(pts)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    ex, ey = a / 2 * np.cos(t), b / 2 * np.sin(t)
    P = np.c_[cx + ca * ex - sa * ey, cy + sa * ex + ca * ey]
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    # attraction field: distance to mask outside, ridge inside
    outside = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    field = dt - outside            # maximise
    H, W = m.shape
    gy, gx = np.gradient(cv2.GaussianBlur(field, (0, 0), 1.5))

    def samp(img, P):
        x = np.clip(P[:, 0], 0, W - 1.001)
        y = np.clip(P[:, 1], 0, H - 1.001)
        x0 = x.astype(int)
        y0 = y.astype(int)
        fx = x - x0
        fy = y - y0
        return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
                + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
    for it in range(iters):
        # search along normal for best field value
        T = np.roll(P, -1, 0) - np.roll(P, 1, 0)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
        N = np.c_[-T[:, 1], T[:, 0]]
        offs = np.linspace(-6, 6, 13)
        vals = np.stack([samp(field, P + o * N) for o in offs], 1)
        best = offs[vals.argmax(1)]
        P = P + 0.5 * best[:, None] * N
        # smoothing (elastic + resample)
        P = 0.6 * P + 0.2 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
        P = resample_closed(P, n)
    return P


def backproject(cam, uv, plane_n, plane_c):
    """rays through pixels uv intersected with plane n.x = c"""
    D = cam.rays(uv[:, 0].astype(float), uv[:, 1].astype(float))
    s = (plane_c - cam.C @ plane_n) / (D @ plane_n)
    return cam.C + s[:, None] * D


def rails(C3, up, width):
    """closed 3D centre curve -> two rails offset +-width/2 in the plane normal to `up`"""
    T = np.roll(C3, -1, 0) - np.roll(C3, 1, 0)
    T -= (T @ up)[:, None] * up
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    S = np.cross(up, T)
    return C3 + 0.5 * width * S, C3 - 0.5 * width * S
