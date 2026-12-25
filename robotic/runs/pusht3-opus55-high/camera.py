"""Camera model, T geometry and silhouette rasterisation (all fitted offline, see NOTES.md)."""
import numpy as np, cv2

# pinhole camera + 1 radial term, fitted to (a) the stick tip seen in the dev videos vs. robot tip
# positions and (b) the silhouettes of the block (least squares on boundary distances)
CAM = np.array([2.9116835183e+02, 1.6495175683e+02, 1.1947655267e+02,
                1.8016033995e+00, 1.8235204443e+00, -6.6108558824e-01,
                6.7846607192e-02, -3.7168266883e-01, 1.2371481633e+00,
                7.2232045562e-03])
# T block: bar length, bar width, stem length, stem width, height (m)
SHAPE = np.array([0.15699708909, 0.0409492548, 0.11591841448, 0.040792305421, 0.031217611566])


class Camera:
    def __init__(self, p=CAM, W=320, H=240):
        f, cx, cy = p[0], p[1], p[2]
        self.K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])
        self.R, _ = cv2.Rodrigues(np.asarray(p[3:6], float))
        self.t = np.asarray(p[6:9], float)
        self.k1 = p[9] if len(p) > 9 else 0.0
        self.W, self.H = W, H

    @staticmethod
    def look_at(eye, target, f, W=320, H=240, up=(0, 0, 1)):
        eye = np.asarray(eye, float); target = np.asarray(target, float)
        z = target - eye; z /= np.linalg.norm(z)
        x = np.cross(z, up); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z])
        c = Camera.__new__(Camera)
        c.K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.]]); c.R = R; c.t = -R @ eye
        c.k1 = 0.0; c.W, c.H = W, H
        return c

    def center(self):
        return -self.R.T @ self.t

    def depth(self, X):
        return (np.atleast_2d(X) @ self.R.T + self.t)[:, 2]

    def project(self, X):
        X = np.atleast_2d(X)
        Y = X @ self.R.T + self.t
        z = np.maximum(Y[:, 2:3], 1e-6)
        xn = Y[:, :2] / z
        r2 = (xn ** 2).sum(1, keepdims=True)
        xd = xn * (1 + self.k1 * r2)
        return xd @ self.K[:2, :2].T + self.K[:2, 2]

    def ray_plane(self, uv, z0):
        """back-project pixel uv onto the horizontal plane z=z0 (ignores the small distortion)."""
        xn = np.linalg.solve(self.K, np.array([uv[0], uv[1], 1.0]))
        d = self.R.T @ xn; C = self.center()
        s = (z0 - C[2]) / d[2]
        return C + s * d


def t_boxes(shape=SHAPE):
    """body frame: bar x in [-L/2,L/2], y in [0,W]; stem x in [-W2/2,W2/2], y in [W,W+S]; z up from table."""
    L, W, S, W2, h = shape[:5]
    return [(-L / 2, L / 2, 0, W), (-W2 / 2, W2 / 2, W, W + S)]


def t_outline(shape=SHAPE):
    """the T as one 8-gon (counter-clockwise in the body frame)."""
    L, W, S, W2, h = shape[:5]
    return np.array([[-L / 2, 0], [L / 2, 0], [L / 2, W], [W2 / 2, W], [W2 / 2, W + S],
                     [-W2 / 2, W + S], [-W2 / 2, W], [-L / 2, W]])


def body_to_world(P2, pose):
    th = pose[2]; c, s = np.cos(th), np.sin(th)
    return P2 @ np.array([[c, s], [-s, c]]) + pose[:2]


def box_corners(b, h, pose):
    x0, x1, y0, y1 = b
    w = body_to_world(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), pose)
    return np.vstack([np.c_[w, np.zeros(4)], np.c_[w, np.full(4, h)]])


def silhouette(cam, pose, shape=SHAPE, ss=1):
    """full silhouette of the block (top + visible sides): union of the convex hulls of the two boxes."""
    img = np.zeros((cam.H * ss, cam.W * ss), np.uint8)
    for b in t_boxes(shape):
        P = cam.project(box_corners(b, shape[4], pose))
        Q = np.round((P + 0.5) * ss - 0.5).astype(np.int32)
        cv2.fillConvexPoly(img, cv2.convexHull(Q), 255)
    if ss == 1:
        return img > 0
    return cv2.resize(img, (cam.W, cam.H), interpolation=cv2.INTER_AREA) / 255.0


def silhouette_hulls(cam, pose, shape=SHAPE):
    out = []
    for b in t_boxes(shape):
        P = cam.project(box_corners(b, shape[4], pose))
        idx = cv2.convexHull(P.astype(np.float32), returnPoints=False)[:, 0]
        out.append(P[idx])
    return out
