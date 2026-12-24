"""Start poses of the cubes from the first frame."""
import numpy as np, cv2
from scipy.optimize import minimize
import model as M
import render


def cube_solid(pos, Rm, color, size=M.CUBE):
    return M.box(np.zeros(3), [size / 2] * 3, color).posed(Rm, pos)


def table_point(cam, u, v, z):
    d = cam.rays[int(np.clip(v, 0, cam.h - 1)), int(np.clip(u, 0, cam.w - 1))]
    return cam.C + d * (z - cam.C[2]) / d[2]


def fit_cube(cam, mask, size=M.CUBE):
    """(x, y, yaw) of a cube on the table whose silhouette matches the mask best (soft IoU)."""
    ys, xs = np.nonzero(mask)
    g = table_point(cam, xs.mean(), ys.mean(), M.TABLE_Z + size / 2)
    mk = mask.astype(np.float32)

    def loss(p):
        s = cube_solid(np.array([p[0], p[1], M.TABLE_Z + size / 2]), M.R.from_euler('z', p[2]).as_matrix(), (0, 0, 0), size)
        uv = cam.project(s.v)
        import scipy.spatial
        h = uv[scipy.spatial.ConvexHull(uv).vertices]
        img = np.zeros(mask.shape, np.uint8)
        cv2.fillConvexPoly(img, np.round((h - .5) * 16).astype(np.int32), 255, cv2.LINE_AA, 4)
        a = img.astype(np.float32) / 255
        # pixels cut off by the image border are not in either silhouette
        inter = np.minimum(a, mk).sum()
        return 1 - inter / (a.sum() + mk.sum() - inter + 1e-9)

    best = None
    for yaw in np.linspace(0, np.pi / 2, 6)[:-1]:
        r = minimize(loss, [g[0], g[1], yaw], method='Nelder-Mead',
                     options={'initial_simplex': [[g[0], g[1], yaw], [g[0] + .01, g[1], yaw], [g[0], g[1] + .01, yaw], [g[0], g[1], yaw + .3]],
                              'xatol': 1e-4, 'fatol': 1e-5, 'maxiter': 200})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, 1 - best.fun


def black_mask(img):
    """The black cube: a dark compact blob on the table, right of the arm."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dark = (hsv[:, :, 2] < 65).astype(np.uint8)
    dark[:280] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a > 250 and x > 150 and a / (w * h) > .6 and .4 < w / h < 2.2 and (best is None or a > st[best, 4]):
            best = i
    return None if best is None else lab == best
