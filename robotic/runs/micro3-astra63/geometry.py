"""Camera, tabletop coordinates, appliance registration, and arm kinematics.

Distance unit for modeling and projection is the mm. In world coordinates,
right, forward (towards oven), and up are X, Y, Z. Eye at origin.
"""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

F, CX, CY = 606.133, 327.464, 247.361
TILT = .733488
K1, K2 = .016296, -.011625
W, H, D = 349.321, 239.587, 21.049
PIVOT = np.array([13.262, 9.716, 0.])  # from upper left front
TOP_Z = -315.457
BUTTON = np.array([W + 40.5, 0., -213.5])
EYE = np.zeros(3)


def rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


class View:
    def __init__(self, eye=None, target=None, f=650.):
        self.main = eye is None
        if self.main:
            self.eye = EYE
            self.f = F
            self.center = np.array([CX, CY])
            self.basis = rx(TILT - np.pi / 2)
        else:
            self.eye = np.array(eye, float)
            self.f = f
            self.center = np.array([319.5, 239.5])
            z = self.eye - target
            z /= np.linalg.norm(z)
            x = np.cross([0, 0, 1], z)
            x /= np.linalg.norm(x)
            self.basis = np.array([x, np.cross(z, x), z])

    def project(self, pts):
        p = (pts - self.eye) @ self.basis.T
        q = p[..., :2] * [-1, 1] / p[..., 2:]
        if self.main:
            r2 = np.sum(q*q, axis=-1, keepdims=True)
            q *= 1 + r2 * (K1 + K2*r2)
        return q*self.f + self.center

    def raster(self, pts, faces, dep, color=None, img=None):
        # OpenCV CPU depth buffer. Off-axis projection / mild radial distortion
        # implemented by warping vertices in homogeneous coords before clipping.
        p = np.asarray(pts, np.float32) @ self.basis.T.astype('f')
        p -= (self.eye @ self.basis.T).astype('f')
        if self.main:
            r2 = (p[:, 0]**2 + p[:, 1]**2) / np.maximum(p[:, 2]**2, 1.)
            r2 = np.minimum(r2, 1.)
            dr = r2 * (K1 + K2*r2)
            p[:, 0] += dr*p[:, 0] - (CX - 319.5)/F*p[:, 2]
            p[:, 1] += dr*p[:, 1] + (CY - 239.5)/F*p[:, 2]
        if p[:, 2].max() >= -25.:
            # In particular the shoulder bearings can sit behind the eye.
            # Discard near-plane straddlers before perspective division.
            faces = faces[(p[:, 2] < -25.)[faces].all(axis=1)]
            if not len(faces):
                return
        fov = 2 * np.arctan(240 / self.f)
        args = (ID, fov, 25., FAR, SETTINGS)
        if color is None:
            cv2.triangleRasterizeDepth(p, faces, dep, *args)
        else:
            cv2.triangleRasterize(p, faces, color, img, dep, *args)


ID = np.eye(4, dtype='f')
SETTINGS = cv2.TriangleRasterizeSettings()
SETTINGS.setShadingType(cv2.RASTERIZE_SHADING_SHADED)
SETTINGS.setCullingMode(cv2.RASTERIZE_CULLING_NONE)
FAR = 8000.
CAM = View()


class Oven:
    def __init__(self, params):
        x, y, yaw = params
        self.pose = params
        self.base = np.array([x, y, TOP_Z])
        self.axes = ry(-.005141) @ rz(yaw)
        self.pivot = self.base + self.axes @ PIVOT

    def door(self, theta):
        basis = self.axes @ rz(-theta)
        return basis, self.pivot - basis @ PIVOT

    def world(self, pts):
        return pts @ self.axes.T + self.base


# Co-planar fiducials on the oven: a frame around the glass and the centres
# of the timer and orange key. The last line is the door/panel seam.
LANDMARKS = np.array([
    [54.329, 3.993, -53.695], [284.501, 3.993, -53.695],
    [284.501, 3.993, -180.396], [54.329, 3.993, -180.396],
    [W+40., 0., -33.89], [W+40.098, 0., -164.788],
    [W, 0., -7.], [W, 0., -H]])


def blob(g, threshold, size, xy):
    cs = cv2.findContours((g < threshold).astype('uint8'), cv2.RETR_EXTERNAL,
                          cv2.CHAIN_APPROX_NONE)[0]
    def quality(c):
        avg = c[:, 0, :].mean(0)
        return abs(cv2.contourArea(c) / size - 1.) + np.linalg.norm(avg - xy) / 130.
    c = min(cs, key=quality)
    mom = cv2.moments(c)
    if abs(mom['m00']) < 1. or quality(c) > .95:
        raise ValueError('missing landmark')
    return c[:, 0], np.array([mom['m10'], mom['m01']]) / mom['m00']


def glass_edges(g, border):
    x, y = border.T
    lines = []
    for vert in range(2):
        a, b, im = (y, x, g.T) if vert else (x, y, g)
        for side in (-1, 1):
            ok = (side*(b-b.mean()) > 0) & (abs(a-a.mean()) < (31 if vert else 80))
            slope, bias = np.polyfit(a[ok], b[ok], 1)
            aa = np.unique(a[ok])
            predicted = slope*aa + bias
            ids = predicted.round().astype(int)[:, None] + np.arange(-2, 4)*side
            samples = im[ids, aa[:, None]].astype(float)
            j = np.argmin(abs(samples[:, 1:]-95) + abs(samples[:, :-1]-95), axis=1)
            i = np.arange(len(aa))
            lo, hi = samples[i, j], samples[i, j+1]
            bb = ids[i, j] + side*np.clip((95-lo) / (1e-4+hi-lo), 0, 1)
            keep = (hi-lo > 5) & (abs(bb-predicted) < 1.6)
            if keep.sum() < 8:
                raise ValueError('no clear glass edge')
            slope, bias = np.polyfit(aa[keep], bb[keep], 1)
            lines.append([-1, slope, bias] if vert else [slope, -1, bias])
    lines = np.array(lines)
    corners = np.cross(lines[[0, 0, 1, 1]], lines[[2, 3, 3, 2]])
    return corners[:, :2] / corners[:, 2:]


def register(first, mask):
    """Solve only for initial planar rigid pose, with a fixed calibrated eye."""
    g = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    # Quantiles on the supplied door pick out the enamel, not the glass.
    # Normalize to the exposure used for subpixel edge calibration.
    if mask.any():
        level = np.percentile(g[mask], 70)
        g = np.clip(g.astype('f') + 128. - level, 0., 255.).astype('u1')
    rows = np.arange(116, 258)
    xs = mask.shape[1]-1 - mask[rows, ::-1].argmax(1)
    guess = np.array([-199., 573., -.018])
    try:
        glass = glass_edges(g, blob(g, 95, 16600, [304, 190])[0])
        # If a control is obscured, keep the glass and any good observations
        # rather than fitting a text blob in place of the control.
        controls = []
        for th, area, xy in [(80, 920, [505, 135]), (101, 640, [484, 228])]:
            try:
                v = blob(g, th, area, xy)[1]
                if np.linalg.norm(v-xy) > 50. or abs(v[1]-xy[1]) > 15.:
                    raise ValueError('unreliable control')
            except ValueError:
                v = np.full(2, np.nan)
            controls.append(v)
        u = np.vstack([glass, controls])
        # Refine the thin dark vertical seam using the mask as seed.
        ix = np.clip(xs[:, None] + np.arange(-4, 7), 0, 639)
        weights = np.maximum(0, 116. - g[rows[:, None], ix])
        x = (ix*weights).sum(1) / np.maximum(.1, weights.sum(1))
        use = (abs(x - xs) < 6) & (xs > 380)
        if use.sum() >= 16:
            fit = np.polyfit(rows[use], x[use], 1)
            seam = np.column_stack((np.polyval(fit, [120, 260]), [120, 260]))
        else:
            seam = np.full((2, 2), np.nan)
        valid = np.r_[np.isfinite(u).ravel(), np.isfinite(seam[:, 0])]

        def residual(params):
            proj = CAM.project(Oven(params).world(LANDMARKS))
            direction = proj[7] - proj[6]
            normal = direction[::-1]*[1, -1] / np.linalg.norm(direction)
            distances = np.r_[(proj[:6]-u).ravel(), (proj[6]-seam) @ normal] / np.array(
                [.55]*8 + [.45, .45, .65, .90, .55, .55])
            return distances[valid]
        res = least_squares(residual, guess, loss='soft_l1', f_scale=2.)
        if np.mean(abs(res.fun)) < 4.:
            return Oven(res.x)
    except (IndexError, ValueError, TypeError, np.linalg.LinAlgError):
        pass
    # Fallback uses the supplied segmentation alone.
    ys, xx = np.nonzero(mask)
    if len(xx):
        guess[0] += 1.2*(np.mean(xx)-306.)
        guess[1] -= 2.1*(np.mean(ys)-180.)
    return Oven(guess)


# Calibrations from the two arm bases to the common world. The hand arrays
# are in separate shoulder frames; their rotation entries are exponential
# coordinates (verified by reconstructing the serial chain from the joints).
BASES = [([-10.500, -110.519, -139.509], [-.063948, -.023619, .040136]),
         ([91.024, -93.766, -127.663], [-.088072, -.008061, .017366])]


class Arm:
    def __init__(self, data, side):
        self.s = s = 1 if side == 0 else -1
        suffix = '_left' if side == 0 else '_right'
        t, rv = BASES[side]
        a = Rotation.from_rotvec(rv).as_matrix() @ np.array([[0, 0, -s], [0, s, 0], [1, 0, 0]])
        self.p = data['hand'+suffix] @ a.T*1000. + t
        # Common modeled axes: outward, up, fingertip direction. Mirrored on left.
        self.r = a @ Rotation.from_rotvec(data['hand_rot'+suffix]).as_matrix() @ np.diag([1., s, 1.])
        self.g = np.clip(data['gripper'+suffix]*.001, 0, 1)
        self.j = data['joints'+suffix]

    def forearm(self, i):
        # Undo wrist yaw and pitch. q7 is about tool Y; q6 about tool X.
        wrist = self.p[i] - 115.*self.r[i, :, 2]
        back = self.r[i] @ ry(-self.s*self.j[i, 6]) @ rx(-self.j[i, 5])
        return wrist, back


def fingers(g):
    # Approximate parallel jaw four-bar linkage (mm)
    spread = 5.1 + 35.*g
    reach = 142.0 + 6.5*g + 3.*g*(1.-g)
    return spread, reach
