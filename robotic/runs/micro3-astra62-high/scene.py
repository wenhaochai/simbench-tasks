import cv2
import numpy as np
from numpy import sin, cos
from scipy.optimize import least_squares


def panel_marks(im, mask):
    y, x = np.where(mask)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    def rect(x0, x1, y0, y1, thresh):
        crop = gray[max(0, y0):y1, max(0, x0):x1]
        if crop.size < 40:
            raise ValueError('empty search region')
        m = np.uint8(crop < thresh)
        cnt = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        m[:] = 0
        cv2.drawContours(m, [cnt], -1, 1, -1)
        yy, xx = np.where(m)
        corners = []
        def lines(grid):
            lo, hi = (grid.min(0), grid.max(0))
            idx = np.arange(len(lo))
            valid = hi > lo + 1
            l, r = np.where(valid)[0][[0, -1]]
            valid &= (idx > l + 0.19 * (r - l)) & (idx < r - 0.19 * (r - l))
            return [np.polyfit(idx[valid], bound[valid], 1) for bound in (lo, hi)]
        def edges(m):
            y, x = np.indices(m.shape)
            return lines(np.ma.array(y, mask=~m.astype(bool)))
        t, b = edges(m)
        l, r = edges(m.T)
        for (a,b0),(c,d) in [(t,l),(t,r),(b,r),(b,l)]:
            u = (c * b0 + d) / (1 - c * a)
            corners.append([u + max(0, x0), a * u + b0 + max(0, y0)])
        return np.array(corners)
    l, r, t, b = (x.min(), x.max(), y.min(), y.max())
    w = r - l
    h = b - t
    window = rect(int(l + 0.09 * w), int(r - 0.11 * w), int(t + 0.15 * h), int(b - 0.09 * h), int(np.percentile(gray[int(t + 0.35 * h):int(t + 0.63 * h), int(l + 0.32 * w):int(l + 0.63 * w)], 85) + 25))
    display = rect(int(r - 0.025 * w), int(r + 0.31 * w), int(t + 0.09 * h), int(t + 0.38 * h), 72)
    return np.vstack((window, display))


def turn(pts,angle):
    p = np.asarray(pts)
    x, y = (p[..., 0], p[..., 1])
    return np.stack((cos(angle) * x - sin(angle) * y, sin(angle) * x + cos(angle) * y, p[..., 2]), -1)


class Camera:
    def __init__(self,p):
        f, pitch, roll, u, v, depth, k = p
        self.f = f
        self.k = k
        R = np.array([[1, 0, 0], [0, -sin(pitch), -cos(pitch)], [0, cos(pitch), -sin(pitch)]])
        self.R = turn(R.T, roll).T
        self.T = np.array([u / f * depth, v / f * depth, depth])
        self.center = -self.T @ self.R
    def proj(self,p):
        a = p @ self.R.T + self.T
        uv = a[..., :2] / np.maximum(0.03, a[..., 2:])
        return 320 + uv * self.f * (1 + self.k * np.sum(uv * uv, -1, keepdims=True)) + [0, -80]
    def rays(self,uv):
        q = (np.asarray(uv) - [320, 240]) / self.f
        v = q.copy()
        for _ in range(6):
            v = q / (1 + self.k * np.sum(v * v, -1, keepdims=True))
        return np.concatenate((v, np.ones(v.shape[:-1] + (1,))), -1) @ self.R


def panel(p):
    w, h, thick, hx, hy = p[:5]
    def rect(x,z,width,height,y):
        return [[x, y, z], [x + width, y, z], [x + width, y, z - height], [x, y, z - height]]
    return np.array(rect(*p[5:9], -thick) + rect(*p[9:13], -thick))


def case_to_world(pts,pose):
    if len(pose)==6:
        R, T = mounting(pose)
        return pts @ R.T + T
    return turn(pts, pose[2]) + [pose[0], pose[1], 0]


def register(cam,p,im,mask):
    def residual(pose):
        return (cam.proj(case_to_world(panel(p), pose)) - uv).ravel()
    try:
        uv = panel_marks(im, mask)
        if not np.isfinite(uv).all():
            raise ValueError('missing panel features')
        return least_squares(residual, [0.0, 0.0, 0.0], loss='soft_l1', f_scale=1).x
    except (ValueError,IndexError,cv2.error):
        y, x = np.where(mask)
        pix = np.stack([x.min(), y.min()])
        ray = cam.rays(pix)
        pt = cam.center - cam.center[2] / ray[2] * ray
        return [pt[0], pt[1], 0.0]

def fit_case(cam,p,im,mask):
    from pathlib import Path
    anchor = np.load(Path(__file__).with_name('anchors.npz'))
    kp, desc = cv2.SIFT_create(contrastThreshold=0.012).detectAndCompute(im, None)
    if desc is not None and len(desc)>2:
        matches = cv2.BFMatcher().knnMatch(np.float32(anchor['des']), desc, k=2)
        pairs = [a for a, b in matches if a.distance < 0.76 * b.distance]
        if len(pairs)>9:
            pts = anchor['pt'][[a.queryIdx for a in pairs]]
            uv = np.array([kp[a.trainIdx].pt for a in pairs])
            fit = least_squares(lambda pose: (cam.proj(case_to_world(pts, pose)) - uv).ravel(), [0.0, 0.0, 0.0], loss='soft_l1', f_scale=0.65)
            if np.median(abs(fit.fun))<2:
                keep = np.max(abs(fit.fun.reshape(-1, 2)), axis=1) < 3.5
                if keep.sum()>12:
                    initial = np.array([*fit.x[:2], 0.0, 0.0, 0.0, fit.x[2]])
                    def residual(pose):
                        return np.r_[(cam.proj(case_to_world(pts[keep], pose)) - uv[keep]).ravel(), pose[[2, 3, 4]] * 30]
                    return least_squares(residual, initial, loss='soft_l1', f_scale=0.45).x
                return fit.x
    return register(cam, p, im, mask)

def mounting(pose):
    from scipy.spatial.transform import Rotation
    if len(pose) == 6:
        return (Rotation.from_rotvec(pose[3:]).as_matrix(), np.asarray(pose[:3]))
    return (Rotation.from_rotvec([0, 0, pose[2]]).as_matrix(), np.array([*pose[:2], 0]))

def localize(cam,p,im,mask):
    from pathlib import Path
    start = fit_case(cam, p, im, mask)
    if len(start) == 3:
        start = np.r_[start[:2], 0, 0, 0, start[2]]
    a = np.load(Path(__file__).with_name('registration.npz'))
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    xyz = a['xyz']
    patches = a['patch']
    pose = start.copy()
    for _ in range(2):
        uv = cam.proj(case_to_world(xyz, pose))
        observed = []
        indices = []
        for j,(x,y) in enumerate(np.round(uv).astype(int)):
            if not (11 < x < 629 and 11 < y < 469):
                continue
            score = cv2.matchTemplate(gray[y - 10:y + 11, x - 10:x + 11], patches[j], cv2.TM_CCOEFF_NORMED)
            iy, ix = np.unravel_index(score.argmax(), score.shape)
            if score[iy, ix] < 0.86 or not (0 < ix < 10 and 0 < iy < 10):
                continue
            centre = score[iy, ix]
            dx = 0.5 * (score[iy, ix + 1] - score[iy, ix - 1]) / max(1e-06, 2 * centre - score[iy, ix - 1] - score[iy, ix + 1])
            dy = 0.5 * (score[iy + 1, ix] - score[iy - 1, ix]) / max(1e-06, 2 * centre - score[iy - 1, ix] - score[iy + 1, ix])
            observed.append([x - 5 + ix + dx, y - 5 + iy + dy])
            indices.append(j)
        if len(indices) < 16:
            break
        points = xyz[indices]
        obs = np.array(observed)
        pose = least_squares(lambda a: np.r_[(cam.proj(case_to_world(points, a)) - obs).ravel(), a[[2, 3, 4]] * 24], pose, loss='soft_l1', f_scale=0.4).x
    return pose
