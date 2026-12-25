"""The empty scene for camera.mp4: the first frame with robot, racket and ball painted out. The tablecloth is a
periodic plaid, so a hidden patch of cloth is copied from visible cloth a whole number of periods away."""
import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
import detect
import params as P


def cloth_uv(cam, X):
    """world (x, y) -> coordinates along the plaid"""
    yaw = P.CLOTH_GRID[2]
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * X[..., 0] + s * X[..., 1], -s * X[..., 0] + c * X[..., 1]], -1)


def table_points(cam):
    d = cam.rays
    t = (P.TABLE_Z - cam.pos[2]) / np.minimum(d[..., 2], -1e-6)
    return cam.pos + d * t[..., None]


def cloth_region(cam):
    uv = cloth_uv(cam, table_points(cam))
    return ((uv[..., 0] > P.CLOTH_U[0]) & (uv[..., 0] < P.CLOTH_U[1] - 0.004) &
            (uv[..., 1] > P.CLOTH_V[0] + 0.004) & (uv[..., 1] < P.CLOTH_V[1] - 0.004))


class Cloth:
    """The plaid as (one period of the pattern) x (a smooth lighting field), both estimated from the visible
    cloth; it can then be evaluated anywhere on the table."""
    NU, NV = 48, 40

    def __init__(self, cam, img, valid):
        uv = cloth_uv(cam, table_points(cam))
        cv = self._cell(uv[valid])
        Y = img[valid].astype(np.float32)
        B = self._basis(uv[valid])
        self.lo, self.hi = np.percentile(uv[valid], 0.5, axis=0), np.percentile(uv[valid], 99.5, axis=0)
        light = np.ones((len(B), 3)) * Y.mean(0)
        order = np.argsort(cv, kind='stable')
        cuts = np.searchsorted(cv[order], np.arange(self.NU * self.NV + 1))
        self.tile = np.ones((self.NU * self.NV, 3))
        seen = np.zeros(self.NU * self.NV, bool)
        self.coef = [None] * 3
        for _ in range(4):
            ratio = Y / light
            for c in range(self.NU * self.NV):
                sel = order[cuts[c]:cuts[c + 1]]
                if len(sel):
                    self.tile[c] = np.median(ratio[sel], axis=0)
                    seen[c] = True
            if not seen.all():
                self.tile[~seen] = self.tile[seen].mean(0)
            t = self.tile[cv]
            for ch in range(3):
                w = 1.0 / (1.0 + ((Y[:, ch] - light[:, ch] * t[:, ch]) / 14.0) ** 2)     # robust weights
                A = B * (t[:, ch] * w)[:, None]
                self.coef[ch] = np.linalg.lstsq(A.T @ A + 1e-2 * np.eye(B.shape[1]), A.T @ (Y[:, ch] * w),
                                                rcond=None)[0]
                light[:, ch] = np.maximum(B @ self.coef[ch], 8)

    def _cell(self, uv):
        _, _, _, sx, sy = P.CLOTH_GRID
        iu = np.floor(uv[..., 0] / sx * self.NU).astype(int) % self.NU
        iv = np.floor(uv[..., 1] / sy * self.NV).astype(int) % self.NV
        return iu * self.NV + iv

    @staticmethod
    def _basis(uv):
        u, v = uv[..., 0] - 0.65, uv[..., 1] + 0.05
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v, u ** 3, v ** 3, u * u * v, u * v * v], -1)

    def colour(self, uv):
        """uv (..., 2) -> BGR; the lighting is held constant beyond the part of the table that was seen"""
        B = self._basis(np.clip(uv, self.lo, self.hi))
        L = np.stack([np.maximum(B @ self.coef[ch], 8) for ch in range(3)], -1)
        return L * self.tile[self._cell(uv)]


def membrane(img, full, target, valid):
    """brightness ratio picture / model inside `target`: the smoothest field (Laplace's equation) that agrees with
    the visible cloth all round the hole, so that no edge of the patch shows"""
    w = valid.astype(np.float32)
    ratio = np.clip(img / np.maximum(full, 8), 0.7, 1.4) * w[..., None]
    edge = cv2.GaussianBlur(ratio, (0, 0), 1.5) / (cv2.GaussianBlur(w, (0, 0), 1.5) + 1e-6)[..., None]
    index = np.full(target.shape, -1)
    ys, xs = np.nonzero(target)
    index[ys, xs] = np.arange(len(ys))
    diag = np.full(len(ys), 1e-4)                      # a very weak pull to 1 for patches with no known border
    rhs = np.full((len(ys), 3), 1e-4)
    rows, cols = [], []
    H, W = target.shape
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        y, x = np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)
        inner = target[y, x] & ((y != ys) | (x != xs))
        fixed = valid[y, x] & ~target[y, x]
        diag += inner + fixed
        rhs[fixed] += edge[y[fixed], x[fixed]]
        rows.append(np.nonzero(inner)[0])
        cols.append(index[y[inner], x[inner]])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    n = len(ys)
    A = sparse.diags(diag) - sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return spsolve(A.tocsc(), rhs)


def transplant(cam, img, patch, valid):
    """real cloth for a small round hole (where the ball and its shadow were): the visible cloth a whole number of
    plaid periods (give or take a little) away that agrees best with the ring round the hole. -> picture or None"""
    k = np.ones((3, 3), np.uint8)
    ring = (cv2.dilate(patch.astype(np.uint8), k, iterations=12) > 0) & ~patch & valid
    area = patch | ring
    if ring.sum() < 50:
        return None
    ys, xs = np.nonzero(area)
    inner = patch[ys, xs]
    uv = cloth_uv(cam, table_points(cam)[ys, xs])
    yaw, sx, sy = P.CLOTH_GRID[2:]
    c, s = np.cos(yaw), np.sin(yaw)
    ok = cv2.erode(valid.astype(np.uint8), k)
    want = img[ys, xs].astype(np.float32)
    best, out = np.inf, None
    nudge = np.arange(-0.012, 0.0121, 0.003)
    for i in range(-3, 4):
        for j in range(-3, 4):
            if i == 0 and j == 0:
                continue
            for du in nudge:
                for dv in nudge:
                    u, v = uv[:, 0] + i * sx + du, uv[:, 1] + j * sy + dv
                    X = np.stack([c * u - s * v, s * u + c * v, np.full(len(u), P.TABLE_Z)], -1)
                    p = cam.project(X)
                    q = np.round(p).astype(int)
                    if (q < 0).any() or (q[:, 0] >= cam.w).any() or (q[:, 1] >= cam.h).any():
                        continue
                    clean = ok[q[:, 1], q[:, 0]] > 0
                    rim = clean[~inner]
                    if not clean[inner].all() or rim.mean() < 0.7:
                        continue
                    m = p.astype(np.float32)[None]
                    got = cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_LINEAR)[0].astype(np.float32)
                    a, b = want[~inner][rim], got[~inner][rim]
                    score = np.abs(a - b * (a.mean(0) / np.maximum(b.mean(0), 1))).mean()
                    if score < best:
                        best = score
                        out = img.astype(np.float32)
                        out[ys, xs] = got
    return out


def inpaint_cloth(cam, img, hole, avoid, patch):
    """fill the pixels of `hole` that lie on the cloth; `avoid` marks pixels that must not be learnt from, `patch`
    the part of the hole that was under the ball"""
    cloth = cloth_region(cam)
    valid = ~hole & ~avoid & cloth
    model = Cloth(cam, img, valid)
    full = model.colour(cloth_uv(cam, table_points(cam))).astype(np.float32)
    imf = img.astype(np.float32)
    target = hole & cloth
    ys, xs = np.nonzero(target)
    out = imf.copy()
    if len(ys):
        noise = np.random.default_rng(0).normal(0, 1.6, (len(ys), 1))
        out[ys, xs] = full[ys, xs] * membrane(imf, full, target, valid) + noise
    patch = patch & cloth
    # for copying, only toy-sized things are in the way, not the strong threads of the plaid
    toys = cv2.morphologyEx(avoid.astype(np.uint8), cv2.MORPH_OPEN, np.ones((17, 17), np.uint8)) > 0
    real = transplant(cam, img, patch, ~hole & ~toys & cloth)
    if real is not None:
        ys, xs = np.nonzero(patch)
        # blend with the border of the patch: what is outside it is either the picture or the fill made above
        out[ys, xs] = real[ys, xs] * membrane(out, real, patch, ~patch & cloth & (~hole | target) & ~toys)
    return np.clip(out, 0, 255).astype(np.uint8), model


def not_cloth(img):
    """saturated or dark things standing on the cloth (toys, shadows of them)"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] > 105) | (hsv[..., 2] < 75)).astype(np.uint8)
    return cv2.dilate(m, np.ones((7, 7), np.uint8)) > 0


def dynamic_mask(cam, img, rec, ball_mask, racket_pose):
    """everything that will move: robot, racket (with net and shadow), ball (with shadow)"""
    k = lambda n: np.ones((n, n), np.uint8)
    robot = cv2.dilate(detect.robot_mask(cam, rec).astype(np.uint8), k(21))
    pos, R = detect.racket_pose_matrix(*racket_pose)
    sil = detect.racket_silhouette(cam, *racket_pose)
    th = np.linspace(0, 2 * np.pi, 60)
    ring = cam.project(pos + np.c_[P.NET_AX * np.cos(th), P.NET_AY * np.sin(th), 0 * th] @ R.T)
    cv2.fillPoly(sil, [np.round(ring).astype(np.int32)], 1)
    racket = cv2.dilate(sil, k(13))
    racket |= cv2.dilate(detect.blue_mask(img).astype(np.uint8) & cv2.dilate(sil, k(25)), k(9))
    for down in (7, 14):                 # the dark side of the rim and its shadow lie below it in the picture
        racket[down:] |= racket[:-down].copy()
    ball = cv2.dilate(ball_mask.astype(np.uint8), k(19))
    # the soft shadow below the ball
    sh = np.zeros_like(ball)
    c = detect.ball_start(cam, ball_mask)
    foot = cam.project(np.array([c[0] + 0.012, c[1] - 0.008, P.TABLE_Z]))
    cv2.ellipse(sh, (int(foot[0]), int(foot[1]) + 9), (58, 50), 0, 0, 360, 1, -1)
    return (robot | racket | ball | sh) > 0, (ball | sh) > 0


def make(cam, img, rec, ball_mask, racket_pose):
    """-> (empty-scene image, hole mask, cloth model)"""
    hole, patch = dynamic_mask(cam, img, rec, ball_mask, racket_pose)
    out, model = inpaint_cloth(cam, img, hole, not_cloth(img), patch)
    rest = hole & ~cloth_region(cam)
    if rest.any():
        filled = cv2.inpaint(img, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
        out[rest] = filled[rest]
    return out, hole, model
