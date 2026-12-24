"""Start state from the first frame, and the visible part of the block for any simulated pose."""
import numpy as np
import cv2
from scipy.optimize import least_squares
import raycast as rc
import robot_vis as rv
import scene as S

W, H = S.BLOCK_W, S.BLOCK_H


def camera():
    return rc.Camera(S.CAM_R, S.CAM_T, S.CAM_F, S.CAM_C, S.IMG)


def hex_points(x, y, yaw, z0, z1, scale=1.0):
    r = W / np.sqrt(3) * scale
    a = yaw + np.arange(6) * np.pi / 3
    xy = np.c_[x + r * np.cos(a), y + r * np.sin(a)]
    return np.r_[np.c_[xy, np.full(6, z0)], np.c_[xy, np.full(6, z1)]]


def _fill(img, pts, off, ss):
    hull = cv2.convexHull(((pts - off) * ss).astype(np.float32))[:, 0, :]
    cv2.fillConvexPoly(img, np.round((hull - 0.5) * 16).astype(np.int32), 1, lineType=8, shift=4)


def standing_coverage(cam, x, y, yaw, depth, scale, win, ss=6, grow=None, bottom=None):
    """soft silhouette (block + its reflection) of the block standing on the table, without ray casting"""
    x0, y0, x1, y1 = win
    img = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
    off = np.array([x0, y0], float)
    grow = 1.0 + 2 * S.SEG_SIDE / W if grow is None else grow
    bottom = S.SEG_BOTTOM if bottom is None else bottom
    _fill(img, cam.project(hex_points(x, y, yaw, -bottom, H, grow))[0], off, ss)
    if depth > 1e-4:
        _fill(img, cam.project(hex_points(x, y, yaw, -depth, 0.0, scale))[0], off, ss)
    return cv2.resize(img.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)


def main_blob(mask):
    """the mask without stray pixels: its largest connected part (small gaps bridged)"""
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    num, lab, stats, _ = cv2.connectedComponentsWithStats(closed)
    if num <= 2:
        return mask
    return mask & (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))


def _ray_to_plane(cam, uv, z):
    d = np.array([(uv[0] - cam.c[0]) / cam.f[0], (uv[1] - cam.c[1]) / cam.f[1], 1.0]) @ cam.R
    lam = (z - cam.pos[2]) / d[2]
    return cam.pos + lam * d


def _face_colour_cost(cam, image, mask, x, y, yaw, win):
    """colour variance inside the visible faces: smallest when the model's face edges lie on the image's"""
    pr = rc.hex_prism(W, 0.0, H, p=np.array([x, y, 0.0]),
                      R=np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]]))
    ss = 3
    d, depth, ids, nrm = rc.trace([pr], cam, win, ss)
    x0, y0, x1, y1 = win
    img = np.repeat(np.repeat(image[y0:y1, x0:x1].astype(float), ss, 0), ss, 1)
    m = cv2.erode(np.repeat(np.repeat(mask[y0:y1, x0:x1].astype(np.uint8), ss, 0), ss, 1),
                  np.ones((3, 3), np.uint8)) > 0
    inside = (ids == 0) & cv2.erode((ids == 0).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    sel = inside & m
    if sel.sum() < 30:
        return 1e18
    key = np.round(nrm[sel] * 10).astype(int)
    key = key[:, 0] * 10000 + key[:, 1] * 100 + key[:, 2]
    col = img[sel]
    cost = 0.0
    for k in np.unique(key):
        c = col[key == k]
        cost += float(((c - c.mean(0)) ** 2).sum())
    return cost / sel.sum()


def fit_initial(mask, image=None):
    """pose (x, y, yaw) of the upright block on the table, and how this recording's mask segments it (reflection
    and pale top face), fitted to the first mask and first image. This is the only thing taken from them;
    everything after is simulated."""
    cam = camera()
    mask = main_blob(np.asarray(mask) > 0)
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        raise ValueError('mask_block.png shows no block')
    win = (max(int(xs.min()) - 12, 0), max(int(ys.min()) - 12, 0),
           min(int(xs.max()) + 13, S.IMG), min(int(ys.max()) + 13, S.IMG))
    tm = mask[win[1]:win[3], win[0]:win[2]].astype(np.float32)
    top, left, right = ys.min(), xs.min(), xs.max() + 1

    # Position on the table. Primary cue: the top edge and horizontal centre of the mask. Check: the
    # brightly lit red pixels of the first image outline the block itself (reflection and blurred rim are
    # much darker). If the two disagree by more than 8 mm, the mask's top edge is not to be trusted
    # (e.g. the whole pale top face is missing from it) and the image outline is used.
    body = None
    if image is not None:
        rgb = image.astype(float)
        red = (rgb[..., 0] - rgb[..., 2] > 0.45 * rgb[..., 0]) & (cv2.dilate(mask.astype(np.uint8),
                                                                             np.ones((3, 3), np.uint8)) > 0)
        if red.sum() > 20:
            level = np.percentile(rgb[..., 0][red], 75)
            lit = ((rgb[..., 0] > 0.65 * level) & red).astype(np.uint8)
            num, lab, stats, _ = cv2.connectedComponentsWithStats(lit)
            if num > 1:
                k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                if stats[k, cv2.CC_STAT_AREA] > 0.5 * mask.sum():
                    body = np.nonzero(lab == k)

    def mask_res(q, yaw):
        uv = cam.project(hex_points(q[0], q[1], yaw, 0.0, H, 1.0 + 2 * S.SEG_SIDE / W))[0]
        (u0, v0), (u1, v1) = uv.min(0), uv.max(0)
        return np.array([v0 - top, (u0 + u1 - left - right) / 2, 0.15 * (u1 - u0 - (right - left))])

    def image_res(q, yaw):
        uv = cam.project(hex_points(q[0], q[1], yaw, 0.0, H))[0]
        (u0, v0), (u1, v1) = uv.min(0), uv.max(0)
        yy, xx = body
        return np.array([v0 - yy.min(), v1 - yy.max() - 1, (u0 + u1 - xx.min() - xx.max() - 1) / 2,
                         0.3 * (u1 - u0 - (xx.max() + 1 - xx.min()))])

    guess = _ray_to_plane(cam, ((left + right) / 2, top + 0.45 * (ys.max() - top)), H / 2)[:2]

    def locate(yaw):
        q = least_squares(mask_res, guess, args=(yaw,), x_scale=0.02).x
        if body is not None:
            qi = least_squares(image_res, guess, args=(yaw,), loss='soft_l1', x_scale=0.02).x
            if np.hypot(*(q - qi)) > 0.008:
                return qi
        return q

    yaw = np.pi / 6
    x, y = locate(yaw)

    def refl_cost(p):
        depth, scale = p
        cov = standing_coverage(cam, x, y, yaw, depth, scale, win)
        pen = 40 * (max(0, -depth) + max(0, depth - 0.03)) + 3 * (max(0, 0.55 - scale) + max(0, scale - 1.0))
        return float(np.abs(cov - tm).sum()) + 100 * pen

    depth, scale = min(((d_, s_) for d_ in np.linspace(0, 0.025, 11) for s_ in (0.6, 0.7, 0.8, 0.9, 1.0)),
                       key=refl_cost)
    if image is not None:
        yaws = np.radians(np.arange(0, 60, 3))
        costs = np.array([_face_colour_cost(cam, image, mask, x, y, a, win) for a in yaws])
        if np.isfinite(costs.min()) and costs.min() < 1e17:
            yaw = float(yaws[costs.argmin()])
            x, y = locate(yaw)
    # How much of the pale top face is left out differs between recordings: fit the size of that patch and how
    # far it reaches towards the camera. (The small penalty prefers the usual values when the mask cannot tell.)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])

    def pale_cost(p):
        cov = block_coverage(cam, np.array([x, y, H / 2]), Rz, [], depth, scale, False, rim=p[0], rim_shift=p[1])
        return int(((cov >= 0.5) != mask).sum()) + 500 * (abs(p[0] - S.SEG_RIM) + abs(p[1]))

    rim, shift = min(((r_, s_) for r_ in (0.0, 0.001, 0.002, 0.003, S.SEG_RIM, 0.006, 0.0075)
                      for s_ in (-0.006, -0.004, -0.002, 0.0, 0.002)), key=pale_cost)
    cov = standing_coverage(cam, x, y, yaw, depth, scale, win) > 0.5
    iou = float((cov & (tm > 0.5)).sum()) / max(float((cov | (tm > 0.5)).sum()), 1.0)
    return dict(xy=np.array([x, y]), yaw=float(yaw) % (np.pi / 3), refl_depth=float(depth),
                refl_scale=float(scale), rim=float(rim), rim_shift=float(shift), iou=iou)


def mirrored_block(pos, R, depth, scale):
    """the block mirrored in the table, cut off `depth` below the surface (the part bright enough to
    be segmented with the block)"""
    Mz = np.diag([1.0, 1.0, -1.0])
    Rm, pm = Mz @ R, Mz @ pos
    pr = rc.hex_prism(W, -H / 2, H / 2, R=Rm, p=pm, scale=scale)
    n = -Rm[2]                                                     # world z >= -depth
    pr.n = np.r_[pr.n, n[None]]
    pr.d = np.r_[pr.d, depth + pm[2]]
    return pr


def block_coverage(cam, pos, R, occluders, refl_depth, refl_scale, shadowed, ss=4, rim=S.SEG_RIM, rim_shift=0.0):
    """fraction of every pixel that the recorded segmentation would call block (the block itself where
    visible, plus its reflection in the table); pos is the block centre"""
    out = np.zeros((cam.size[1], cam.size[0]), np.float32)
    if R[2, 2] < 0:                                  # upside down looks the same: call the upper end the top
        R = R @ np.diag([1.0, -1.0, -1.0])
    upright = R[2, 2] > 0.9                          # the rim and pale-top corrections are for a standing block
    side = S.SEG_SIDE
    bottom = S.SEG_BOTTOM if upright else side
    top = H / 2 - (S.SEG_TOP_SHADOW if shadowed and upright else 0.0)
    block = rc.hex_prism(W + 2 * side, -H / 2 - bottom, top, R=R, p=pos)
    pts = block.bound_points()
    mirror = None
    # A reflection in a rough table blurs away quickly once there is a gap under the block.
    gap = max(float(block.bound_points()[:, 2].min()) + bottom, 0.0)
    refl_depth = refl_depth - 4.0 * gap
    if refl_depth > 1e-4:
        mirror = mirrored_block(pos, R, refl_depth, refl_scale)
        pts = np.r_[pts, mirror.bound_points()]
    uv, z = cam.project(pts)
    if np.any(z < 0.05):
        return out
    x0, y0 = max(int(np.floor(uv[:, 0].min())) - 1, 0), max(int(np.floor(uv[:, 1].min())) - 1, 0)
    x1 = min(int(np.ceil(uv[:, 0].max())) + 2, cam.size[0])
    y1 = min(int(np.ceil(uv[:, 1].max())) + 2, cam.size[1])
    if x1 <= x0 or y1 <= y0:
        return out
    d, depth, ids, _ = rc.trace([block] + list(occluders), cam, (x0, y0, x1, y1), ss)
    hit = ids == 0
    if upright and not shadowed and hit.any():
        # pale top face: rays that enter through the top, away from its rim, are not segmented
        P = cam.pos + depth[hit][:, None] * d[hit]
        on_top = ((P - pos) @ R)[:, 2] > H / 2 - 2e-4
        local = (P - pos - np.array([0.0, rim_shift, 0.0])) @ R     # the patch, shifted along world y
        a = np.radians(30 + 60 * np.arange(6))
        inner = (local[:, :2] @ np.stack([np.cos(a), np.sin(a)])).max(1) < W / 2 - rim
        keep = np.ones(len(P), bool)
        keep[on_top & inner] = False
        hit[hit] = keep
    if mirror is not None:
        t, _ = rc.intersect(mirror, cam.pos, d.reshape(-1, 3))
        hit |= np.isfinite(t).reshape(depth.shape) & (ids < 0) & (d[..., 2] < 0)
    cov = hit.astype(np.float32).reshape(y1 - y0, ss, x1 - x0, ss).mean((1, 3))
    out[y0:y1, x0:x1] = cov
    return out


def is_shadowed(block_pos, grip_pos):
    """the gripper hangs over the block"""
    return bool(np.hypot(*(block_pos[:2] - grip_pos[:2])) < 0.045 and grip_pos[2] - block_pos[2] > -0.04)


def robot_prims(run, i, finger_half_width=S.SEG_FINGER_HALF_WIDTH):
    return rv.gripper_prims(run['grip_pos'][i], run['grip_R'][i], run['half_gap'][i], finger_half_width,
                            run['finger_lift'][i]) + \
        rv.arm_prims(run['grip_pos'][i], run['grip_R'][i])


def predict_masks(run, init):
    cam = camera()
    n = len(run['block_pos'])
    out = np.zeros((n, S.IMG, S.IMG), bool)
    for i in range(n):
        cov = block_coverage(cam, run['block_pos'][i], run['block_R'][i], robot_prims(run, i),
                             init['refl_depth'], init['refl_scale'],
                             is_shadowed(run['block_pos'][i], run['grip_pos'][i]),
                             rim=init['rim'], rim_shift=init['rim_shift'])
        out[i] = cov >= 0.5
        if not out[i].any() and cov.max() > 0:      # only a sliver shows: keep its best covered pixels
            out[i] = cov >= 0.5 * cov.max()
    return out
