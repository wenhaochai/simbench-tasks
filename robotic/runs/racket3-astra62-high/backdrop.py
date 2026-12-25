import cv2
import numpy as np
from scene import unproject, project, TABLE, RADIUS, HEAD
from scipy.ndimage import distance_transform_edt
H, W = (940, 1080)
RES = 1800.0

def texcoords(xyz):
    return np.stack([(0.3 - xyz[..., 1]) * RES, (0.85 - xyz[..., 0]) * RES], axis=-1)

def table_xyz(uv):
    return np.stack(
        [0.85 - uv[..., 1] / RES, 0.3 - uv[..., 0] / RES, np.full(uv.shape[:-1], TABLE)], axis=-1
    )

def prepare(im, ballmask, rp, yaw):
    corners = np.array([[0, 0], [639, 0], [639, 479], [0, 479]], dtype='f')
    Hto = cv2.getPerspectiveTransform(corners, texcoords(unproject(corners, TABLE)).astype('f'))
    outer = cv2.warpPerspective(im, Hto, (W, H))
    moving = np.zeros(im.shape[:2], np.uint8)

    def points(local):
        xy = np.array(local) @ np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]]) + rp[:2]
        return project(np.c_[xy, np.full(len(xy), rp[2])]).round().astype(np.int32)
    theta = np.linspace(0, 2 * np.pi, 80)
    cv2.fillConvexPoly(moving, points((HEAD + 0.006) * np.c_[np.cos(theta), np.sin(theta)]), 255)
    cv2.fillConvexPoly(
        moving,
        points([[-2.7 * RADIUS, -0.023], [-1.46 * RADIUS, -0.023], [-0.79 * RADIUS, -0.071], [-0.79 * RADIUS, 0.071], [-1.46 * RADIUS, 0.023], [-2.7 * RADIUS, 0.023]]),
        255
    )
    # Include the shadows just behind the frame and ball.
    moving = cv2.dilate(moving, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 29)))
    bm = cv2.dilate(ballmask.astype('uint8') * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 29)))
    moving |= bm
    moving[16:] |= bm[:-16]
    left = points([[-1.97 * RADIUS, 0]])[0]
    cv2.ellipse(moving, tuple(left), (100, 100), 0, 0, 360, 255, -1)
    moving[20:235, 581:] = 255
    moving[73:345, :93] = 255
    moving[35:] |= bm[:-35]
    mov = cv2.warpPerspective(moving, Hto, (W, H))
    filled = outer.max(2) > 0
    # The rectangular cloth has a near-periodic woven pattern. Work on the
    # table plane so candidate fabric patches have the right perspective.
    gy, gx = np.mgrid[:H, :W].astype('f')
    edgeL = 128 + 0.03 * (gy - 250)
    edgeR = 860 + 0.038 * (gy - 250)
    cloth = (gx > edgeL) & (gx < edgeR) & (gy > 185)
    hsv = cv2.cvtColor(outer, cv2.COLOR_BGR2HSV)
    prop = (hsv[:, :, 1] > 102) & cloth & ((gy < 345) | (gy > 728))
    prop = cv2.dilate(prop.astype('uint8'), np.ones((27, 27), np.uint8)) > 0
    # Remove the stationary toys as well when reconstructing the cloth texture.
    from props import TOYS
    for _, (x, y, right, bottom), _, _ in TOYS:
        corners = np.float32([[[x, y], [right, y], [right, bottom], [x, bottom]]])
        polygon = cv2.perspectiveTransform(corners, Hto)[0]
        mark = np.zeros_like(mov)
        cv2.fillConvexPoly(mark, polygon.round().astype('int32'), 255)
        prop |= mark > 0
    valid = filled & cloth & ~prop & (mov < 5) & (outer.mean(2) > 47)
    # Estimate both plaid periods from unoccluded pixels.

    def shift(dx, dy):
        x0 = max(0, -dx)
        x1 = min(W, W - dx)
        y0 = max(0, -dy)
        y1 = min(H, H - dy)
        a = (slice(y0, y1, 3), slice(x0, x1, 3))
        b = (slice(y0 + dy, y1 + dy, 3), slice(x0 + dx, x1 + dx, 3))
        ok = valid[a] & valid[b]
        if ok.sum() < 100:
            return 1000.0
        dif = outer[a].astype('f') - outer[b]
        return np.mean(np.minimum(np.abs(dif[ok]), 30))
    u = min(((dx, dy) for dx in range(128, 141, 2) for dy in range(-5, 5, 2)), key=lambda k: shift(*k))
    v = min(((dx, dy) for dx in range(-3, 6, 2) for dy in range(154, 170, 2)), key=lambda k: shift(*k))
    # A robust color estimate for each location within one repeat rejects
    # partial shadows and toy edges in candidate source patches.
    basis = np.array([u, v], float)
    uv = np.stack([gx, gy], axis=-1) @ np.linalg.inv(basis)
    sx, sy = (136, 162)
    ly, lx = np.mgrid[:sy, :sx]
    unit = np.stack([lx / sx, ly / sy], axis=-1)
    tiles = []
    for i in range(-1, 10):
        for j in range(-1, 7):
            q = ((unit + [i, j]) @ basis).astype('f')
            ok = cv2.remap(valid.astype('uint8'), q, None, cv2.INTER_NEAREST) > 0
            if ok.any():
                tiles.append(np.where(
                    ok[:, :, None], cv2.remap(outer, q, None, cv2.INTER_LINEAR), np.nan
                ).astype('f'))
    if tiles:
        template = np.nanmedian(np.stack(tiles), axis=0)
    else:
        template = np.broadcast_to(np.median(im,axis=(0,1)),(sy,sx,3)).copy()
    template = np.nan_to_num(template, nan=130.0).astype('f')
    periodic = cv2.remap(
        template, (uv % 1 * [sx, sy]).astype('f'), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
    )
    safe = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
    acc = np.zeros((H, W, 3), np.float32)
    weight = np.zeros((H, W), np.float32)
    for i, j in sorted(
        ((i, j) for i in range(-7, 8) for j in range(-5, 6) if i or j), key=lambda q: q[0] ** 2 + q[1] ** 2
    ):
        dx = i * u[0] + j * v[0]
        dy = i * u[1] + j * v[1]
        x0 = max(0, -dx)
        x1 = min(W, W - dx)
        y0 = max(0, -dy)
        y1 = min(H, H - dy)
        if x0 >= x1 or y0 >= y1:
            continue
        a = np.s_[y0:y1, x0:x1]
        b = np.s_[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        w = np.clip(safe[b] / 17, 0, 1) / (i * i + j * j) ** 2
        w *= np.exp(-np.max(np.abs(outer[b] - periodic[b]), axis=-1) / 16.0)
        acc[a] += outer[b] * w[:, :, None]
        weight[a] += w
    guess = (acc + periodic * 0.35) / (weight[:, :, None] + 0.35)
    bad = weight < 1e-07
    if bad.any() and not bad.all():
        guess[bad] = guess[tuple(distance_transform_edt(
            bad, return_distances=False, return_indices=True
        )[:, bad])]
    guess = np.clip(guess, 0, 255).astype('uint8')
    tablecloth = guess.copy()
    alpha = np.clip(safe / 12, 0, 1)[:, :, None]
    tablecloth = (tablecloth * (1 - alpha) + outer * alpha).astype('uint8')
    back = cv2.warpPerspective(tablecloth, np.linalg.inv(Hto), (640, 480), borderMode=cv2.BORDER_REPLICATE)
    incloth = cv2.warpPerspective(cloth.astype('f'), np.linalg.inv(Hto), (640, 480))
    incloth = cv2.GaussianBlur(incloth, (0, 0), 1.8)
    # Continue the dark tray sides through the portions hidden by the hands.
    rows = np.arange(480)[:, None]
    cols = np.arange(640)[None, :]
    wall = np.empty_like(im)
    shade = 30 + 5 * np.cos(rows / 74) + 3 * np.cos(cols / 66)
    wall[:] = np.clip(shade[:, :, None] + np.array([-3, 0, 6]), 0, 255)
    replacement = back * incloth[:, :, None] + wall * (1 - incloth[:, :, None])
    alpha = cv2.GaussianBlur(moving.astype('f') / 255, (0, 0), 2.2)[:, :, None]
    plate = (replacement * alpha + im * (1 - alpha)).astype('uint8')
    return (plate, tablecloth)
