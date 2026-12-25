"""Observation model for the color-keyed masks in the data."""
import numpy as np
import cv2
from scene import CAM, vertices, HEIGHT, RADIUS, PAD_DEPTH, PAD_THICKNESS


def polygon_distance(u, xy):
    # Signed distances to each edge, positive inside
    u = cv2.convexHull(u.astype('float32')).reshape(-1, 2)
    n = (np.roll(u, 1, 0) - u)[:, ::-1]*[-1., 1.]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return ((u*n).sum(1) - xy @ n.T).min(axis=1)


def shadow(p, tool):
    # Approximate fraction of overhead softbox covered by the motor housing
    return np.clip((.53 - np.linalg.norm((p - tool)[:2]))/.21, 0, 1)*np.clip(1. - (tool[2] - p[2] - .4)*.65, 0, 1)


def ray_box(o, d, center, size):
    bounds = (center - o)/d
    spread = np.abs(np.array(size)/d)
    near = (bounds - spread).max(1)
    far = (bounds + spread).min(1)
    return np.where(near <= far, near, np.inf)


def visibility(cam, xy, p, R, h, A, w):
    # Ray intersections with the prism and possible occluders.
    ray = np.c_[(xy - cam.pp)/cam.f, np.ones(len(xy))] @ cam.R
    n = np.arange(6)*np.pi/3
    N = np.vstack((np.c_[np.cos(n), np.sin(n), n*0], [0, 0, 1], [0, 0, -1])) @ R.T
    b = np.r_[np.full(6, RADIUS*np.sqrt(.75)), HEIGHT/2, HEIGHT/2] - N @ (cam.eye - p)
    dot = ray @ N.T
    near = np.where(dot < 0, b/(dot + 1e-12), -np.inf).max(1)
    o = (cam.eye - h) @ A
    d = ray @ A + 1e-12
    depth = ray_box(o, d, [0, 0, 1.08], [.50, .31, .43])
    a = PAD_THICKNESS*.5
    for side, gap in zip([-1, 1], w):
        depth = np.minimum(depth, ray_box(o, d, [side*(gap + a), 0, .18], [a, PAD_DEPTH*.5, .18]))
        depth = np.minimum(depth, ray_box(o, d, [side*(gap + .11), 0, .50], [.08, .13, .14]))
    return depth >= near - .02


def masks(sequence, initial):
    result = np.zeros((len(sequence), 224, 224), bool)
    corners = vertices()
    for k, (p, R, h, A, w) in enumerate(sequence):
        obj = corners @ R.T + p
        pts = CAM.project(obj)
        if k == 0:
            start = pts
        lo = np.maximum(0, np.floor(pts.min(0) - 6).astype(int))
        hi = np.minimum(224, np.ceil(pts.max(0) + [6, 14]).astype(int))
        x, y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
        x, y = x.ravel(), y.ravel()
        if not len(x):
            continue
        xy = np.c_[x, y]
        dark = shadow(p, h)
        visible = visibility(CAM, xy, p, R, h, A, w)
        # Reuse measured color key for the same projection in unchanged lighting.
        if k == 0 or (np.max(abs(pts - start)) < .1 and dark < .12):
            block = initial[y, x]
        else:
            ground = np.clip(1. - obj[:, 2].min()/.056, 0, 1)

            dist = polygon_distance(pts, xy)
            top = polygon_distance(pts[6:], xy)
            # The bright top can be orange, while its shadowed rear edge is dark.
            topface = (y < CAM.project(p)[1]) & (R[2, 2] > .8)
            edge = .12 - .52*ground + (.78 + .22*ground)*dark*topface
            block = (dist >= edge) & ~(topface & (top > 1.55 + dark*4))
            if ground > 0:
                # The segmentation includes part of the red specular reflection
                # just below the block, tapering out with distance on the table.
                reflection = CAM.project(obj*[1, 1, -1])
                mirror = polygon_distance(reflection, xy)
                dy = y - pts[:, 1].max()
                bleed = ground*(7.4 - 2.2*dark)
                block |= (mirror > 1.40 + .52*dy) & (dy < bleed) & (dy > -4)
        sub = block & visible
        # Include mixed edge pixels from the camera point spread function.
        tile = sub.reshape(*(hi - lo)[::-1]).astype('float32')
        if dark > .25 and min(tile.shape) > 3:
            value = cv2.GaussianBlur(tile, (5, 5), .91)
            sub = value.ravel() > .30
        result[k, y, x] = sub
    return result
