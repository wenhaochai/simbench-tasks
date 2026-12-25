import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
FLOOR = 0.008
CAM_R = Rotation.from_rotvec([2.4061, -0.8802, 0.1748]).as_matrix()
CAM_T = np.array([0.3235, -0.5617, 1.2046])
FOCAL = 368.72
CENTER = np.array([318.22, 184.55])
ORIGIN = -CAM_R.T @ CAM_T

def project(p):
    q = p @ CAM_R.T + CAM_T
    return q[..., :2] * (FOCAL / q[..., 2:]) + CENTER

def unproject(uv, z):
    d = np.r_[(uv - CENTER) / FOCAL, 1.0] @ CAM_R
    return ORIGIN + d * ((z - ORIGIN[2]) / d[2])

def yawrot(a):
    c, s = (np.cos(a), np.sin(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def ring(radius, z, n=64):
    a = np.arange(n) * 2 * np.pi / n
    return np.column_stack([radius * np.cos(a), radius * np.sin(a), np.full(n, z)])
# Radii and elevation of the outside of the vessel, then the handle's radial
# extent, width, upper and lower joints. Dimensions are in metres.
MUG_SHAPE = [0.0375, 0.0425, 0.095, 0.075, 0.02, 0.093, 0.008]

def cup_profile(shape):
    rb, rt, h = shape[:3]
    return [(rb - 0.002, 0.0), (rb, 0.002), (rt - 0.0007, h - 0.003), (rt, h - 0.001), (rt - 0.0005, h)]

def handle_outline(shape):
    rb, rt, h, ext, width, top, low = shape
    # The bent plastic strap starts just below the lip and returns to the heel.
    mid = 0.51 * h
    outer = np.array([[rt - 0.001, top], [ext - 0.002, top], [ext, top - 0.003], [ext - 0.001, mid], [ext - 0.009, 0.23 * h], [rb - 0.001, low]])
    inner = np.array([[rt - 0.001, top - 0.003], [ext - 0.005, top - 0.003], [ext - 0.003, top - 0.005], [ext - 0.004, mid], [ext - 0.012, 0.24 * h], [rb - 0.001, low + 0.005]])
    return (outer, inner)

def handle_parts(shape):
    o, i = handle_outline(shape)
    width = shape[4]
    for j in range(len(o)):
        if j < len(o) - 1:
            poly = np.array([o[j], o[j + 1], i[j + 1], i[j]])
        else:
            mid = 0.51 * shape[2]
            poly = np.array([[shape[0], mid + 0.0015], [i[3, 0], mid + 0.0015], [i[3, 0], mid - 0.0015], [shape[0], mid - 0.0015]])
        yield np.vstack([np.c_[poly[:, 0], np.full(4, y), poly[:, 1]] for y in [-width / 2, width / 2]])

def mug_parts(shape):
    return [np.concatenate([ring(rad, h) for rad, h in cup_profile(shape)])] + list(handle_parts(shape))

def mug_setup(mask, first=None, shape=MUG_SHAPE):
    yy, xx = np.where(mask)
    x0, x1 = (xx.min() - 4, xx.max() + 5)
    y0, y1 = (yy.min() - 4, yy.max() + 5)
    scale = 4
    H, W = (y1 - y0, x1 - x0)
    target = np.zeros((H, W), np.float32)
    target[yy - y0, xx - x0] = 1.0
    # Use partial pixel coverage for the fitted silhouette.
    buf = np.empty((H * scale, W * scale), np.uint8)
    parts = mug_parts(shape)
    pts = np.vstack(parts)
    groups = np.cumsum([len(p) for p in parts])[:-1]
    guess_uv = np.array([np.median(xx), np.median(yy)])
    xyz = unproject(guess_uv, FLOOR + shape[2] * 0.48)
    base = xyz[:2]

    # Resolve close silhouette fits using the bright circular lip and the
    # two long edges of the handle top, both visible from the high camera.
    if first is not None:
        image_gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(image_gray, 18, 38)
        edge_distance = cv2.distanceTransform(np.uint8(edges==0), cv2.DIST_L2, 5)
        rb,rt,h,outer,width,top,_ = shape
        radial = np.linspace(rt+.003,outer-.004,7)
        strap = [np.c_[radial,np.full(7,sign*width/2),np.full(7,top)] for sign in [-1,1]]
        features = np.vstack([ring(rt-.0004,h,48),*strap])

    def cost(x):
        xy = base + x[:2] * 0.01
        rotation = yawrot(x[2])
        pix = project(pts @ rotation.T + np.r_[xy, FLOOR])
        pix = np.int32(np.rint((pix - [x0, y0] + 0.5) * scale - 0.5))
        buf.fill(0)
        for p in np.split(pix, groups):
            cv2.fillConvexPoly(buf, cv2.convexHull(p), 255)
        diff = cv2.resize(buf, (W, H), interpolation=cv2.INTER_AREA) * (1 / 255.0) - target
        error = np.square(diff).sum()
        if first is not None:
            uv = project(features @ rotation.T + np.r_[xy,FLOOR]).astype(np.float32)
            distances = cv2.remap(edge_distance,uv[:,0,None],uv[:,1,None],cv2.INTER_LINEAR)
            error += .32*np.minimum(distances,2.5).sum()
        return error
    sols = []
    for angle in np.arange(12) * np.pi / 6:
        init = np.array([0.0, 0.0, angle])
        res = minimize(cost, init, method='Nelder-Mead', options={'initial_simplex': init + np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.18]]), 'maxiter': 68, 'xatol': 0.001})
        sols.append(res)
    res = min(sols, key=lambda s: s.fun)
    return (np.r_[base + res.x[:2] * 0.01, FLOOR + 0.00015], res.x[2])
# Dimensions recovered from the rack in the two distinct development layouts.
TREE_SIZE = 0.16
BASE_H = 0.012
POST_H = 0.36
POST_HALF = 0.0135
PEG_R = 0.006
PEG_ANGLE = -0.017
# Socket height, azimuth, horizontal length and rise to the center of the end.
BRANCHES = [(0.223, -np.pi / 2, 0.102, 0.025), (0.147, np.pi, 0.099, 0.035), (0.151, 0, 0.097, 0.028), (0.318, np.pi, 0.098, 0.024), (0.318, 0, 0.098, 0.024)]

def branch_axes():
    for z, angle, length, rise in BRANCHES:
        angle += PEG_ANGLE
        start = np.array([0, 0, z])
        end = start + [length * np.cos(angle), length * np.sin(angle), rise]
        yield (start, end)

def foot_ring(height):
    corner = 0.006
    pts = []
    for i in range(4):
        a = np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, 5)
        offset = np.sign([np.cos(a.mean()), np.sin(a.mean())]) * (TREE_SIZE / 2 - corner)
        pts.extend(np.c_[np.cos(a), np.sin(a)] * corner + offset)
    return np.c_[pts, np.full(len(pts), height)]

def post_ring(height):
    a = POST_HALF
    b = a - 0.0015
    perimeter = np.array([[a, b], [b, a], [-b, a], [-a, b], [-a, -b], [-b, -a], [b, -a], [a, -b]])
    return np.c_[perimeter, np.full(len(perimeter), height)]

def tree_setup(im):
    b, g, r = im.astype(float).transpose(2, 0, 1)
    wood = ((r > b + 27) & (g > b + 13) & (r > 115) & (r > g + 4)).astype(np.uint8)
    wood = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(wood, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    outline = max(contours, key=cv2.contourArea)
    points = outline[:, 0, :]
    bottom = points[:, 1].max()
    base_pixel = np.array([points[points[:, 1] > bottom - 4, 0].mean() + 3, bottom - 30])
    guess = unproject(base_pixel, FLOOR + BASE_H)
    left = max(0, points[:, 0].min() - 18)
    right = min(im.shape[1], points[:, 0].max() + 19)
    height = min(im.shape[0], bottom + 16)
    target = np.zeros((height, right - left), np.uint8)
    cv2.drawContours(target, [outline], 0, 1, -1, offset=(-left, 0))
    # The top of the foot is pale bamboo. Undo the plane homography before
    # measuring its center, since image-space centroids are perspective biased.
    pale = (g[:height, left:right] > 180) & (r[:height, left:right] > 200) & (r[:height, left:right] > b[:height, left:right] + 19)
    pale &= target.astype(bool)
    pale[:max(0, bottom - int((points[:, 0].max() - points[:, 0].min()) * 0.83))] = False
    islands = cv2.findContours(pale.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    foot_center = None
    if islands:
        top = max(islands, key=cv2.contourArea)[:, 0, :] + [left, 0]
        if len(top) >= 4:
            top_xy = np.float32([unproject(pixel, FLOOR + BASE_H)[:2] for pixel in top])
            center, size, _ = cv2.minAreaRect(top_xy)
            if min(size) > 0.65 * TREE_SIZE and max(size) < 1.4 * TREE_SIZE:
                foot_center = np.array(center)
                guess[:2] = foot_center
    # Project convex pieces at twice the resolution to register the static
    # stand, including its pegs, against the partial-pixel boundary.
    parts = [np.vstack([foot_ring(0), foot_ring(BASE_H)]), np.vstack([post_ring(BASE_H), post_ring(POST_H)])]
    for start, end in branch_axes():
        axis = end - start
        tangent = np.array([-axis[1], axis[0], 0])
        tangent /= np.linalg.norm(tangent)
        basis = np.stack([tangent, np.cross(tangent, axis) / np.linalg.norm(axis)])
        cross_section = ring(PEG_R, 0, 16)[:, :2] @ basis
        parts.append(np.vstack([cross_section + start, 0.85 * cross_section + end]))
    vertices = np.vstack(parts)
    groups = np.cumsum([len(p) for p in parts])[:-1]
    buf = np.empty((2 * height, 2 * (right - left)), np.uint8)

    def cost(x):
        pos = np.r_[guess[:2] + x[:2] * 0.01, FLOOR]
        uv = project(vertices @ yawrot(x[2]).T + pos)
        pix = np.int32(np.rint(2 * (uv - [left, 0]) + 0.5))
        buf.fill(0)
        for piece in np.split(pix, groups):
            cv2.fillConvexPoly(buf, cv2.convexHull(piece), 255)
        coverage = cv2.resize(buf, target.shape[::-1], interpolation=cv2.INTER_AREA) / 255.0
        error = np.square(coverage - target).sum()
        if foot_center is not None:
            error += 330 * np.dot(x[:2], x[:2])
        return error
    starting_angles = np.arange(-4, 4) * np.pi / 4
    steps = np.array([[0, 0, 0], [0.9, 0, 0], [0, 0.9, 0], [0, 0, 0.08]])
    results = []
    for yaw in starting_angles:
        initial = np.array([0.0, 0.0, yaw])
        results.append(minimize(cost, initial, method='Nelder-Mead', options={'initial_simplex': initial + steps, 'maxiter': 100}))
    fit = min(results, key=lambda result: result.fun).x
    return (np.r_[guess[:2] + fit[:2] * 0.01, FLOOR], fit[2])
