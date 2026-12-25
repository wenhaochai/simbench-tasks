"""World and image geometry. Coordinates are metres in the left base frame."""
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
ROOT = Path(__file__).resolve().parent
CAL = np.load(ROOT / 'camera.npy')
CAMERA = Rotation.from_rotvec(CAL[8:11]).as_matrix()
RIGHT = Rotation.from_euler('z', CAL[14]).as_matrix()
CORNERS = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
FACES = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])


def project(points):
    p = (points - CAL[5:8]) @ CAMERA.T
    uv = p[..., :2] / p[..., 2:3]
    return CAL[1:3] + CAL[0] * uv * (1 + CAL[4] * (uv * uv).sum(-1, keepdims=True))


def unproject(pixels, z):
    norm = (np.asarray(pixels) - CAL[1:3]) / CAL[0]
    uv = norm
    for i in range(5):
        uv = norm / (1 + CAL[4] * (uv * uv).sum(-1, keepdims=True))
    direction = np.column_stack((uv, np.ones(len(uv)))) @ CAMERA
    return CAL[5:8] + direction * ((z - CAL[7]) / direction[:, 2:3])


def tray(w, l, h):
    """Rectangular sections of a molded packing insert, relative to its bed center."""
    # Normalized bounds. Each section contributes its own mass and inertia.
    boxes = []

    def add(x0, x1, y0, y1, z0, z1):
        lo = np.array([x0 * w, y0 * l, z0 * h])
        hi = np.array([x1 * w, y1 * l, z1 * h])
        boxes.append(((lo + hi) / 2, (hi - lo) / 2))
    # The grooves on either side of the center have small through holes.
    add(-0.285, 0.285, -0.5, 0.5, 0, 0.63)
    for sign in [-1, 1]:

        def part(a, b, c, d, e, f):
            x0, x1 = sorted((sign * a, sign * b))
            add(x0, x1, c, d, e, f)
        part(0.285, 0.39, -0.5, -0.218, 0, 0.28)
        part(0.285, 0.39, -0.018, 0.5, 0, 0.28)
        part(0.39, 0.5, -0.5, 0.5, 0, 0.48)
        part(0.39, 0.5, -0.5, -0.074, 0.48, 1)
        part(0.39, 0.5, 0.057, 0.5, 0.48, 1)
        part(0.08, 0.39, -0.5, -0.398, 0.63, 1)
        part(0.285, 0.39, -0.5, -0.398, 0.28, 0.63)
    return np.array(boxes)


def corners(boxes):
    return boxes[:, 0, None] + boxes[:, 1, None] * CORNERS


def mask_polys(uv, shape, offset=np.zeros(2)):
    out = np.zeros(shape, np.uint8)
    for u in np.int32(np.round(uv - offset)):
        cv2.fillConvexPoly(out, cv2.convexHull(u), 1)
    return out


def rotation(yaw, roll=0.0):
    return Rotation.from_euler('z', yaw).as_matrix() @ Rotation.from_euler('y', roll).as_matrix()


def bed_origin(xy, bottom, R, verts):
    return np.array([xy[0], xy[1], bottom - (verts @ R[2]).min()])


def fit_start(mask, img, boxes, floor, standing=False, init=None):
    verts = corners(boxes)
    ys, xs = np.where(mask)
    lo = np.maximum([xs.min() - 35, ys.min() - 35], 0)
    hi = np.minimum([xs.max() + 36, ys.max() + 36], [mask.shape[1], mask.shape[0]])
    x0, y0 = lo
    x1, y1 = hi
    target = mask[y0:y1, x0:x1].astype(bool)
    crop = img[y0:y1, x0:x1]
    visible = crop.max(-1) > 79
    roll = np.pi / 2 if standing else 0.0
    base = rotation(0, roll)
    turned = verts @ base.T
    h = np.ptp(turned[..., 2])
    plane = floor + h * 0.72
    pts = unproject(np.c_[xs, ys], plane)[:, :2]
    ctr = np.mean(pts, axis=0)
    ctr -= ((turned[..., 0].max() + turned[..., 0].min()) * 0.5, 0)

    def cost(q):
        R = rotation(q[2], roll)
        p = bed_origin(q[:2], floor, R, verts)
        uv = project(verts @ R.T + p)
        m = mask_polys(uv, target.shape, lo).astype(bool)
        return np.count_nonzero(target & ~m) + np.count_nonzero(m & ~target & visible)
    # The two dark slots in the foam resolve the orientation of its nearly
    # square outline when the fingers hide a corner. Check the spacing and
    # alignment against the molded insert before using a pair of slot marks.
    inside = cv2.erode(mask.astype('uint8'), np.ones((5, 5), np.uint8)).astype(bool)
    candidates = inside & (img.max(2) < 184) & (img[:, :, 2].astype(float) > 0.78 * img[:, :, 0])
    marks = []
    for cont in cv2.findContours(candidates.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(cont)
        mom = cv2.moments(cont)
        if 13 < area < 310:
            marks.append([mom['m10'] / mom['m00'], mom['m01'] / mom['m00']])
    dims = np.ptp(verts.reshape(-1, 3), axis=0)
    pair = None
    quality = 0.16
    if len(marks) > 1 and (not standing):
        pts3 = unproject(marks, floor)[:, :2]
        for i, a in enumerate(pts3):
            for b in pts3[i + 1:]:
                dx = b - a
                err = abs(np.linalg.norm(dx) / (0.652 * dims[0]) - 1.0)
                if err < quality:
                    pair = (a, b)
                    quality = err
    def refine(center, angle):
        q = np.r_[center, angle]
        increments = np.vstack((np.zeros(3), np.diag([.018, .018, .095])))
        for step in (1., .33, .11):
            q = minimize(cost, q, method='Nelder-Mead', options={
                'initial_simplex': q+increments*step, 'xatol': .00015,
                'maxiter': 100}).x
        return q

    if init is not None:
        return refine(init[:2], init[2])
    if pair is not None:
        a, b = pair
        yaw = np.arctan2((b-a)[1], (b-a)[0])
        center = (a+b)*.5
        candidates = []
        for angle in (yaw, yaw+np.pi):
            approx = center+rotation(angle)[:2,1]*dims[1]*.109
            candidates.append((cost(np.r_[approx,angle]), approx, angle))
        _, approx, angle = min(candidates,key=lambda item:item[0])
        q = refine(approx,angle)
        if cost(q)<target.sum()*.10:
            return q

    # A hidden or shadowed slot can leave several equally plausible rotations
    # of the nearly square silhouette. Test them against the molded rail edges.
    grid = np.arange(-np.pi,np.pi,.095)
    starts = []
    for sector in np.array_split(grid,4):
        angle = min(sector,key=lambda a:cost(np.r_[ctr,a]))
        starts.append(refine(ctr,angle))
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray,(3,3),.7),28,75)
    dist = cv2.distanceTransform(1-(edges>0).astype('uint8'),cv2.DIST_L2,3)
    points = []
    for sign in (-1,1):
        for x, z in ((.39,1.),(.285,.63)):
            for y in np.linspace(-.36,.46,15):
                if x<.39 or abs(y)>.085:
                    points.append([sign*x*dims[0],y*dims[1],z*dims[2]])
        for x in np.linspace(.11,.36,9):
            points.append([sign*x*dims[0],-.398*dims[1],dims[2]])
    points = np.asarray(points)
    def appearance(q):
        r = rotation(q[2],roll)
        origin = bed_origin(q[:2],floor,r,verts)
        uv = np.rint(project(points@r.T+origin)).astype(int)
        x = np.clip(uv[:,0],0,img.shape[1]-1)
        y = np.clip(uv[:,1],0,img.shape[0]-1)
        visible = img[y,x].max(1)>90
        edge_error = np.minimum(8.,dist[y,x][visible]).mean() if visible.any() else 8.
        return cost(q)+55.*edge_error
    return min(starts,key=appearance)


def relief(boxes, width, height, inset, rise):
    # Molded lower edges of the insert are recessed. Approximate the draft
    # on either side of the bed by a set of contiguous rectangular sections.
    result = []
    edges = np.unique(np.r_[-width / 2, np.linspace(-0.5 * width, -0.5 * width + inset, 5), np.linspace(0.5 * width - inset, 0.5 * width, 5), width / 2])
    for p, h in boxes:
        low = p - h
        high = p + h
        for u, v in zip(edges[:-1], edges[1:]):
            a = max(u, low[0])
            b = min(v, high[0])
            if b - a < 1e-08:
                continue
            z = max(low[2], rise * np.clip((abs((a + b) * 0.5) - (0.5 * width - inset)) / max(1e-08, inset), 0, 1))
            if high[2] - z < 1e-08:
                continue
            lo = np.array([a, low[1], z])
            hi = np.array([b, high[1], high[2]])
            result.append([(lo + hi) * 0.5, (hi - lo) * 0.5])
    return np.array(result)
