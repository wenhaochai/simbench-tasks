"""Calibrated camera, Moss kinematics, and initial cabinet pose."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

# World in mm. +X to camera right, +Y depth, +Z up. Table at z=0.
r = np.pi/180
Z = np.array([0., 0., 1.])
f = 610.83
center = np.array([334.13, 234.74])
camR = cv2.Rodrigues(np.array([-1.113, .715, 0])*r)[0]
camP = np.array([0., 0., 97.405])


def project(X):
    d = (X-camP) @ camR.T
    h = d[..., [0, 2]]/d[..., 1:2]
    return center + [f, -f]*h*(1+.0422*(h*h).sum(axis=-1, keepdims=True))


def vec(a):
    return np.stack([np.cos(a), np.sin(a), a*0], axis=-1)


def rotate(a):
    return cv2.Rodrigues(np.array([0., 0., a]))[0]


def arm(q):
    # Axis centers, offsets and gains estimated from image correspondences.
    q = q.copy()
    q[:, :5] += (q[:, :5]-[45,90,50,90,-70])*[.005585,.043283,-.008314,.009963,-.00972]
    base, th, el, wr, ro, gr = q.T
    u = vec((56.182-base)*r)
    side = vec((-33.818-base)*r)

    def direction(a):
        return np.cos(a*r)[:, None]*u + np.sin(a*r)[:, None]*Z

    # Shoulder, elbow and wrist. Their pitch axes are parallel to side.
    S = np.array([112.664,583.075,99.591]) - u*3.682
    E = S + 140*direction(182.652-th) + 2.946*side
    T = E + 140.452*direction(189.033-th+el) + .213*side
    D = direction(188.088-th+el+wr)
    P = direction(98.088-th+el+wr)
    R = (ro[:, None]+3.120)*r
    V = np.cos(R)*P - np.sin(R)*side
    W = np.sin(R)*P + np.cos(R)*side
    O = T + P*59.891 + side*14.805 + W*5.079

    # Fixed and moving jaws. The latter rotates about the pivot along W.
    J = O + D*135.63 - V*3.324
    pivot = J - D*88.35 + V*22.751
    G = gr[:, None]*r*1.222
    D2 = D*np.cos(G) + V*np.sin(G)
    V2 = V*np.cos(G) - D*np.sin(G)
    K = pivot + 88.35*D2 - 22.751*V2
    return S, E, T, side, O, D, V, W, J, pivot, K, D2, V2


def robot(d):
    q = np.column_stack([d['joints'], d['gripper']]).astype(float)
    if len(q) > 1:
        # Small encoder smoothing and a fixed camera to robot time offset.
        smooth = gaussian_filter1d(q, .47, axis=0, mode='nearest')
        q = CubicSpline(d['t'], smooth)(np.maximum(d['t'][0], d['t']-.055))
    return arm(q)


# Cabinet origin at the middle of the front lower edge. Rows follow the
# near and far edges of the lower blue drawer, then of the upper panel.
B = 119.
points = np.array([[0, -111, 12], [0, -111, 118], [0, 111, 12], [0, 111, 118],
                   [0, -110, 128], [0, -110, 236], [0, 110, 128], [0, 110, 236.]])


def fit_pose(im, mask, debug=False):
    """Fit planar translation and yaw to both sets of panel corners."""
    b, g, red = cv2.split(im.astype(float))
    blue = ((b-red > 66) & (g > 87) & (b-g > 9) & (g-red > 23)).astype(np.uint8)
    blue[:, 330:] = 0
    blue[400:] = 0

    def corners(a):
        y, x = np.where(a)
        p = np.stack([x, y], axis=1)
        directions = np.array([[-1,.8], [-1,-.7], [1,1], [1,-.7]])
        return p[(p @ directions.T).argmax(axis=0)]

    n, labels, stats, _ = cv2.connectedComponentsWithStats(blue)
    hi = corners(mask)
    if n > 1:
        lo = corners(labels == 1+np.argmax(stats[1:, 4]))
    else:
        lo = hi + [[-5,175], [-3,175], [-2,116], [-2,116]]
    # Offsets for inset faces, shadows, and truncated corner pixels.
    lo = lo + np.array([[-1,2], [-1,-3], [1,2], [1,-7]])
    hi = hi + np.array([[0,3], [-1,-2], [0,6], [2,-4]])

    def residual(p):
        uv = project(points @ rotate(p[2]).T + [*p[:2], 0])
        return np.r_[(uv[:4]-lo).ravel(), (uv[4:]-hi).ravel()*.8]

    a = least_squares(residual, [-160,520,0], loss='soft_l1', f_scale=2.).x
    if debug:
        print(lo, hi, np.round(residual(a), 2), a)
    return a
