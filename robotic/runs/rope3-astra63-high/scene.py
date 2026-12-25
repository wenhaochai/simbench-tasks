"""All distances are in millimetres. The origin is a corner of the sheet."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import cv2

class Camera:
    """Pinhole camera with first-order radial lens distortion."""
    def __init__(self):
        self.eye = np.array([-128.146, -238.636, 131.467])
        self.R = np.array([[.51144492, -.85903356, .0220328], [-.41221276, -.2677561, -.87085436], [.75399253, .43631184, -.49104709]])
        self.center = np.array([319.175, 279.355])
        self.f = 489.713
        self.k = -.1037
    def project(self, xyz):
        v = (xyz-self.eye)@self.R.T
        u = v[..., :2]/np.maximum(1, v[..., 2:])
        return self.center+u*(self.f*(1+self.k*np.sum(u*u, -1, keepdims=True)))
    def ray(self, p):
        v = (p-self.center)/self.f
        w = v
        for _ in range(7):
            w = v/(1+self.k*np.sum(w*w, -1, keepdims=True))
        return np.concatenate([w, np.ones_like(w[..., :1])], -1)@self.R
    def back(self, p, z):
        v = self.ray(p)
        return self.eye+v*((z-self.eye[2])/np.minimum(-.04, v[..., 2:]))

base = np.array([122.804, 153.528, 0.])

def motion(d, dt=-.53):
    """Resample the recorded servo angles at the camera exposure times."""
    t = d['t']
    q = np.c_[d['joints'], d['gripper']]
    return CubicSpline(t, q)(np.clip(t+dt*.1, t[0], t[-1])) if len(t) > 1 else q

def fk(q, offset=(0, 0, 0, 0, 0)):
    """SO-100 forward kinematics. Arm plane coordinates use a complex pair
    (radial distance, height). The wrist roll rotates the gripper about F.
    """
    a, b, c, w, r = np.deg2rad(q[:, :5]+[-.209, -3.342, -3.813, -.628, 2.468]+np.array(offset)).T
    r += np.pi/2
    D = np.stack([-np.sin(a), -np.cos(a), a*0], 1)
    N = np.stack([np.cos(a), -np.sin(a), a*0], 1)
    Z = np.array([[0., 0, 1.]])
    shoulder = base+[0, -45.2, 119]+30.6*D
    l = (112.57-28j)*np.exp(1j*b)
    elbow = shoulder+l.real[:, None]*D+l.imag[:, None]*Z
    l = (134.9+5.2j)*np.exp(1j*(b-c))
    h = elbow+l.real[:, None]*D+l.imag[:, None]*Z
    p = b-c-w
    F = np.cos(p)[:, None]*D+np.sin(p)[:, None]*Z
    U = -np.sin(p)[:, None]*D+np.cos(p)[:, None]*Z
    S = np.cos(r)[:, None]*U+np.sin(r)[:, None]*N
    return h, np.stack([F, S, np.cross(F, S)], axis=1), shoulder, elbow, N

knots = [2, 6, 20, 24]
n = 27

def initial(img, mask, ds=7.7):
    # Locate the dark slider and infer two branches in the plane of the paper.
    cam = Camera()
    pix = np.argwhere(mask)[:, ::-1]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    black = (gray < 78)&mask
    nc, labels, stats, centroids = cv2.connectedComponentsWithStats(black.astype(np.uint8))
    if nc > 1 and stats[1:, 4].max() > 12:
        center = centroids[1+stats[1:, 4].argmax()]
        ext = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        nc, labels, stats, centroids = cv2.connectedComponentsWithStats((ext&(gray < 72)).astype(np.uint8))
        if nc > 1:
            # Prefer components which overlap the actual masked material.
            overlap = np.bincount(labels[black], minlength=nc)
            best = 1+np.argmax(overlap[1:])
            if overlap[best]>8:
                center = centroids[best]
        # The dark material forms a crescent around the cord.
        w = pix[np.sum((pix-center)**2, 1) < (np.sqrt(stats[best, 4] if nc > 1 else 400)*.74)**2]
        if len(w):
            center = .65*center+.35*w.mean(0)
    else:
        dist = cv2.distanceTransform(mask.astype('uint8'), 2, 5)
        center = np.array(np.unravel_index(dist.argmax(), dist.shape))[::-1]
    world = cam.back(pix, 8)[:, :2]
    anchor = cam.back(center, 10.7)[:2]
    delta = world-anchor
    rad = np.linalg.norm(delta, axis=1)
    u = delta[rad >= np.percentile(rad, 90)].mean(0)
    phi = np.arctan2(u[1], u[0])
    v = delta[(delta@u < 0)&(rad > np.percentile(rad, 35))]
    if len(v)<20:
        v = delta[delta@u < 0]
    psi = np.arctan2(*(-v.mean(0))[::-1]) if len(v) > 5 else phi
    psi = phi+np.angle(np.exp(1j*(psi-phi)))
    slots = np.arange(26)+.5
    # Fit a low-dimensional bend profile and bead coordinate to the observed silhouette.
    nodes = np.array([1, 4, 6, 9, 15, 19, 21, 25])
    basis = np.stack([np.interp(slots, nodes, row) for row in np.eye(len(nodes))], 1)
    radii = np.array([5, 5, 7.5, 4, 3.4, 4, 7.5]+[3.4]*13+[7.5, 4, 3.4, 4, 7.5, 5, 5, 10.5])
    points = pix[np.linspace(0, len(pix)-1, min(len(pix), 550)).astype(int)]
    tree = cKDTree(points)
    def model(x):
        ang = basis@x[3:]
        s = x[2]
        j = int(s)
        z = 7.7+3.*np.exp(-((np.arange(n)-s)/3.8)**2)
        lens = np.sqrt(ds**2-np.diff(z)**2)
        xy = np.vstack(([0, 0], np.cumsum(lens[:, None]*np.stack((np.cos(ang), np.sin(ang)), 1), 0)))
        xy += x[:2]-(xy[j]+(s-j)*(xy[j+1]-xy[j]))
        return np.vstack([np.c_[xy, z], np.r_[x[:2], 10.7]])
    def cost(x):
        X = model(x)
        uv = cam.project(X)
        depth = (X-cam.eye)@cam.R[2]
        rr = radii*cam.f/np.maximum(80, depth)
        from scipy.spatial.distance import cdist
        a = cdist(points, uv)-rr
        residual = np.maximum(0, a.min(1)+1.2)
        reverse = tree.query(uv)[0]
        return np.r_[residual, reverse*4, (uv[-1]-center)*6, np.diff(x[3:])*32, (x[2]-7.5)*6]
    x0 = np.r_[anchor, 7.51, [psi]*3, [phi]*5]
    bounds = np.r_[35, 35, 11, [2.5]*8]
    lo = x0-bounds
    lo[2] = 7.5
    candidates = [x0, np.r_[anchor, 7.51, [psi]*4, [phi]*4]]
    # In some initial configurations the slider is well away from either stop.
    # Include starts in the interior so knots with similar silhouettes are not confused.
    for u0 in [9.7, 12.5, 15.1]:
        candidates.append(np.r_[anchor, u0, np.linspace(psi, phi, 8)])
    if abs(psi-phi) > 1.5 or np.percentile(rad, 95) < 100:
        candidates += [np.r_[anchor, 11, [phi]*8]]
    sol = min([least_squares(cost, x, bounds=(lo, x0+bounds), max_nfev=35, loss='soft_l1', f_scale=5) for x in candidates], key=lambda s:s.cost)
    return model(sol.x), sol.x[2]
