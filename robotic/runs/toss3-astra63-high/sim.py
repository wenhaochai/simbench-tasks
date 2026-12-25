"""SO-100 and blocks simulator. See NOTES.md for units and calibration."""
import os
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
import argparse
import ctypes as ct
from pathlib import Path
import numpy as np
import cv2
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
cv2.setNumThreads(1)

# +X along the table away from the base, +Y away from the observer, +Z up
UNIT = np.array([[x, y, z] for z in (-.5, .5) for y in (-.5, .5) for x in (-.5, .5)])

def rot(axis, angle):
    return Rotation.from_euler(axis, np.asarray(angle)[..., None], degrees=True).as_matrix()

class Camera:
    def __init__(self):
        self.f = 673.74
        self.center = np.array([311.53, 235.46])
        self.k = .031
        self.axes = Rotation.from_euler('xyz', [-2.675, 1.615, 1.312], degrees=True).as_matrix()[:, [0, 2, 1]]*[1, -1, 1]
        self.eye = np.array([225., 0., 0.])-self.axes @ np.r_[[137.285, 375.65]-self.center, self.f]/1.286

    def project(self, p, depth=False):
        xyz = (p-self.eye) @ self.axes
        v = xyz[..., :2]/xyz[..., 2:]
        xy = self.center+v*(self.f*(1+self.k*np.sum(v*v, -1, keepdims=True)))
        return np.concatenate([xy, xyz[..., 2:]], -1) if depth else xy

    def unproject(self, u, v, z):
        xy = ([u, v]-self.center)/self.f
        xy /= 1+self.k*(xy @ xy)
        ray = self.axes @ np.r_[xy, 1.]
        return self.eye+ray*((z-self.eye[2])/ray[2])


def fit_box(mask, cam, size, black=False):
    """Fit planar translation and yaw by contour distances to the projected hull."""
    contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]
    middle = contour.mean(0)
    clipped = (contour[:, 0] == 639) | (contour[:, 0] == 0) | (contour[:, 1] == 479)
    points = contour[~clipped]
    if len(points) < 8: points = contour
    def residual(p):
        x, y, yaw = p[:3]
        L = p[3] if black else size
        uv = cam.project((UNIT*L) @ rot('z', yaw).T+[x, y, L/2])
        hull = uv[cv2.convexHull(uv.astype('f'), returnPoints=False).ravel()]
        edges = np.roll(hull, -1, axis=0)-hull
        norm = edges[:, [1, 0]]*[1, -1]/np.linalg.norm(edges, axis=1, keepdims=True)
        signed = (points @ norm.T-(hull*norm).sum(-1)).max(-1)
        # The outline points are centres of pixels just inside the silhouette.
        res = signed+.45
        if black: res = np.r_[res, (L-size)*2]
        return res
    xy = cam.unproject(*middle, size*.5)[:2]
    options = []
    for yaw in (0, 28, -28):
        p0 = [*xy, yaw]+([size] if black else [])
        fit = least_squares(residual, p0, loss='soft_l1', f_scale=.8, max_nfev=60)
        options.append(fit)
    p = min(options, key=lambda item: item.cost).x
    return (*p[:2], (p[2]+45)%90-45, p[3] if black else size)


def scene(indir, cam):
    image = cv2.imread(str(indir/'first.png'))
    mask = cv2.imread(str(indir/'mask_cube.png'), 0)
    boxes = [fit_box(mask, cam, 30.)]
    # The dark block is separate from the arm and the much smaller table markings.
    dark = (image.max(axis=2) < 62).astype(np.uint8)
    dark[:300] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if x > 215 and area > 200 and 16 <= h <= 90 and 6 <= w <= 90 and area > .48*w*h:
            bx, by, yaw, length = fit_box((labels == i).astype('uint8'), cam, 22., True)
            boxes.append((bx, by, yaw, np.clip(length, 16., 26.)))
            break
    return image, boxes

# Calibration (degrees, mm, seconds). The servo readings represent the angle
# at the horn, with small zero offsets at each link.
class Params:
    shoulder = 1.81
    elbow = -4.59
    pitch = -0.1
    roll = .52
    base_z = 122.7
    # Joint readout to camera timing and Gaussian widths in video frames
    lag = 1.06
    lag_base = 1.0
    lag_grip = 1.65
    smoothing = 0.75
    grip_smoothing = 0.4
    # Hand geometry at a reference encoder reading, in the wrist frame
    pivot = 20.
    pad_x = -9.5
    pad_z = -167.25
    pad_y = -0.5
    width = 21.0
    gap = 27.9
    incline = 2.8
    gripper_scale = 1.266
    # Stiffness, damping and friction of a pad cell, then the table
    kn = 11000.0
    dn = 20.0
    kt = 900.0
    dtan = 6.0
    mu = 0.7
    kg = 1.8e6
    dg = 165.0
    mug = 0.114
    sub = 180


def sample_robot(record, p):
    t = record['t']
    j = np.column_stack([record['joints'], record['gripper']])
    # Encoder interpolation, also modeling limited bandwidth of the links.
    if len(j) == 1: return j
    smooth = gaussian_filter1d(j, p.smoothing, axis=0, mode='nearest')
    smooth[:, 5] = gaussian_filter1d(j[:, 5], p.grip_smoothing, mode='nearest')
    ti = np.linspace(t[0], t[-1], (len(t)-1)*p.sub+1)
    delays = [p.lag_base, p.lag, p.lag, p.lag, p.lag, p.lag_grip]
    return np.column_stack([CubicSpline(t, col)(np.clip(ti-delay/30, t[0], t[-1])) for col, delay in zip(smooth.T, delays)])


def kinematics(j, p):
    a, b, c, d, e, g = j.T
    R = rot('z', -a)
    upper = R @ rot('y', -(b-13.968+p.shoulder))
    fore = R @ rot('y', -(b-c+2.207+p.elbow))
    shoulder = R @ [30.6, 0, 0]+[45.2, 0, p.base_z]
    elbow = shoulder+116*upper[:, :, 0]
    wrist = elbow+135*fore[:, :, 0]
    pitch = R @ rot('y', -(b-c-d+p.pitch+90))
    hand = pitch @ rot('z', -(e+p.roll))
    # The jaw rotates about a hinge in the gripper housing. The reference
    # angle is a coordinate choice for measuring pad dimensions.
    moving = hand @ rot('y', -(g-16)*p.gripper_scale)
    hinge = wrist+hand @ [p.pivot, p.pad_y, -86]
    fixed_tip = wrist+hand @ [p.pad_x, p.pad_y, p.pad_z]
    moving_tip = hinge+moving @ [p.pad_x+p.gap-p.pivot, 0, p.pad_z+86]
    moving_pad = moving @ rot('y', -p.incline)
    return ((fixed_tip, hand), (moving_tip, moving_pad), (shoulder, upper), (elbow, fore),
            (wrist, pitch), (wrist, hand), (hinge, moving), (shoulder, R))


def pose(pos, r):
    return np.concatenate([pos, r.swapaxes(-2, -1).reshape(pos.shape[:-1]+(9,))], axis=-1)

def pads(p):
    # Integrate pressure over the inside surfaces and tapered backs of
    # the fingers. Contact quadrature nodes have a rounded footprint.
    finger = []
    radius = 2.4
    for side in [-1, 1]:
        cells = []
        for y in np.linspace(-p.width/2+radius, p.width/2-radius, 6):
            for z in np.linspace(radius, 62, 16):
                cells.append([side*radius, y, z, radius, 1])
            for z in np.linspace(9, 62, 12):
                w = min(14, 3+.41*z) if side == 1 else 4+.265*z
                cells.append([side*(w-radius), y, z, radius, .8])
        finger.append(cells)
    return np.array(finger)


def dynamics(boxes, j, p, sampling=1):
    """Integrate at 30*sub Hz. Sampling only sets how often we save a pose."""
    blocks = np.array([pose(np.array([x, y, L/2]), rot('z', angle)) for x, y, angle, L in boxes])
    half = np.array([L/2 for x, y, angle, L in boxes])
    # Approximate relative mass from surface area for the smaller block.
    mass = (half/half[0])**2
    fingers = np.stack([pose(*part) for part in kinematics(j, p)[:2]], axis=1)
    material = np.array([p.kn, p.dn, p.kt, p.dtan, p.mu, p.kg, p.dg, p.mug])
    nodes = pads(p)
    assert p.sub % sampling == 0
    stride = p.sub//sampling
    n = 1+(len(j)-1)//stride
    # C++ State layout is COM, basis vectors, linear velocity, angular velocity.
    states = np.empty((n, len(boxes), 18))
    solver = ct.CDLL(str(Path(__file__).with_name('physics.so'))).simulate
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    solver.argtypes = [ct.c_int, ct.c_int, ct.c_double, ptr, ct.c_int, ptr, ptr, ptr, ct.c_int, ptr, ptr, ptr]
    solver.restype = None
    solver(n, stride, 1/(30*p.sub), material, len(boxes), blocks, half, mass, nodes.shape[1], nodes, fingers, states)
    return states

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('IN', type=Path)
    parser.add_argument('OUT', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    from render import Draw, encode
    args.OUT.mkdir(parents=True, exist_ok=True)
    cam = Camera()
    p = Params()
    first, boxes = scene(args.IN, cam)
    with np.load(args.IN/'robot.npz') as record:
        j = sample_robot(record, p)
    sampling = 10 if args.render else 1
    states = dynamics(boxes, j, p, sampling)
    arm_frames = np.stack([pose(*part) for part in kinematics(j[::p.sub//sampling], p)], axis=1)
    renderer = Draw(p, boxes, cam)
    masks = np.array([renderer.mask(arm, state) for arm, state in zip(arm_frames[::sampling], states[::sampling])])
    np.savez_compressed(args.OUT/'masks.npz', cube=masks)
    if args.render:
        encode(args.OUT, states, arm_frames, cam, boxes, p, first, sampling)

if __name__ == '__main__': main()
