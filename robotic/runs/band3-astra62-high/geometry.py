import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

# Frame of the arm base, in metres. The image is radially distorted.
F = 726.815
CENTER = np.array([285.333, 259.069])
K1 = -.488666
EYE = np.array([.286087, .025008, .410659])
ROT = Rotation.from_rotvec([-.059819, .080817, .131310]).as_matrix() @ np.array(
    [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
)
UP = np.array([0., 0., 1.])
A = np.array([.993804, .111146, 0.])
B = np.cross(UP, A)
FLOOR = -.053
BASE = np.array([.361173, .029635, FLOOR])  # Centre of the floor-wall joint
WIDTH = .293925
LENGTH, CAP_LEN = .058865, .010414
CAP_RADIUS, STEM_RADIUS = .015503, .009796
PEGS = BASE + np.outer([-.078060, -.031294, .056744], B) + np.outer([.069881, .155787, .122636], UP)
# Refine the three post heights along the rays through the observed end faces.
front = PEGS - A * LENGTH
height_scale = np.array([0.973, 0.85, 0.825])
scale = (FLOOR + (PEGS[:, 2] - FLOOR) * height_scale - EYE[2]) / (PEGS[:, 2] - EYE[2])
PEGS = EYE + (front - EYE) * scale[:, None] + A * LENGTH


class Camera:
    def __init__(self, eye=EYE, rot=ROT, f=F, center=CENTER, k=K1):
        self.eye, self.rot, self.f, self.center, self.k = eye, rot, f, center, k

    def view(self, x):
        return (x - self.eye) @ self.rot.T

    def project(self, x):
        v = self.view(x)
        q = v[..., :2] / np.maximum(v[..., 2:], .001)
        # Extend the lens map monotonically beyond the calibrated field.
        r2 = np.sum(q*q, axis=-1, keepdims=True)
        return self.center + self.f*q*(1 + self.k*np.minimum(.38, r2))

    def rays(self, uv):
        xy = (uv - self.center)/self.f
        q = xy.copy()
        for _ in range(12):
            q = xy/(1 + self.k*np.minimum(.38, (q*q).sum(-1, keepdims=True)))
        return np.concatenate([q, np.ones((*q.shape[:-1], 1))], axis=-1) @ self.rot

    def at_z(self, uv, z):
        ray = self.rays(uv)
        return self.eye + ray*((z - self.eye[2])/ray[..., 2])[..., None]


CAM = Camera()


def normalize(x):
    return x / np.maximum(1e-10, np.linalg.norm(x, axis=-1, keepdims=True))


def forward_kinematics(q):
    yaw, pitch, elbow, wrist, roll = np.deg2rad(q).T
    radial = np.stack([np.cos(yaw), -np.sin(yaw), yaw*0], -1)
    side = np.cross(UP, radial)

    def link(angle):
        along = radial*np.cos(angle)[:, None]
        along[:, 2] = -np.sin(angle)
        return along, np.cross(along, side)

    shoulder = np.array([.038835, 0, .1166]) + radial*.0304 - side*.00018
    upper, up = link(pitch)
    elbow_origin = shoulder + upper*.028 + up*.11257
    forearm, fore_up = link(pitch + elbow)
    wrist_origin = elbow_origin + forearm*.13490 + fore_up*.0052
    hand_axis, hand_up = link(pitch + elbow + wrist)
    hand_side = side*np.cos(roll)[:, None] - hand_up*np.sin(roll)[:, None]
    hand_rot = np.stack([hand_axis, hand_side, np.cross(hand_axis, hand_side)], -1)
    hand = wrist_origin + hand_rot @ np.array([.15923, -.0008, .01198])
    return (hand, hand_rot, wrist_origin, elbow_origin, shoulder,
            np.stack([forearm, side, fore_up], -1), np.stack([upper, side, up], -1))


def transforms(data):
    times = data['t']
    exposure = times - .05687
    joints = np.stack([np.interp(exposure, times, series) for series in data['joints'].T], axis=1)
    measured = np.stack([np.interp(exposure, times, series) for series in data['hand'].T], axis=1)
    grip = np.interp(exposure, times, data['gripper'])
    nominal = forward_kinematics(joints)[0]
    corrected = joints + [0, .31072, -5.34747, 2.12468, 0]
    hand, rotation, wrist, elbow, shoulder, forearm, upper = forward_kinematics(corrected)
    delta = measured - nominal
    return hand + delta, rotation, grip, wrist + delta, elbow, shoulder, forearm, upper


def initial_band(mask, n=64):
    y, x = np.where(mask)
    points = np.stack([x, y], 1)
    center = (points.min(0) + points.max(0))/2
    angles = np.arctan2(y - center[1], x - center[0])
    radius = np.linalg.norm(points - center, axis=1)
    count = 360
    bins = np.round(angles*count/(2*np.pi)).astype(int) % count
    low = np.array([np.min(radius[bins == i], initial=9999.) for i in range(count)])
    high = np.array([np.max(radius[bins == i], initial=-1.) for i in range(count)])
    known = high > 0

    def interpolate(values, sigma):
        curve = np.interp(np.arange(count), np.flatnonzero(known), values[known], period=count)
        return gaussian_filter1d(curve, sigma, mode='wrap')

    middle = interpolate((low + high)/2, 1.4)
    diameter = interpolate(high - low + 1.3, 1.3)
    phi = np.arange(count)*2*np.pi/count
    rays = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    uv = center + rays*middle[:, None]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.roll(uv, -1, axis=0) - uv, axis=1))]
    sample = np.interp(np.arange(n)*arc[-1]/n, arc, np.arange(count + 1))

    def resample(vertices):
        return np.stack([np.interp(sample, np.arange(count), a, period=count) for a in vertices.T], axis=-1)

    c = resample(uv)
    inside = resample(center + rays*(middle - diameter*.5)[:, None])
    outside = resample(center + rays*(middle + diameter*.5)[:, None])
    tangent = normalize(np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0))
    normal = tangent[:, [1, 0]]*[1, -1]
    thickness = np.maximum(1., ((outside - inside)*normal).sum(1))
    width = 0.0108

    # Find the inclination whose projection matches the two material edges.
    middle_world = CAM.at_z(c, FLOOR + .004)
    tangent = normalize(np.roll(middle_world, -1, 0) - np.roll(middle_world, 1, 0))
    outward = normalize(np.cross(UP, tangent))
    outward *= np.sign(np.sum((CAM.project(middle_world + outward*.001) - c)*normal, axis=1))[:, None]
    theta = np.linspace(-.55, 1.57, 100)
    directions = outward[:, None, :]*np.sin(theta)[None, :, None] + UP*np.cos(theta)[None, :, None]
    base = middle_world[:, None, :]
    projected = CAM.project(base + .5*width*directions) - CAM.project(base - .5*width*directions)
    apparent = (projected*normal[:, None, :]).sum(2)
    error = abs(apparent - np.maximum(.3, thickness - 1.3)[:, None])
    angle = gaussian_filter1d(theta[error.argmin(axis=1)], 1.0, mode='wrap')
    across = outward*np.sin(angle)[:, None] + UP*np.cos(angle)[:, None]
    real_width = np.maximum(width, np.minimum(.015, width*thickness/np.maximum(1, apparent.max(1))))
    half = across*real_width[:, None]/2
    middle_world = CAM.at_z(c, FLOOR + .0009 + half[:, 2])
    return np.stack([middle_world - half, middle_world, middle_world + half], axis=1)
