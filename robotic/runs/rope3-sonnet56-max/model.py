"""Calibrated camera and SO-100 kinematics of the recorded scene (fitted on the dev videos)."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator

# camera (base frame -> camera frame), pinhole with two radial terms
RVEC = np.array([1.784012, -1.021173, 0.696363])
TVEC = np.array([-0.211452, -0.060209, 0.428034])
FOCAL, K1, K2 = 501.56298, -0.155303, -0.003052
CX, CY = 320.0 - 0.324218, 240.0 - 7.628421
RMAT = Rotation.from_rotvec(RVEC).as_matrix()
CAM_CENTRE = -RMAT.T @ TVEC
CAM = np.r_[RMAT.ravel(), TVEC, FOCAL, K1, K2, CX, CY]

# joint zero corrections (rad) and small model errors (joint scale, link lengths, pan axis)
DELTA = np.array([-0.000008, -0.065907, 0.005855, 0.052142])
EX = np.array([-0.002412, 0.007565, -0.001216, -0.007222, -0.001273, 0.003138, 0.00432, 0.002893, -0.004297, 0.0])
ROLL0 = 1.610442           # wrist roll zero
TAU = -0.051669            # video frame i shows the joints at t[i] + TAU
JAW_PIVOT = (-0.074824, 0.017788)   # moving jaw axis in the tool (a, o) plane
JAW_K = 0.007129           # rad of jaw angle per unit of recorded gripper value
JAW_PHI0 = 0.149335
# visual marks on the jaws in the tool frame (a, o, l)
F_APEX, F_BASE = (-0.003316, -0.019554, 0.005198), (-0.044958, -0.028604, 0.007872)
M_APEX, M_BASE = (0.064715, -0.032915, 0.001506), (0.029314, -0.011222, 0.004891)   # relative to the pivot, at phi = 0

# jaw cross sections in the tool (a, o) plane, moving jaw at gripper value 0
# fixed: tip outer, tip inner, base inner, base outer;  moving: tip inner, tip outer, base outer, base inner
JAW_FIXED = ((0.0088, -0.0203), (0.0113, -0.0150), (-0.046, -0.0219), (-0.046, -0.0379))
JAW_MOVING = ((0.0121, -0.0121), (0.0096, -0.0068), (-0.046, 0.0192), (-0.046, 0.0037))
BODY_O = -0.0055           # sideways position of the gripper housing

# letter paper lying on the table
PAPER_POSE = (-0.120725, -0.14736, -1.596525)   # x, y, yaw of one corner
PAPER_W, PAPER_L = 0.2159, 0.2794
TABLE_Z = -0.010918
TABLE_TILT = np.array([0.012906, -0.012659])


def table_z(x, y):
    return TABLE_Z + TABLE_TILT[0] * x + TABLE_TILT[1] * (y + 0.27)


def project(X):
    q = np.asarray(X) @ RMAT.T + TVEC
    xy = q[..., :2] / q[..., 2:3]
    r2 = np.minimum((xy ** 2).sum(-1, keepdims=True), 1.6)
    return xy * (1 + K1 * r2 + K2 * r2 * r2) * FOCAL + np.array([CX, CY])


def rays(px):
    """unit-depth viewing rays (base frame) of pixels"""
    q = (np.asarray(px, float) - [CX, CY]) / FOCAL
    x = q.copy()
    for _ in range(40):
        r2 = np.minimum((x ** 2).sum(-1, keepdims=True), 1.6)
        x = q / (1 + K1 * r2 + K2 * r2 * r2)
    return np.concatenate([x, np.ones(x.shape[:-1] + (1,))], -1) @ RMAT


def backproject(px, height=0.0, dz=0.0):
    """points where the pixel rays meet the plane `height` above the table (dz shifts the table)"""
    d = rays(px)
    n = np.array([-TABLE_TILT[0], -TABLE_TILT[1], 1.0])
    off = TABLE_Z + dz + TABLE_TILT[1] * 0.27 + np.asarray(height)
    s = (off - n @ CAM_CENTRE) / (d @ n)
    return CAM_CENTRE + np.asarray(s)[..., None] * d


def chain(joints):
    """joints in degrees, (T,5) -> pan angle, the three pitch angles and the roll"""
    q = np.deg2rad(np.atleast_2d(joints)) * np.r_[1 + EX[:4], 1]
    th0 = -q[:, 0] - np.pi / 2 + DELTA[0]
    t1 = q[:, 1] - 0.243784 + DELTA[1]
    t2 = q[:, 1] - q[:, 2] + 0.038525 + DELTA[1] + DELTA[2]
    t3 = q[:, 1] - q[:, 2] - q[:, 3] + DELTA[1] + DELTA[2] + DELTA[3]
    return th0, t1, t2, t3, q[:, 4] + ROLL0


def frames(joints):
    """joint pivots and the tool frame (hand point, a: along the fingers, o: jaw opening, l = a x o)"""
    th0, t1, t2, t3, t4 = chain(joints)
    c, s, Z = np.cos(th0), np.sin(th0), np.zeros_like(th0)
    radial = np.stack([c, s, Z], 1)
    lat = np.stack([-s, c, Z], 1)
    up = np.array([0, 0, 1.0])
    pan = np.array([0, -0.0452, 0.0]) + lat * EX[8]
    d = lambda t: radial * np.cos(t)[:, None] + up * np.sin(t)[:, None]
    shoulder = pan + radial * (0.0306 + EX[4]) + up * 0.119
    elbow = shoulder + d(t1) * (0.116 + EX[5])
    wrist = elbow + d(t2) * (0.135 + EX[6])
    hand = wrist + d(t3) * (0.1601 + EX[7])
    a = d(t3)
    n1 = -radial * np.sin(t3)[:, None] + up * np.cos(t3)[:, None]
    o = np.cos(t4)[:, None] * n1 + np.sin(t4)[:, None] * lat
    l = np.cross(a, o)
    return dict(pan=pan, radial=radial, lat=lat, shoulder=shoulder, elbow=elbow, wrist=wrist, hand=hand, a=a, o=o, l=l)


class Motion:
    """smooth interpolation of the recorded robot motion, on the video's clock"""

    def __init__(self, robot):
        t = np.asarray(robot['t'], float)
        self.t = t = np.maximum.accumulate(t - t[0])
        q = np.asarray(robot['joints'], float)
        g = np.asarray(robot['gripper'], float)
        keep = np.r_[True, np.diff(t) > 1e-6]  # a repeated time stamp would break the interpolation
        data = np.c_[q, g][keep]
        if len(data) > 1:
            self._f = PchipInterpolator(t[keep], data, axis=0)
        else:
            self._f = lambda x: np.repeat(data, len(np.atleast_1d(x)), 0)

    def __call__(self, times, tau=TAU):
        x = np.clip(np.asarray(times, float) + tau, self.t[0], self.t[-1])
        v = self._f(x)
        return v[:, :5], v[:, 5]

    def control(self, dt=0.005, tau=TAU):
        """rows of (hand, a, o, l, gripper) every dt, the input of the simulator"""
        n = int(np.ceil(self.t[-1] / dt)) + 3
        q, g = self(np.arange(n) * dt, tau)
        F = frames(q)
        return np.ascontiguousarray(np.c_[F['hand'], F['a'], F['o'], F['l'], g])
