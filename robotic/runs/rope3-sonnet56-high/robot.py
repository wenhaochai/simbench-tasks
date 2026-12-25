"""Kinematics of the SO-100 arm and the calibrated camera (fitted on the three dev videos, see NOTES.md).

World frame of the simulator = table frame: z = height above the table, derived from the arm base frame.
The recorded robot motion only poses the robot bodies; nothing here knows about the rope."""
import json, os
import numpy as np, cv2

C = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'calib.json')))
H90 = np.pi / 2


def rx(a): return _rot(a, 0)
def ry(a): return _rot(a, 1)
def rz(a): return _rot(a, 2)


def _rot(a, ax):
    a = np.asarray(a, float)
    R = np.zeros(a.shape + (3, 3))
    i, j = [(1, 2), (2, 0), (0, 1)][ax]
    R[..., ax, ax] = 1
    R[..., i, i] = np.cos(a); R[..., j, j] = np.cos(a)
    R[..., i, j] = -np.sin(a); R[..., j, i] = np.sin(a)
    return R


# table plane in the arm base frame: z = a + b*x + c*(y+0.25)
_a, _b, _c = C['table']
_n = np.array([-_b, -_c, 1.0]); _n /= np.linalg.norm(_n)
_v = np.cross(_n, [0, 0, 1.0]); _s = np.linalg.norm(_v); _k = _v / max(_s, 1e-12)
_K = np.array([[0, -_k[2], _k[1]], [_k[2], 0, -_k[0]], [-_k[1], _k[0], 0]])
RT = np.eye(3) + _s * _K + (1 - _n[2]) * _K @ _K      # base -> table
P0 = np.array([0, -0.25, _a])


def base_to_table(p): return (np.asarray(p) - P0) @ RT.T
def table_to_base(p): return np.asarray(p) @ RT + P0


PIVOT = np.array([-0.0202, -0.0244, 0])                # moving jaw axis in the fixed jaw frame
BODIES = ['base', 'turret', 'upper', 'lower', 'wrist', 'fixed', 'moving']


def jaw_R(theta):
    """rotation of the moving jaw frame in the fixed jaw frame"""
    return ry(np.pi) @ rz(theta)


def _chain(J):
    q = np.radians(J); n = len(J)
    angles = [-q[:, 0], -q[:, 1], q[:, 2], q[:, 3], C['roll_sign'] * q[:, 4] + C['roll0']]
    d = C['links']
    steps = [((0, -0.0452, 0.0165), rx(H90), ry), ((0, 0.1025 + d[0], 0.0306 + d[1]), rx(H90), rx),
             ((0, 0.11257 + d[2], 0.028 + d[3]), rx(-H90), rx), ((0, 0.0052 + d[4], 0.1349 + d[5]), rx(-H90), rx),
             ((0, -0.0601, 0), ry(H90), ry)]
    R = np.tile(np.eye(3), (n, 1, 1)); p = np.zeros((n, 3)); out = [(R, p)]
    for (pos, fix, jr), a in zip(steps, angles):
        p = p + R @ np.array(pos); R = R @ fix @ jr(a); out.append((R, p))
    return out


def correct_joints(J):
    """recorded joint angles -> angles that fit what the camera sees (offsets, scale, gravity sag)"""
    J = np.asarray(J, float)
    J2 = J + np.array(C['joff']) + (J - np.array(C['jmid'])) * np.array(C['jscale'])
    q = _chain(J2)[-1][1]
    reach = np.hypot(q[:, 0], q[:, 1] + 0.0452) / 0.25
    J2 = J2.copy(); J2[:, 1] += C['sag'][0] * reach; J2[:, 3] += C['sag'][1] * reach
    return J2


def poses(joints, gripper):
    """joints (n,5) deg, gripper (n,) -> R (n,7,3,3), p (n,7,3) of all bodies in the table frame"""
    chain = _chain(correct_joints(joints))
    Rf, pf = chain[-1]
    theta = C['jaw'][0] + C['jaw'][1] * np.asarray(gripper, float) / 100
    Rm = Rf @ jaw_R(theta); pm = pf + Rf @ PIVOT
    R = np.stack([c[0] for c in chain] + [Rm], 1); p = np.stack([c[1] for c in chain] + [pm], 1)
    R = np.einsum('ij,nbjk->nbik', RT, R); p = base_to_table(p)
    return R, p


def resample(t, joints, gripper, times):
    """recorded motion at arbitrary times (s); the video runs C['lag'] frames against the joint log"""
    J = np.stack([np.interp(times, t, joints[:, k]) for k in range(5)], 1)
    return J, np.interp(times, t, gripper)


# ---------------------------------------------------------------- camera
_cam = np.array(C['cam'])
RVEC, TVEC = _cam[:3], _cam[3:6]
F, K1, K2, CX, CY = _cam[6:]
RCAM = cv2.Rodrigues(RVEC)[0]                     # base -> camera
CAM_R = RCAM @ RT.T                               # table -> camera
CAM_T = RCAM @ P0 + TVEC
CAM_POS = -CAM_R.T @ CAM_T


def to_camera(p): return np.asarray(p) @ CAM_R.T + CAM_T


def camera_to_pixels(c):
    x = c[..., 0] / c[..., 2]; y = c[..., 1] / c[..., 2]
    r2 = np.minimum(x * x + y * y, 1.5)
    s = 1 + K1 * r2 + K2 * r2 * r2
    return np.stack([F * x * s + CX, F * y * s + CY], -1)


def project(p): return camera_to_pixels(to_camera(p))


def pixel_rays(uv):
    """pixel -> ray direction in the table frame (origin CAM_POS)"""
    uv = np.asarray(uv, float)
    xd = (uv[..., 0] - CX) / F; yd = (uv[..., 1] - CY) / F
    x, y = xd.copy(), yd.copy()
    for _ in range(30):
        r2 = np.minimum(x * x + y * y, 1.5); s = 1 + K1 * r2 + K2 * r2 * r2
        x, y = xd / s, yd / s
    d = np.stack([x, y, np.ones_like(x)], -1)
    return d @ CAM_R


def pixels_to_plane(uv, z=0.0):
    d = pixel_rays(uv)
    s = (z - CAM_POS[2]) / d[..., 2]
    return CAM_POS + s[..., None] * d
