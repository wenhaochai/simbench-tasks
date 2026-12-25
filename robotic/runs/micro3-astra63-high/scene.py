"""Scene calibration, kinematic bodies and interface to hinge simulation."""
import ctypes as ct
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# Right, forward, up, in mm. Camera lies vertically above (0, 0, 0).
# The plane z=0 passes through the bottom of the door.

def rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def gradient_line(im, x0, x1, y0, y1, sign):
    """Search each column for an edge, locate to subpixel, and trim outliers."""
    g = sign * np.gradient(im, axis=0)
    x = np.arange(max(x0, 0), min(x1, g.shape[1]))
    y0, y1 = max(2, y0), min(y1, g.shape[0]-2)
    if len(x) < 10 or y1 <= y0:
        return 0., (y0+y1)/2
    peak = np.argmax(g[y0:y1, x], axis=0) + y0
    rows = np.arange(-2, 3)[:, None] + peak
    w = g[rows, x].clip(0)**1.5
    y = np.sum(rows*w, axis=0) / np.maximum(1.e-6, np.sum(w, axis=0))
    valid = np.ones_like(x, bool)
    for tolerance in [4, 3, 2, 1.2]:
        if valid.sum() < 8:
            break
        a, b = np.polyfit(x[valid], y[valid], 1)
        valid = abs(y - x*a - b) < tolerance
    return a, b


def measure(im, mask):
    """Fit the fixed microwave base to the initial image."""
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(float)
    g = cv2.GaussianBlur(gray, (5, 5), 1.)
    x, y, w, h = cv2.boundingRect(mask)
    dx, dy = x + w//2 - 306, y + h - 271
    top, _ = gradient_line(g, 232+dx, 370+dx, 129+dy, 166+dy, -1)
    bottom, _ = gradient_line(g, 232+dx, 370+dx, 215+dy, 247+dy, 1)
    lip, b = gradient_line(g, 200+dx, 428+dx, 254+dy, 283+dy, -1)
    left = gradient_line(g.T, 168+dy, 216+dy, 182+dx, 238+dx, -1)
    right = gradient_line(g.T, 168+dy, 216+dy, 368+dx, 427+dx, 1)

    # Local calibration of the inverse perspective map near the work surface.
    # Slopes on three edges constrain yaw. Estimate depth at the panel, then
    # transform back along the door to the hinge axis.
    slope = .30*top + .30*bottom + .40*lip
    yaw = .00098 - 1.65*(slope - .00746)
    mid = (np.polyval(left, 190+dy) + np.polyval(right, 190+dy)) / 2
    panel_y = lip*(mid+162) + b
    depth = 530.05253 - 1.45*(panel_y - 270.10)
    x = -198.25886 + 1.45*(mid-303.1) - .08*(depth-530.05253) + 16*(yaw-.00098)
    return np.array([x, depth-389*np.sin(yaw), 0.]), yaw


# Measured shoulder frame offsets, small alignment rotations, tool lengths
# to the pad centers, and scale factors relative to the scene reconstruction.
MOUNTS = [
    ([-12.8104, -151.9478, 355.8978], [.0230225, -.0222249, .0640972], 136.1562, .961216),
    ([54.5563, -126.8323, 401.0812], [-.0784448, -.0799360, -.0027737], 138.2668, .958955),
]


def mount(side):
    offset, rv, length, scale = MOUNTS[side]
    s = 1-2*side
    base = np.array([[0, 0, -s], [0, s, 0], [1, 0, 0]])
    return offset, Rotation.from_rotvec(rv).as_matrix() @ base, length, scale


def hands(r):
    result = []
    for side, name in enumerate(('left', 'right')):
        offset, B, length, scale = mount(side)
        # The rotation triples match the joint motions as rotation vectors.
        sign = 1-2*side
        orientation = Rotation.from_rotvec(r['hand_rot_'+name]).as_matrix()
        axes = (B @ orientation) * [sign, sign, 1]
        hand = r['hand_'+name] @ B.T * (1000*scale) + offset
        grip = np.clip(r['gripper_'+name]/1000, 0, 1)
        # Fixed-length finger linkage in the tool's XZ plane.
        extension = np.sqrt(39**2-(32*grip-19)**2) - np.sqrt(39**2-19**2)
        tip = hand + axes[:, :, 2] * (length+extension[:, None])
        result.append((tip, axes, grip, r['joints_'+name]))
    return result


def links(side, joints):
    offset, axes, _, scale = mount(side)
    shoulder = np.tile(offset + axes[:, 2]*(179*scale), (len(joints), 1))
    for k, axis in enumerate(([0,0,1], [0,1,0], [-1,0,0])):
        axes = axes @ Rotation.from_rotvec(joints[:, k:k+1]*axis).as_matrix()
    elbow = shoulder + (axes @ np.array([-290, 10*(1-2*side), 0]))*scale
    return shoulder, elbow


def simulate(time, arms, origin, yaw):
    """One integration. The only robot inputs to the solver are collision bodies."""
    n = len(time)
    bodies = []
    for tip, axes, grip, _ in arms:
        def ball(x, y, z, radius):
            center = (tip + axes[:, :, 0]*np.broadcast_to(x, (n,))[:, None]
                      + axes[:, :, 1]*y + axes[:, :, 2]*z)
            # Transform to a stationary frame fixed to the oven.
            local = (center-origin) @ rz(yaw)
            bodies.append(np.c_[local, np.full(n, radius)])

        for side in (-1, 1):
            for y in (-3, 3):
                for z in (-4.3, 4.3):
                    ball(side*(5+32*grip), y, z, 5.5)
            ball(side*(20+19*grip), 0, -22, 7.)
            ball(side*32, 0, -44, 8.5)
        for z in (-49, -69, -90, -112):
            ball(0, 0, z, 21.)

    arr = np.ascontiguousarray(np.stack(bodies, axis=1), float)
    t = np.ascontiguousarray(time, float)
    out = np.zeros((n, 4))
    ptr = ct.c_void_p
    lib = ct.CDLL(str(Path(__file__).resolve().with_name('dynamics.so')))
    lib.integrate.argtypes = [ct.c_int, ptr, ct.c_int, ptr, ptr]
    lib.integrate.restype = None
    lib.integrate(n, t.ctypes.data, len(bodies), arr.ctypes.data, out.ctypes.data)
    return out
