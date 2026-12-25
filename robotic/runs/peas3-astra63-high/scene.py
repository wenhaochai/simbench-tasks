"""Calibration and initialization in robot-base coordinates, in millimetres."""
import ctypes as ct
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline


def axes(joints):
    # Base yaw, three parallel pitch axes, wrist yaw, tool roll.
    a, b, c, d, e, f = joints.T
    yaw_pitch_yaw = Rotation.from_euler('ZYZ', np.array([a, b-c-d, -e]).T)
    return yaw_pitch_yaw.as_matrix() @ Rotation.from_euler('x', f[:, None]).as_matrix()


def vessels(region):
    # Local linearization of the inverse camera projection at the two rims.
    # Each record contains (x, y, inside half lengths, bottom z, rim z).
    y, x = np.where(region[:, 200:])
    u, v = (x.min() + x.max()) * .5 + 200, y.min()
    tray = [354 + (v-89)*1.85, 222.8 + (u-311.5)*1.23, 94, 62, -10, 36]
    y, x = np.where(region[:, :200])
    box = [340, -52 + (x.min()-9)*1.2, 121, 81, -42, 53]
    return np.array([box, tray])


def scoop(w, d, z, pitch, b=54, f=120):
    # Back, left and right shoulders, lip and valley of the four-sided scoop.
    pts = [[-b,0,0], [0,-w,0], [0,w,0], [f,0,0], [0,0,-d]]
    tilt = Rotation.from_euler('xyz', [-.8, pitch, 1], degrees=True)
    return [33,2,z] + np.array(pts) @ tilt.as_matrix().T


def seed(box, radius, fill):
    """Pour a jittered loose packing into the storage bin before settling it."""
    rng = np.random.default_rng(365)
    x, y, hx, hy, base, top = box
    n = int((2*hx)*(2*hy)*(fill-base)*.58 / (4*np.pi/3*radius**3))
    dx = 2 * radius * 1.06
    nx, ny = int(2*hx/dx), int(2*hy/dx)
    k, j, i = np.indices(((n+nx*ny-1)//(nx*ny)+2, ny, nx)).reshape(3, -1)
    # The observed surface recedes towards the far left, with a shallow depression.
    xn, yn = 2*(i+.5)/nx-1, 2*(j+.5)/ny-1
    heights = 4*xn + 3*yn - 10*np.exp(-((xn+.14)**2+(yn+.4)**2)/.32)
    idx = np.argsort(k + rng.random(len(k)) - heights/dx)[:n]
    i, j, k = i[idx], j[idx], k[idx]
    pos = np.column_stack([x+((i+.5)/nx*2-1)*hx, y+((j+.5)/ny*2-1)*hy,
                           base+(k+.5)*dx*.90])
    pos += rng.uniform(-.47, .47, pos.shape) * radius
    pos[:, 0] = pos[:, 0].clip(x-hx+radius, x+hx-radius)
    pos[:, 1] = pos[:, 1].clip(y-hy+radius, y+hy-radius)
    return pos, radius * rng.uniform(.91, 1.09, n)


def run(robot, vs, shape, radius, fill, mu, scoopmu, wall, bounce, thick, sleep,
        yaw=0., steps=50, its=4, drag=.35):
    pos, rad = seed(vs[0], radius, fill)
    joints, hand = robot['joints'], 1000 * robot['hand']
    n = len(robot['t'])
    # Samples at 10 Hz. Interpolate the kinematic inputs at the physics step.
    t = np.arange(n)
    ts = np.arange((n-1)*steps+1) / steps
    q = CubicSpline(t, joints)(ts) if n > 1 else joints
    xyz = CubicSpline(t, hand)(ts) if n > 1 else hand
    poses = np.concatenate((xyz[:, None, :], axes(q).transpose(0,2,1)), axis=1)
    par = [.1/steps, mu, scoopmu, wall, bounce, thick, its, sleep, drag, yaw]
    result = np.empty((n, len(rad), 3), np.float32)
    arrays = [np.ascontiguousarray(a, dtype=np.float32)
              for a in [pos, rad, poses, shape, vs, par, result]]
    a, b, c, d, e, f, g = [ct.c_void_p(v.ctypes.data) for v in arrays]
    lib = ct.CDLL(str(Path(__file__).with_name('grain.so')))
    lib.simulate.restype = None
    lib.simulate(len(rad), a, b, n, steps, 10*steps, c, d, e, f, g)
    return result, rad, poses[::steps]
