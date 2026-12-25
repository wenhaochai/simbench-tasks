"""Geometry and robot interpolation. World coordinates in mm in the UR5 base frame."""
from pathlib import Path
import ctypes as ct

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

engine = ct.CDLL(str(Path(__file__).with_name('engine.so')))
engine.simulate.restype = None
engine.render.restype = None

# World to camera, followed by focal length, principal point and radial distortion
R = Rotation.from_rotvec([2.38306745, -.851668302, .172577287]).as_matrix()
T = np.array([346.172429, -535.634154, 1216.89128])
K = np.array([375.982231, 311.484506, 175.5891, .008898362])


def project(p):
    a = np.asarray(p) @ R.T + T
    b = a[..., :2] / a[..., 2:]
    return b * (K[0] * (1 + K[3] * (b*b).sum(-1, keepdims=True))) + K[1:3]


def lift(p, z):
    """Intersect a viewing ray with a horizontal plane."""
    b = (np.asarray(p) - K[1:3]) / K[0]
    a = b
    for _ in range(4):
        a = b / (1 + K[3] * (a*a).sum(-1, keepdims=True))
    c = -T @ R
    d = a @ R[:2] + R[2]
    return c + d * ((z-c[2]) / d[..., 2:])


def rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def pose(p, r):
    """Pack a position and three local axes as a C++ Pose."""
    return np.r_[p, r.T.ravel()]


def unpack(a):
    return a[..., :3], a[..., 3:12].reshape(*a.shape[:-1], 3, 3).swapaxes(-1, -2)


class Scene:
    # Mug origin is at the center of the mouth. Local +X points at the handle.
    height, top, bottom, wall = 89., 41.7, 39., 2.2
    mass, cx, cz = .087, 4., 49.
    length, hw, rail, brace = 33., 16., 3., 43.

    # Finger pads extend slightly past nominal zero. Pressure is distributed
    # across the wall samples. Stiffness in mN/mm per sample, damping in seconds.
    width, tip, pad, tipSlope, jawX, jawY = 25., 235., 2.6, 0., .4, 0.
    kpad, mu, damping, kt = 31., 1., .005, 1.35
    floorZ, muTable, kTable, muWood, kWood = 10., .48, 540., .16, 2250.
    reach, rise, pegZ, pegR = 94., 18., 220., 4.4
    baseH, baseW, postW = 14., 154., 25.
    delay, gdelay, blur = 2.1, 1.95, .62

    def __init__(self, **options):
        self.__dict__.update(options)

    def params(self):
        # Layout of Params in physics.cpp
        fields = ('height top bottom wall mass cx cz width tip pad tipSlope '
                  'jawX jawY kpad mu damping kt floorZ muTable kTable muWood kWood')
        return np.array([getattr(self, k) for k in fields.split()], float)

    def handle(self):
        """Each oriented bar is a Pose followed by three half sizes."""
        end = self.top + self.length - 2

        def bar(u, v, w, t=4.):
            a = np.array([u[0], 0, -u[1]])
            b = np.array([v[0], 0, -v[1]])
            e = (b-a) / np.linalg.norm(b-a)
            f = [0., 1., 0.]
            q = np.array([e, f, np.cross(e, f)]).T
            return np.r_[pose((a+b)/2, q), np.linalg.norm(b-a)/2+1, w/2, t/2]

        A = (end, self.rail)
        B = (end, self.brace)
        C = (end-10, self.brace+23)
        return np.array([
            bar((self.top-2, self.rail), A, self.hw),
            bar(A, B, self.hw),
            bar((self.bottom, self.brace), B, self.hw, 3.4),
            bar(B, C, self.hw*.85, 3.3),
            bar(C, (self.bottom-1, self.height-7), self.hw*.7, 3.3),
        ])

    def stand(self, tree):
        x, y, a = tree
        p = np.array([x, y, self.floorZ])
        q = rz(a)
        pole = np.r_[pose(p+[0, 0, 192], q), self.postW/2, self.postW/2, 192]
        base = np.r_[pose(p+[0, 0, self.baseH/2], q), self.baseW/2, self.baseW/2, self.baseH/2]
        pegs = []
        for x, y, z, rise in [(0, -self.reach, self.pegZ, self.rise),
                              (-97, 0, 145, 33), (97, 0, 145, 33),
                              (-101, 0, 307, 33), (101, 0, 307, 33)]:
            u = p + [0, 0, z]
            v = q @ np.array([x, y, rise])
            pegs.append([u+v*.09, u+v])
        return pole, base, np.array(pegs)

    def interpolate(self, robot, ticks):
        t = robot['t']
        h = np.column_stack([robot['hand']*1000, robot['hand_rot'].transpose(0, 2, 1).reshape(-1, 9)])
        if len(t) == 1:
            return np.tile(np.r_[h[0], robot['gripper'][0]*1000], (len(ticks), 1))
        # Reduce timing jitter in the 10 Hz measurements before interpolation.
        if self.blur:
            h = gaussian_filter1d(h, self.blur, axis=0, mode='nearest')
        arm = CubicSpline(t, h)(np.clip(ticks-.1*self.delay, t[0], t[-1]))
        # Restore orthonormality of the interpolated flange frames.
        x, y, z = arm[:, 3:6], arm[:, 6:9], arm[:, 9:12]
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        z[:] = np.cross(x, y)
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        y[:] = np.cross(z, x)
        gap = PchipInterpolator(t, 1000*robot['gripper'])(np.clip(ticks-.1*self.gdelay, t[0], t[-1]))
        return np.column_stack([arm, gap])

    def simulate(self, robot, mug, tree, stride=200):
        t = robot['t']
        count = (len(t)-1)*stride + 1
        ticks = np.linspace(t[0], t[-1], count)
        dt = (t[-1]-t[0]) / max(1, count-1)
        arms = self.interpolate(robot, ticks)
        x, y, a = mug
        start = pose([x, y, self.floorZ+self.height], rz(a))
        pole, base, pegs = self.stand(tree)
        bars = np.vstack([self.handle(), pole, base])
        points = np.linspace(pegs[:, 0], pegs[:, 1], 30).reshape(-1, 3)
        points = np.column_stack([points, np.full(len(points), self.pegR), np.tile(np.arange(len(pegs)), 30)])
        # One output row per camera exposure. Pose, velocity, angular velocity, contact loads.
        out = np.zeros((len(t), 24))
        par = self.params()

        def ptr(a):
            assert a.flags.c_contiguous and a.dtype == np.float64
            return a.ctypes.data_as(ct.c_void_p)

        engine.simulate(ptr(par), ct.c_double(dt), ptr(start), ptr(bars), len(bars)-2,
                        ptr(points), len(points), ptr(arms), count, stride, ptr(out))
        return out, arms[::stride]
