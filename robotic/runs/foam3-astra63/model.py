"""Metric geometry, first-frame estimation, robot and contact simulation.
Coordinates are millimetres, z up; the middle of the worktop is the origin.
"""
import ctypes as ct
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def axis(angle, name):
    angle = np.asarray(angle)
    return Rotation.from_euler(name, angle.reshape(-1, 1)).as_matrix().reshape(angle.shape + (3, 3))


def rx(a): return axis(a, 'x')
def ry(a): return axis(a, 'y')
def rz(a): return axis(a, 'z')
def apply(r, v): return (r @ np.asarray(v)[..., None])[..., 0]


class Camera:
    def __init__(self, R, T, f, cx=319.5, cy=239.5, k1=0., k2=0.):
        self.R, self.T = np.asarray(R), np.asarray(T)
        self.pos = -self.T @ self.R
        self.f, self.center = f, np.array([cx, cy])
        self.k1, self.k2 = k1, k2

    def project(self, world, depth=False):
        pt = world @ self.R.T + self.T
        xy = pt[..., :2] / pt[..., 2, None]
        r2 = (xy ** 2).sum(-1, keepdims=True)
        uv = xy * (self.f * (1. + r2 * (self.k1 + self.k2*r2))) + self.center
        if depth:
            return np.concatenate([uv, pt[..., 2, None]], -1)
        return uv

    def unproject(self, pix, height):
        xy = (pix - self.center) / self.f
        a = xy
        for _ in range(6):
            rr = (a*a).sum(-1, keepdims=True)
            a = xy / (1. + rr*(self.k1 + rr*self.k2))
        ray = np.column_stack([a, np.ones(len(pix))]) @ self.R
        return self.pos + (height - self.pos[2]) * ray / ray[:, 2, None]


# Fixed rack and overhead camera calibration. The second observer looks
# from the front-right, across the workbench and into the foam's recesses.
CAM = Camera(rz(np.deg2rad(-1.499438)) @ rx(np.pi - np.deg2rad(26.047050)) @ rz(np.deg2rad(-.263825)),
             [6.513605, 174.668817, 1048.559427], 387.28398, 318.77441, 242.20017, -.0509586, -.01388332)


def look_at(eye, target, f):
    z = np.array(target, dtype=float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    r = np.stack([x, np.cross(z, x), z])
    return Camera(r, -r @ eye, f)


NOVEL = look_at(np.array([545., -1270., 748.]), [0., 0., 130.], 658.)

# At full thickness. Fits to development footage in flat and upright poses.
SIZE = np.array([321., 310., 118.])
CORNERS = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T * SIZE / 2


def start_pose(mask):
    """Fit x,y,yaw at rest from the support lines of the visible silhouette.
    Treat missing corners asymmetrically: the hands hide some of the foam.
    """
    pts = cv2.findNonZero(mask.astype(np.uint8))
    if pts is None:
        return np.zeros(3)
    hull = cv2.convexHull(pts)[:, 0, :].astype(float)
    lifted = CAM.unproject(hull, SIZE[2]*.82)
    xy, dims, angle = cv2.minAreaRect(lifted[:, :2].astype(np.float32))
    # Approximate square; choose the side pair most nearly facing the robots.
    angle = (angle + 45.) % 90. - 45.
    guess = np.array([*xy, angle])
    u = np.arange(0, 2*np.pi, .035)
    dirs = np.array([np.cos(u), np.sin(u)])
    ref = np.max(hull @ dirs, 0)

    def residual(q):
        x, y, a = q
        p = CAM.project(CORNERS @ rz(np.deg2rad(a)).T + [x,y,SIZE[2]/2])
        # One pixel for rounded corners and mask rasterization.
        d = np.max(p @ dirs, 0) - ref - 1.05
        return np.r_[d*np.where(d > 0, .62, 1.), (q-guess)/[20, 20, 3.]]

    result = least_squares(residual, guess, loss='cauchy', f_scale=1.65, x_scale=[10,10,4])
    return result.x


# Offset, yaw, pitch and roll of each base, and joint zero offsets. The arm
# link lengths can be estimated accurately by least squares from joint/hand
# pairs. No foam motion is involved in this forward kinematics calculation.
BASE = np.array([[-454.803145, 0, 28], [454.803145, 0, 28]])
MOUNT = (rz(np.deg2rad([-.450714, 180.015210])) @ ry(np.deg2rad([.092212, .164051]))
         @ rx(np.deg2rad([.134551, -.480844])))
TIP = np.array([-3.65405, -.70835, -1.22399])


def arm_fk(q):
    a,b,c,d,e,f = np.moveaxis(q, -1, 0)
    r0 = rz(a)
    r1 = r0 @ ry(b)
    r2 = r0 @ ry(b-c)
    r3 = r0 @ ry(b-c-d)
    r4 = r3 @ rz(-e)
    r5 = r4 @ rx(f)
    shoulder = apply(r0, [20,0,103.5])
    elbow = shoulder + apply(r1, [-264,0,0])
    wrist = elbow + apply(r2, [245,0,60])
    pivot = wrist + apply(r3, [67.75,0,0])
    hand = pivot + apply(r4, [185.012,0,0])
    return (shoulder, elbow, wrist, pivot, hand), (r0,r1,r2,r3,r4,r5)


def stack(a, key):
    return np.stack([a[key+'_'+side] for side in ('left', 'right')], axis=1)


class Robot:
    def __init__(self, a):
        self.times = np.ascontiguousarray(a['t'], np.float64)
        n = len(self.times)
        # Estimated 43 ms lag between video and encoder time stamps.
        frame = np.interp(self.times-.04318, self.times, np.arange(n))
        i = np.floor(frame).astype(int)
        j = np.minimum(i+1,n-1)
        w = frame-i

        def interp(b):
            wt = w.reshape((-1,) + (1,)*(b.ndim-1))
            return b[i]*(1.-wt) + b[j]*wt

        self.gap = np.ascontiguousarray(np.maximum(0, interp(stack(a, 'gripper'))*1000.), np.float64)
        qraw = stack(a, 'joints')
        q = interp(qraw)
        raw_p,raw_r = arm_fk(qraw)
        q[...,1] += np.deg2rad([2.922256,1.646642])
        q[...,2] += np.deg2rad([-.668693,-1.734817])
        p, r = arm_fk(q)
        self.points = [BASE + apply(MOUNT, v) for v in p]
        self.axes = [MOUNT @ b for b in r]
        # Retain a supplied Cartesian tool transform relative to the nominal
        # kinematics (normally identity, but the TCP can also be adjusted).
        tcp = interp(1000.*stack(a, 'hand') - raw_p[-1])
        dr = stack(a, 'hand_rot') @ raw_r[-1].swapaxes(-2,-1)
        dr = Rotation.from_matrix(interp(dr).reshape(-1,3,3)).as_matrix().reshape(n,2,3,3)
        self.axes[-1] = MOUNT @ dr @ r[-1]
        self.tip = self.points[-1] + apply(MOUNT, tcp) + apply(self.axes[-1], TIP)


def pack(v,r):
    cols = r.swapaxes(-2,-1).reshape(v.shape[:-1]+(9,))
    return np.ascontiguousarray(np.concatenate([v,cols],-1), np.float64)


# A single, fixed fit for the contact patches and their material. Units are
# mass-normalized (N/m/kg for k, N s/m/kg for damping), with lengths in mm.
PARAM = np.array([
    -7.2439, -8.1667, -18.7851, -26.0149, -6.5626, -2.2031,  # pad offset x, z, y (pairs)
    .4241, 5910.77, 66.784, 1.2168, 1.3618, 1.224, .4066,   # friction, stiffness, damping
    -7.9848, 14.3349, 5.7939, 6.044,                         # fingertip and edge radii
    1.3838, .738, .1206, .2894,                              # patch stiffness scales
    14.3754, 1.9035, 10.612, .4967, 1.1682,                 # yield, recovery, notch, anisotropy
    2.124, 56.7022, 3.7865, .3971                            # COM, half height, pad z, side softness
])


def material(values):
    (lx,rx_,lz,rz_,ly,ry_,fr,k,d,mu1,mu2,ks,ds,tip,rad,dy,edge,g1,g2,back,
     shell,cap,memory,notch,fy,fty,cz,hh,padz,soft) = values
    h = np.array([SIZE[0]/2, SIZE[1]/2, hh])
    inertia = ((h*h).sum() - h*h)/3.
    # Effective offsets of contact pads include base height, jaw geometry,
    # kinematic errors and arm flex not explained by optical calibration.
    offsets = np.array([[lx,ly,lz],[rx_,ry_,rz_]])
    par = np.array([*h, 0,0,cz, *inertia, 28000.,118.,fr, k,d,mu1,mu2,ks,ds,
                    edge,.5,*offsets.ravel(),g1,g2,cap,memory,padz,notch,soft,fy,fty])
    pads = [[tip-.48*rad,sg*dy,0.,rad,.5] for sg in (-1,1)]
    pads += [[-22.,sg*15.,0.,14.,.5*back] for sg in (-1,1)]
    pads += [[-43.,sg*20.,0.,17.,.5*shell] for sg in (-1,1)]
    pads += [[-72.,0.,2.,35.,1.5*shell],[-87.,-70.,5.,22.,shell],[-87.,70.,5.,22.,shell]]
    return par, np.array(pads, dtype=np.float64), offsets


def simulate(robot, init, values=PARAM, dt=.00155):
    """One causal pass. Only the arm bodies are kinematically prescribed."""
    lib = ct.CDLL(str(Path(__file__).with_name('contact.so')))
    ptr = ct.c_void_p
    lib.simulate.argtypes = [ct.c_int,ptr,ptr,ptr,ptr,ptr,ptr,ct.c_int,ct.c_double,ptr,ptr]
    lib.simulate.restype = None
    params, pads, offset = material(values)
    start = pack(np.array([*init[:2],params[2]]), rz(np.deg2rad(init[2])))
    palms = pack(robot.tip, robot.axes[-1])
    n = len(robot.times)
    out = np.zeros((n,12), dtype=np.float64)
    log = np.zeros((n,3,4), dtype=np.float64)
    lib.simulate(n, robot.times.ctypes.data, palms.ctypes.data, robot.gap.ctypes.data,
                 start.ctypes.data, params.ctypes.data, pads.ctypes.data, len(pads),
                 dt, out.ctypes.data, log.ctypes.data)
    return out[:,:3], out[:,3:].reshape(-1,3,3).swapaxes(-2,-1), log
