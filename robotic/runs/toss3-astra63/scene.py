"""Reconstruction of the camera, blocks and SO-100 arm, in mm.
World X = -arm y (forward), Y = arm x, Z is up, the table is z=0.
Frames are stored as [origin, local x, local y, local z] (row vectors).
"""
import itertools
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d

SIZE = 30.
SIGNS = np.array(list(itertools.product([-1., 1.], repeat=3)))

class Camera:
    def __init__(self, eye=(369.78, -476.22, 126.31), angles=(.182, -3.992, 1.642),
                 f=613.38, center=(315.11, 250.93), k=.03781):
        self.eye = np.array(eye)
        self.rot = Rotation.from_euler('ZXY', angles, degrees=True).as_matrix()
        self.f = f
        self.center = np.array(center)
        self.k = k

    def camera(self, obj):
        return (obj - self.eye) @ self.rot

    def project(self, obj, depth=False):
        a = self.camera(obj)
        z = a[..., 1:2]
        m = a[..., [0, 2]] / np.maximum(z, 1.)
        q = m * (1. + self.k * (m*m).sum(-1, keepdims=True)) * [self.f, -self.f] + self.center
        return np.concatenate([q, z], axis=-1) if depth else q

    def plane(self, uv, h=0.):
        a = (uv - self.center) / [self.f, -self.f]
        m = a
        for _ in range(4):
            m = a / (1 + self.k * (m*m).sum(-1, keepdims=True))
        r = np.stack([m[...,0], np.ones(m.shape[:-1]), m[...,1]], -1) @ self.rot.T
        return self.eye + r * ((h - self.eye[2]) / r[...,2:3])

CAM = Camera()


def cube_frame(x, y, yaw, size=SIZE):
    co, si = np.cos(yaw), np.sin(yaw)
    return np.array([[x,y,.5*size], [co,si,0], [-si,co,0], [0,0,1]])


def fit_block(mask, size, black=False):
    # Fit support functions of the convex silhouettes with the bottom face on the table.
    pts = cv2.convexHull(cv2.findNonZero(mask.astype(np.uint8))).reshape(-1,2)
    theta = np.arange(0, 2*np.pi, np.pi/48)
    D = np.stack([np.cos(theta), np.sin(theta)])
    obs = (pts @ D).max(0) + .42
    lo, hi = pts.min(0), pts.max(0)
    guess = CAM.plane((hi+lo)*.5, size*.5)[:2]
    clipped = hi[0] >= 639
    def residual(v):
        pose = cube_frame(*v, size)
        pix = CAM.project((.5*size*SIGNS) @ pose[1:] + pose[0])
        if clipped:
            # Complete a block cut off by the image border using its visible faces.
            hull = pix[cv2.convexHull(pix.astype(np.float32),returnPoints=False).ravel()]
            prev = np.roll(hull,1,axis=0)
            inside = hull[:,0] <= 639.5
            crossing = inside != np.roll(inside,1)
            ab = (prev-hull)[crossing]
            a = hull[crossing]
            cuts = a + ab*((639.5-a[:,0])/ab[:,0])[:,None]
            pix = np.vstack([hull[inside],cuts])
            if len(pix)==0:
                return np.zeros_like(obs)+500
        return (pix @ D).max(0) - obs
    candidates = []
    for yaw in np.radians([-34.,0.,29.]):
        sol = least_squares(residual, [*guess, yaw], loss='soft_l1', f_scale=1., max_nfev=50,
                            diff_step=1e-4 if clipped else 1e-6)
        candidates.append(sol)
    best = min(candidates, key=lambda s:s.cost)
    return cube_frame(*best.x, size)


def blocks(image, mask):
    sizes = [SIZE]
    poses = [fit_block(mask, SIZE)]
    dark = (image.max(-1)<64).astype(np.uint8)
    dark[:300] = 0
    dark[:,:230] = 0
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(dark)
    if n > 1:
        j = 1 + int(np.argmax(stats[1:,4]))
        x,y,w,h,area = stats[j]
        if area > 260 and 15<h<105 and w<105 and area>.35*w*h:
            sizes.append(20.)
            poses.append(fit_block(labels==j, sizes[-1], True))
    return np.array(poses), np.array(sizes)


# Geometric calibration. Lengths in mm, angles in degrees, delays/blur in video frames.
# gap and center describe the two pad faces in the jaw's local reference pose.
KIN = dict(b0=1.39, c0=-3.872, d0=-.885, e0=-.2, height=3.297,
           lag=1.05, smooth=.666, grip_lag=.073, grip_smooth=.556,
           jaw_angle=1.265625, jaw_zero=20.25, pad_width=25.44, pad_len=22.69,
           pad_end=171.5, pad_y=-4.14, gap=27.3, center=5.24, toe=-.62, jaw_pivot=21.5)


def trajectory(record, steps, k):
    t = record['t']
    q = np.c_[record['joints'], record['gripper']]
    if len(t) < 2:
        return q
    fine = np.linspace(t[0], t[-1], (len(t)-1)*steps+1)
    def sample(x, lag, blur):
        y = gaussian_filter1d(x, blur, axis=0, mode='nearest') if blur>0 else x
        return CubicSpline(t, y)(np.clip(fine-lag/30., t[0], t[-1]))
    return np.column_stack((sample(q[:,:5], k['lag'], k['smooth']),
                            sample(q[:,5], k['lag']+k['grip_lag'], k['grip_smooth'])))


def rotate(x,y,angle):
    co = np.cos(angle)[:,None]
    si = np.sin(angle)[:,None]
    return co*x + si*y, co*y - si*x


def frame(p, x, y, z):
    return np.stack((p,x,y,z),axis=1)


def arm(q, k, full=False):
    """Forward kinematics. The last joint rotates only the movable jaw about its hinge."""
    a,b,c,d,e,g = np.radians(q).T
    f = np.column_stack((np.cos(a), -np.sin(a), a*0))
    y = np.column_stack((np.sin(a), np.cos(a), a*0))
    z = np.column_stack((a*0, a*0, a*0+1))
    b1 = b + np.deg2rad(k['b0'])
    c1 = b - c + np.deg2rad(k['c0'])
    pitch = b - c - d + np.deg2rad(k['d0'])
    roll = -e + np.deg2rad(k['e0'])
    shoulder = [45.2,0.,119+k['height']] + 30.6*f
    bx,bz = rotate(f,z,b1)
    cx,cz = rotate(f,z,c1)
    elbow = shoulder + 112.57*bx - 28*bz
    wrist = elbow + 134.9*cx + 5.2*cz
    down, right = rotate(f,z,pitch)
    u,v = rotate(right,y,roll)
    # In the hand frame u points toward the movable finger and down toward the tips.
    hinge = wrist + k['jaw_pivot']*u + 89.1*down
    angle = g*k['jaw_angle'] - np.deg2rad(k['jaw_zero'])
    du,dd = rotate(u,down,-angle)
    xL = k['center'] - k['gap']*.5
    xR = k['center'] + k['gap']*.5
    end, L, W = k['pad_end'], k['pad_len'], k['pad_width']
    left = wrist + xL*u + (end-.5*L)*down + k['pad_y']*v
    right = hinge + (xR-k['jaw_pivot'])*du + (end-.5*L-89.1)*dd + k['pad_y']*v
    a0 = np.full(len(q),np.deg2rad(k['toe']))
    lu,ld = rotate(u,down,-a0)
    ru,rd = rotate(du,dd,a0)
    links = [frame(left-4*lu,lu,v,-ld), frame(right+4*ru,ru,v,-rd)]
    sizes = [[4,W*.5,L*.5],[4,W*.5,L*.5]]
    # Finger shanks and palm
    links.extend([frame(wrist+(xL-8)*u+(end-L-22)*down,u,v,-down),
                  frame(hinge+(xR+8-k['jaw_pivot'])*du+(end-L-22-89.1)*dd,du,v,-dd),
                  frame(wrist+83*down,u,v,-down)])
    sizes.extend([[7,11,22],[7,11,22],[29,17,15]])
    if full:
        return dict(base=frame(shoulder,f,y,z), upper=frame(shoulder,bx,y,bz),
                    fore=frame(elbow,cx,y,cz), roll=frame(wrist,-np.sin(pitch)[:,None]*f+np.cos(pitch)[:,None]*z,y,-down),
                    hand=frame(wrist,u,v,-down), jaw=frame(hinge,du,v,-dd),
                    padL=links[0], padR=links[1])
    # Coarse solids for the remaining links. In normal throws these are
    # far from the blocks, but the same contact solver handles incidental hits.
    upper_x,upper_z = rotate(bx,bz,np.full(len(q),np.arctan2(-28.,112.57)))
    fore_x,fore_z = rotate(cx,cz,np.full(len(q),np.arctan2(5.2,134.9)))
    links.extend([frame(wrist+35*down,u,v,-down),
                  frame((elbow+wrist)*.5,fore_x,y,fore_z),
                  frame((shoulder+elbow)*.5,upper_x,y,upper_z),
                  frame(shoulder-16*f-46*z,f,y,z),
                  frame(0*f+[43,0,22],0*f+[1,0,0],0*f+[0,1,0],z)])
    sizes.extend([[16,16,28],[67.5,13,11],[58,15,13],[24,19,48],[31,28,22]])
    return np.stack(links, axis=1), np.array(sizes)
