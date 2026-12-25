from pathlib import Path
import cv2
import numpy as np

CAL = np.load(Path(__file__).with_name('calibration.npy'))
FLOOR = CAL[23]


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.e-12)


class Camera:
    def __init__(self, rotation, trans, focal, principal, radial=0):
        self.R = rotation
        self.T = trans
        self.eye = -trans @ rotation
        self.f = focal
        self.pp = np.array(principal)
        self.k = radial

    def project(self, x, depth=False):
        v = x @ self.R.T + self.T
        uv = v[..., :2] / np.maximum(v[..., 2:], 1.e-7)
        uv *= 1 + self.k * np.minimum(.90, np.sum(uv**2, axis=-1, keepdims=True))
        pts = self.pp + self.f * uv
        return (pts, v[..., 2]) if depth else pts

    def rays(self, uv):
        xy = (uv-self.pp)/self.f
        u = xy.copy()
        for _ in range(9):
            u = xy / np.maximum(.6, 1 + self.k * np.sum(u*u, axis=-1, keepdims=True))
        return np.concatenate((u, np.ones_like(u[..., :1])), axis=-1) @ self.R

    def on_plane(self, uv, z):
        d = self.rays(uv)
        return self.eye + d * ((z-self.eye[2])/d[..., 2])[..., None]


CAM = Camera(cv2.Rodrigues(CAL[:3])[0], CAL[3:6], CAL[6], CAL[7:9], CAL[9])


def camera_at(eye, target, focal):
    eye = np.array(eye)
    look = unit(target-eye)
    side = unit(np.cross(look, [0, 0, 1]))
    rotation = np.stack([side, np.cross(look, side), look])
    return Camera(rotation, -rotation @ eye, focal, [320, 240])


def robot(data):
    """Recover rigid link frames and the two pad frames at the camera times."""
    t = data['t']
    timed = t + .1*CAL[10]

    def interpolate(values):
        return np.stack([np.interp(timed,t,col) for col in values.T],axis=-1)

    joints = interpolate(data['joints'])
    hand = interpolate(data['hand'])
    opening = np.interp(timed,t,data['gripper'])
    corrected = joints.copy()
    corrected[:,1:4] += CAL[25:28]+(joints[:,1:4]-[120,130,48])*CAL[28:31]
    yaw = np.deg2rad(joints[:,0])
    lateral = np.stack([np.cos(yaw),-np.sin(yaw),0*yaw],axis=1)
    radial = np.stack([-np.sin(yaw),-np.cos(yaw),0*yaw],axis=1)
    up = np.zeros_like(radial)
    up[:,2] = 1

    def angles(a):
        return np.deg2rad(np.cumsum(a[:,1:4]*[1,-1,-1],axis=1)+[-13.9676,2.2077,0])

    def vectors(pitch):
        lengths = (.116,.135,.1601)*np.ones_like(pitch)
        return lengths[:,:,None]*(np.cos(pitch)[:,:,None]*radial[:,None]
                                  +np.sin(pitch)[:,:,None]*up[:,None])

    # The public model gives the hand point. Undo its nominal link vectors
    # to recover the shoulder, then apply the fitted joint offsets.
    nominal = vectors(angles(joints))
    pitch = angles(corrected)
    v = vectors(pitch)
    shoulder = hand-nominal.sum(1)
    elbow = shoulder+v[:,0]
    wrist = elbow+v[:,1]
    tip = wrist+v[:,2]
    d = unit(v[:,2])
    normal = -radial*np.sin(pitch[:,2])[:,None]+up*np.cos(pitch[:,2])[:,None]
    roll = np.deg2rad(corrected[:,4]+CAL[31])
    c,s = np.cos(roll)[:,None],np.sin(roll)[:,None]
    u = normal*c+lateral*s
    w = -normal*s+lateral*c
    fixed = np.stack([d,u,w],axis=2)
    angle = np.deg2rad(opening*CAL[20])
    c,s = np.cos(angle)[:,None],np.sin(angle)[:,None]
    hinged = np.stack([d*c+u*s,u*c-d*s,w],axis=2)
    jaw0 = tip+fixed@CAL[11:14]
    jaw1 = tip+fixed@CAL[14:17]+hinged@CAL[17:20]
    return (np.stack([jaw0,jaw1],axis=1),np.stack([fixed,hinged],axis=1),
            np.stack([shoulder,elbow,wrist,tip],axis=1),lateral)
