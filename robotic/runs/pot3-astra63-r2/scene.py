"""Geometry in the robot coordinate system. Lengths are in decimetres."""
import numpy as np
from scipy.spatial.transform import Rotation


class Camera:
    def __init__(self, R, t, f, c, k=0., size=224):
        self.R = np.array(R)
        self.t = np.array(t)
        self.f = np.array(f)
        self.c = np.array(c)
        self.k = k
        self.size = size
        self.eye = -self.R.T @ self.t

    def image(self, xyz):
        q = xyz @ self.R.T + self.t
        uv = q[..., :2] / q[..., 2:]
        return self.c + self.f * uv * (1 + self.k*np.sum(uv*uv, axis=-1, keepdims=True))

    def unproject(self, uv, z):
        st = (uv - self.c)/self.f
        xy = st.copy()
        for _ in range(4):
            xy = st/(1 + self.k*np.sum(xy**2, axis=-1, keepdims=True))
        ray = np.concatenate((xy, np.ones(xy.shape[:-1]+(1,))), axis=-1) @ self.R
        return self.eye + ray * ((z-self.eye[2])/ray[..., 2:])


cam = Camera([[0.927596948,0.373561426,-0.003970238],
              [0.119893502,-0.307741352,-0.943886015],
              [-0.353821212,0.875069781,-0.330247526]],
             [-3.266391321,0.023337129,11.68541569],
             [417.4996,444.2097],[82.1765,105.92],-.0141)


def rz(a):
    c,s = np.cos(a), np.sin(a)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


# The worktop axes are slightly rotated relative to the robot.
KITCHEN = rz(.026)
COUNTER = .0
BURNER = .054
STOVE = np.array([1.845, 2.90, BURNER]) @ KITCHEN.T
STOVE_SIZE = np.array([2.06, 2.96])
SINK = np.array([5.30, 2.76, COUNTER]) @ KITCHEN.T
SINK_SIZE = np.array([2.26, 2.20])
DEPTH = .635
RADIUS = .61
HALF_H = .27
HANDLE_R = .78
HANDLE_W = .292


def init_pose(mask, image=None):
    y,x = np.nonzero(mask)
    uv = np.array([x.mean(), y.mean()])
    pos = cam.unproject(uv, COUNTER+HALF_H)
    if np.all(abs((pos-STOVE) @ KITCHEN[:, :2]) < STOVE_SIZE/2+.05):
        pos = cam.unproject(uv, BURNER+HALF_H)
    # The handles are on opposite sides of the cream band. If they
    # protrude beyond the body use the line between their extremities.
    # Otherwise look for the warm, bright tab on the near side.
    radius_px = RADIUS*cam.f[0]/(pos@cam.R[2]+cam.t[2])
    if np.ptp(x)+1 > 2.16*radius_px:
        ends = [x <= x.min()+2, x >= x.max()-2]
        tips = np.array([[x[e].mean(),y[e].mean()] for e in ends])
        w = cam.unproject(tips,pos[2]+.195)
        dx,dy,_ = w[1]-w[0]
        angle = np.arctan2(dy,dx)
        # Extremal pixels lie at opposite corners, not quite on the
        # handle axis. Debias this angle away from the image horizontal.
        side = np.arctan2(cam.eye[0]-pos[0], pos[1]-cam.eye[1])
        angle += .056*np.sin(2*(angle-side))
    else:
        front = np.arctan2(cam.eye[1]-pos[1],cam.eye[0]-pos[0])
        angle = front
        if image is not None:
            b,g,r = image[y,x].astype(float).T
            band = np.exp(-.5*((y-uv[1]-.4)/2.)**2)
            weight = np.clip((r-b-29)/16.,0,1)*np.clip((g-183)/25.,0,1)**2*band
            if weight.sum()>1:
                du = np.average(x,weights=weight)-uv[0]
                angle += np.arcsin(np.clip(du/(1.03*radius_px),-.89,.89))
    return pos, angle


def jaw_rotation(state):
    # Input uses hundred-degree roll, pitch, yaw; local hand coordinates
    # are across the gap, along the pads, up towards the flange.
    r = Rotation.from_euler('xyz', state[..., 3:6]*100, degrees=True).as_matrix()
    return r @ np.array([[0,1,0],[1,0,0],[0,0,-1.]])


class Hand:
    # Center of the pair at the distal ends of the pads, relative to
    # the point on the housing used in optical calibration.
    tip_offset = np.array([.010,.374,-1.012])
    width = .126
    length = .355
    span = .196
    ratio = .100
    # Tabulated offset is in world coordinates at nominal wrist tilt.
    reference = Rotation.from_euler('x',20,degrees=True).as_matrix()

    def pose(self, state):
        rot = jaw_rotation(state)
        tip = state[..., :3] + rot @ (self.reference.T @ self.tip_offset)
        gap = self.ratio * state[..., 6]
        return tip, rot, gap

    def centers(self, state):
        tip, rot, gap = self.pose(state)
        mid = tip + rot[..., :,2]*self.length*.5
        off = (gap[...,None]+self.width)*.5*rot[..., :,0]
        return np.stack([mid-off,mid+off],axis=-2), rot


hand = Hand()
