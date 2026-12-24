"""Visible part of the mug in each frame: everything is drawn with a depth buffer from the recorded camera."""
import numpy as np
from scipy.spatial.transform import Rotation
import scene
import physics
from raster import Canvas

ID_TREE, ID_ROBOT, ID_MUG = 1, 2, 3


class Meshes:
    def __init__(self):
        self.mug = scene.mug_mesh()
        self.tree = scene.tree_mesh()
        self.body = scene.body_mesh()
        self.fingers = {1: scene.finger_mesh(1), -1: scene.finger_mesh(-1)}


def mug_transform(state):
    return Rotation.from_quat(state[[4, 5, 6, 3]]).as_matrix(), state[:3]


def draw_robot(canvas, M, p, R, q_finger, joints, oid=ID_ROBOT):
    canvas.draw(M.body, oid, R, p)
    for sx, mesh in M.fingers.items():
        canvas.draw(mesh, oid, R, p + R @ np.array([scene.X0 + sx * q_finger, 0, 0]))
    canvas.draw(scene.arm_mesh(joints), oid)


def draw_tree(canvas, M, tree_pose):
    canvas.draw(M.tree, ID_TREE, scene.rotz(tree_pose[2]), np.array([tree_pose[0], tree_pose[1], scene.ZT]))


def visible_masks(rec, run, tree_pose, frames=None):
    robot = physics.Robot(rec)
    M = Meshes()
    tf = run['tf']
    p, R, _ = robot.at(tf)
    R = R.as_matrix()
    J = robot.joints_at(tf)
    cam = scene.CAMERA
    H, W = cam['size']
    out = np.zeros((len(tf), H, W), bool)
    for i in (range(len(tf)) if frames is None else frames):
        Rm, tm = mug_transform(run['mug'][i])
        if not np.all(np.isfinite(tm)):
            continue
        # window around the mug, so that only what can hide it has to be drawn
        Xc = (M.mug[0] @ Rm.T + tm) @ cam['R'].T + cam['t']
        if (Xc[:, 2] < 0.05).any():
            continue
        uv = cam['f'] * Xc[:, :2] / Xc[:, 2:] + [cam['cx'], cam['cy']]
        x0, y0 = np.floor(np.clip(uv.min(0) - 2, -1e4, 1e4)).astype(int)
        x1, y1 = np.ceil(np.clip(uv.max(0) + 3, -1e4, 1e4)).astype(int)
        if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
            continue
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        c = _WindowCanvas(cam, (x0, y0, x1, y1))
        c.canvas.draw(c.shift(M.mug), ID_MUG, Rm, tm)
        c.canvas.draw(M.tree, ID_TREE, scene.rotz(tree_pose[2]), np.array([tree_pose[0], tree_pose[1], scene.ZT]))
        draw_robot(c.canvas, M, p[i], R[i], run['finger'][i], J[i])
        out[i, y0:y1, x0:x1] = c.canvas.mask(ID_MUG)
    return out


class _WindowCanvas:
    """a canvas that covers only a window of the image (principal point shifted)"""

    def __init__(self, cam, win):
        x0, y0, x1, y1 = win
        sub = dict(cam, cx=cam['cx'] - x0, cy=cam['cy'] - y0, size=(y1 - y0, x1 - x0))
        self.canvas = Canvas(sub, ss=3)

    def shift(self, mesh):
        return mesh
