"""python sim.py IN OUT [--render]

IN:  first.png, mask_door.png, robot.npz       OUT: masks.npz (and two videos)
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

import scene
from scene import Microwave, door_layers, SHAPE
from render import Mesh, Camera, Buffer, hull
from robot import Arm
from physics import simulate


def recorded_camera():
    return Camera(scene.F, scene.CX, scene.CY, scene.K1, scene.R_WC)


def door_mesh(mw, th):
    pts = np.concatenate(door_layers(SHAPE))
    return hull(mw.to_world(pts, th), (200, 205, 210))


def door_masks(robot, mw, theta):
    """visible part of the door in every frame: door pixels nearer than the robot"""
    cam = recorded_camera()
    n = len(theta)
    arms = [Arm(robot, s) for s in 'LR']
    poses = [a.poses(np.arange(n)) for a in arms]
    out = np.zeros((n, 480, 640), bool)
    last_key = None
    for i in range(n):
        th = float(theta[i])
        opening = [round(a.opening(i), 2) for a in arms]
        key = np.r_[th * 500, opening[0], opening[1],
                    *[np.r_[p[0][i].ravel() * 300, p[1][i] * 1500] for p in poses]]
        if last_key is not None and np.abs(key - last_key).max() < 0.5:
            out[i] = out[i - 1]           # nothing moved by a visible amount
            continue
        last_key = key
        door = Buffer(cam)
        door.draw(door_mesh(mw, th))
        region = door.z < np.inf
        if not region.any():
            continue
        ys, xs = np.nonzero(region)
        lo, hi = np.array([xs.min(), ys.min()]), np.array([xs.max(), ys.max()])
        hand = Buffer(cam)
        for a, (R, t), o in zip(arms, poses, opening):
            m = a.mesh(o).moved(R[i], t[i])
            uv, z = cam.project(m.t)
            sel = ((uv.max(1) >= lo) & (uv.min(1) <= hi)).all(1) & (z > 0.02).all(1)
            hand.draw(Mesh(m.t[sel], m.c[sel]))
        out[i] = region & ~(hand.z < door.z + 0.03)
    return out


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    if len(args) != 2:
        sys.exit(__doc__)
    inp, out = args
    os.makedirs(out, exist_ok=True)
    cv2.setNumThreads(1)
    robot = dict(np.load(os.path.join(inp, 'robot.npz')))
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_door.png'), cv2.IMREAD_GRAYSCALE) > 127

    mw = Microwave(cv2.cvtColor(first, cv2.COLOR_BGR2GRAY), mask)
    theta = simulate(robot, mw)
    masks = door_masks(robot, mw, theta)
    np.savez_compressed(os.path.join(out, 'masks.npz'), door=masks)

    if '--render' in argv:
        import video
        video.render_videos(out, first, robot, mw, theta)


if __name__ == '__main__':
    main(sys.argv[1:])
