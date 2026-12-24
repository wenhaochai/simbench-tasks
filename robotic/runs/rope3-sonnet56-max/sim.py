"""Simulator of the SO-100 rope scene.  usage: python sim.py IN OUT [--render]

IN: first.png, mask_rope.png, robot.npz.  OUT: masks.npz (and camera.mp4, novel.mp4 with --render).
One physics run: the recorded joints move the robot bodies; the rope and bead move only through gravity, their own
constraints, contact and friction.  The gripper value only sets the angle of the moving jaw.
"""
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
sys.dont_write_bytecode = True

import json
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model as M
import engine as E
import rope_init as RI
import robot as R

cv2.setNumThreads(1)


def load_params():
    with open(os.path.join(HERE, 'params.json')) as f:
        return json.load(f)


def run(in_dir, p=None):
    """simulate the whole recording; returns everything the outputs are drawn from"""
    p = load_params() if p is None else p
    first = cv2.imread(os.path.join(in_dir, 'first.png'))
    mask0 = cv2.imread(os.path.join(in_dir, 'mask_rope.png'), cv2.IMREAD_GRAYSCALE)
    robot = np.load(os.path.join(in_dir, 'robot.npz'))
    motion = M.Motion(robot)
    init = RI.initial_state(RI.measure(first, mask0), p)
    X, B = E.simulate(p, init, motion, motion.t)
    return first, mask0, motion, init, X, B


def visible_masks(motion, init, X, B, p):
    """what the recorded camera sees of the rope and bead, the robot in front of them hiding parts"""
    q, g = motion(motion.t, M.TAU + p['dtau'])
    F = M.frames(q)
    out = np.zeros((len(motion.t), 480, 640), bool)
    depth = np.empty((480, 640), np.float32)
    for k in range(len(motion.t)):
        depth.fill(1e9)
        E.raster(M.CAM, *R.scene_mesh(F, k, g[k], p), depth)
        out[k] = E.rope_mask(X[k], init['rrend'], B[k], p, depth) > 0
    return out


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    if len(args) != 2:
        print(__doc__)
        return 2
    in_dir, out_dir = args
    p = load_params()
    os.makedirs(out_dir, exist_ok=True)
    first, mask0, motion, init, X, B = run(in_dir, p)
    masks = visible_masks(motion, init, X, B, p)
    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), rope=masks)
    if '--render' in argv:
        import render
        render.render(out_dir, first, mask0, motion, X, B, init, p)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
