#!/usr/bin/env python
"""python sim.py IN OUT [--render]"""
import os
import sys

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2

import geom
import physics
import vision

cv2.setNumThreads(1)


def run(indir, outdir, render=False, params=None):
    first = cv2.imread(os.path.join(indir, 'first.png'))
    mask0 = cv2.imread(os.path.join(indir, 'mask_block.png'), 0) > 127
    data = np.load(os.path.join(indir, 'robot.npz'))
    t, state = data['t'], data['state']
    n = len(t)
    fps = (n - 1) / float(t[-1] - t[0]) if n > 1 and t[-1] > t[0] else 5.0
    motion = geom.RobotMotion(state)

    x, y, yaw = vision.fit_start(first, mask0)
    start_pos, start_quat = physics.rest_pose(x, y, yaw)
    traj = physics.simulate(motion, start_pos, start_quat, n, params=params, fps=fps)

    model = vision.MaskModel(first, mask0, motion, traj[0])
    masks = np.array([model.mask(traj[i], i) for i in range(n)])
    os.makedirs(outdir, exist_ok=True)
    np.savez_compressed(os.path.join(outdir, 'masks.npz'), block=masks)

    if render:
        import render as R
        R.render_videos(first, mask0, motion, traj, model, outdir, fps)
    return traj, masks


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--render']
    if len(args) != 2:
        sys.exit('usage: python sim.py IN OUT [--render]')
    run(args[0], args[1], render='--render' in sys.argv)
