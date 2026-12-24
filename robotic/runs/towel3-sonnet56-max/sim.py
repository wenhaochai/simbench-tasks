"""Usage: python sim.py IN OUT [--render]

IN : first.png, mask_towel.png, robot.npz
OUT: masks.npz (towel, bool (len(t),480,640)); with --render also camera.mp4 and novel.mp4
"""
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
sys.dont_write_bytecode = True      # the submission directory is read-only

import numpy as np
import cv2

cv2.setNumThreads(1)

import engine as E


def main():
    args = [a for a in sys.argv[1:] if a != '--render']
    do_render = '--render' in sys.argv[1:]
    if len(args) != 2:
        sys.exit(__doc__)
    inp, out = args
    os.makedirs(out, exist_ok=True)
    robot = dict(np.load(os.path.join(inp, 'robot.npz')))
    mask = cv2.imread(os.path.join(inp, 'mask_towel.png'), cv2.IMREAD_GRAYSCALE)
    first = cv2.imread(os.path.join(inp, 'first.png'), cv2.IMREAD_COLOR)
    mask = np.where(mask > 127, 255, 0).astype(np.uint8)
    p = E.load_params()
    n = len(robot['t'])

    # one forward run of the physics, from the first frame to the last
    X = E.simulate(robot, mask, p)

    # visible part of the towel: its surface in front of the arms
    depths = E.robot_depths(robot, p, range(n))
    towel = E.silhouettes(X, depths, list(range(n)))
    np.savez_compressed(os.path.join(out, 'masks.npz'), towel=towel)

    if do_render:
        import render
        t = robot['t']
        fps = 1.0 / float(np.median(np.diff(t))) if n > 1 else 10.0
        render.render(robot, mask, first, p, X, out, fps=round(fps, 3))


if __name__ == '__main__':
    main()
