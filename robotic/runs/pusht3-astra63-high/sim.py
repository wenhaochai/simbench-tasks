"""Planar rigid-body simulator and optional two-view renderer."""
import argparse
import os
from pathlib import Path

for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '1'

import cv2
import numpy as np
from constants import CAM, DIMS
from geometry import posefit, silhouette
from dynamics import simulate


def main():
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)

    start = cv2.imread(str(args.input / 'mask_T.png'), 0) > 0
    pose, _ = posefit(CAM, DIMS, start)
    with np.load(args.input / 'robot.npz') as robot:
        poses, tips = simulate(pose, robot['t'], robot['tip'])
    masks = np.array([silhouette(CAM, DIMS, p) for p in poses])
    np.savez_compressed(args.output / 'masks.npz', T=masks)

    if args.render:
        from render import videos
        videos(args.output, poses, tips)


if __name__ == '__main__':
    main()
