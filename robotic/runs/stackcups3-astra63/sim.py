"""Three-cup tabletop simulation. Run: python sim.py IN OUT [--render]."""
import os
import sys

sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
# Share one CPU with the video encoder subprocesses as well.
if __name__ == '__main__' and hasattr(os, 'sched_getaffinity'):
    try:
        allowed = os.sched_getaffinity(0)
        if len(allowed)>1:
            os.sched_setaffinity(0,{min(allowed)})
    except OSError:
        pass  # May already be controlled by the runner.

import argparse
from pathlib import Path
import cv2
import numpy as np
from physics import simulate, trajectory
from camera import find_cups, H, W
from geometry import Model
from render import visible_mask

cv2.setNumThreads(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--render',action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    first_mask = cv2.imread(str(args.input/'mask_cups.png'), cv2.IMREAD_GRAYSCALE)>127
    with np.load(args.input/'robot.npz') as inp:
        robot = dict(inp)
    xy = find_cups(first_mask)
    substeps = 45
    poses,dt = trajectory(robot,substeps)
    cups = simulate(poses,dt,xy,substeps)
    hands = poses[::substeps]
    model = Model()
    masks = np.empty((len(cups),H,W),dtype=bool)
    for i,(hand,joints,state) in enumerate(zip(hands,robot['joints'],cups)):
        masks[i] = visible_mask(model.frame(hand,joints,state))
    masks[0] = first_mask
    np.savez_compressed(args.out/'masks.npz',cups=masks)
    if args.render:
        from video import videos
        first = cv2.imread(str(args.input/'first.png'))
        videos(args.out,first,first_mask,hands,robot['joints'],cups)


if __name__=='__main__':
    main()
