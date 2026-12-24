"""Usage: python sim.py IN OUT [--render]"""
import os
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
import argparse
from pathlib import Path
import cv2
import numpy as np
from scene import fit_initial
from dynamics import simulate
from silhouette import masks_for


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    image = cv2.imread(str(args.input / 'first.png'))
    mask = cv2.imread(str(args.input / 'mask_block.png'), cv2.IMREAD_GRAYSCALE) > 0
    with np.load(args.input / 'robot.npz') as log:
        time, state = log['t'].astype(float), log['state'].astype(float)
    origin, yaw = fit_initial(image, mask)
    frames = simulate(time, state, origin, yaw)
    block = masks_for(frames, mask)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / 'masks.npz', block=block)
    if args.render:
        from render import movies
        movies(frames, image, mask, args.output)


if __name__ == '__main__':
    main()
