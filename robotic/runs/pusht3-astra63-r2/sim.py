"""Simulate a push and write the amodal T masks, optionally two RGB videos."""
import argparse
import os
import sys
from pathlib import Path

# The submission directory can be read-only. Do not create a local cache.
sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'

import cv2
import numpy as np

from geometry import register, silhouette
from dynamics import simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(exist_ok=True, parents=True)
    first = cv2.imread(str(args.input / 'first.png'))
    mask = cv2.imread(str(args.input / 'mask_T.png'), cv2.IMREAD_GRAYSCALE) > 127
    with np.load(args.input / 'robot.npz') as data:
        times = data['t'].astype(float)
        # Metric robot XY -> table axes about a point near the work area.
        tip = (data['tip'].astype(float)[:, ::-1] - [-.08, .52]) * 1000.
    initial = register(mask, first)
    states = simulate(initial, times, tip)
    masks = np.array([silhouette(q) for q in states])
    np.savez_compressed(args.output / 'masks.npz', T=masks)
    if args.render:
        from render import render
        render(first, mask, states, tip, args.output)


if __name__ == '__main__':
    main()
