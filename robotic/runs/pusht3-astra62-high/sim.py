import os

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
from pathlib import Path

import cv2
import numpy as np

from geometry import DIMS, fit_pose, silhouette
from physics import simulate


def calibrated_tip(measured, material):
    # Registration between the controller table frame and the reconstructed table.
    linear = np.array([[material[14], material[17]], [material[16], material[15]]])
    return measured + (measured - [.5, 0.]) @ linear + material[12:14]


def write_videos(out, first, mask, trajectory, tip):
    from render import Renderer
    renderer = Renderer(first, mask)
    writers = []
    try:
        for name in ('camera', 'novel'):
            writer = cv2.VideoWriter(str(out / (name + '.mp4')), cv2.VideoWriter_fourcc(*'mp4v'),
                                     10, (320, 240))
            writers.append(writer)
            if not writer.isOpened():
                raise OSError(f'Cannot open {name}.mp4 for writing')
        for pose, xy in zip(trajectory, tip):
            for writer, frame in zip(writers, renderer.images(pose, xy)):
                writer.write(frame)
    finally:
        for writer in writers:
            writer.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with np.load(args.input / 'robot.npz') as robot:
        time, measured = robot['t'], robot['tip'].astype(float)
    mask = cv2.imread(str(args.input / 'mask_T.png'), cv2.IMREAD_GRAYSCALE) > 0
    first = cv2.imread(str(args.input / 'first.png'))
    start = fit_pose(mask)
    if start is None:
        mask = (first[:, :, 2].astype(float) > first[:, :, 1] + 40.) & (first[:, :, 2] > 70)
        start = fit_pose(mask)
    material = np.load(Path(__file__).with_name('material.npy'))
    tip = calibrated_tip(measured, material)
    if start is None or len(time) == 0:
        trajectory = [None] * len(time)
        masks = np.zeros((len(time), 240, 320), bool)
    else:
        trajectory = simulate(start, tip, time, DIMS, material)
        masks = np.stack([silhouette(pose) for pose in trajectory])
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / 'masks.npz', T=masks)
    if args.render:
        write_videos(args.out, first, mask, trajectory, tip)


if __name__ == '__main__':
    main()
