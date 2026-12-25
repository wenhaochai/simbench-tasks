"""Run the grasp simulation for one recording."""
import argparse
import os
from pathlib import Path

for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[variable] = '1'

import cv2
import numpy as np
from scene import init_block, motion, CAM
from dynamics import run
from observe import masks


def videos(output, sequence, robot, first):
    from imageio_ffmpeg import write_frames
    from render import Studio, oblique
    for name, camera, size in [('camera', CAM, 224), ('novel', oblique(), 448)]:
        studio = Studio(camera, first, ss=4)
        writer = write_frames(str(output/(name + '.mp4')), (size, size), fps=5, quality=9,
                            codec='libx264', output_params=['-threads', '1', '-movflags', '+faststart'])
        writer.send(None)
        try:
            for frame, q in zip(sequence, robot):
                writer.send(studio.render(frame, q[:3]))
        finally:
            writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    first = cv2.imread(str(args.input/'first.png'))
    mask = cv2.imread(str(args.input/'mask_block.png'), cv2.IMREAD_GRAYSCALE) > 0
    with np.load(args.input/'robot.npz') as data:
        t = data['t']
        robot = motion(data['state'])
    center, yaw = init_block(first, mask)
    trajectory = run(t, robot, center, yaw)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output/'masks.npz', block=masks(trajectory, mask))
    if args.render:
        videos(args.output, trajectory, robot, first)


if __name__ == '__main__':
    main()
