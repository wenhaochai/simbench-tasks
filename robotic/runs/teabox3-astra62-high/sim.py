import os

for library_threads in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[library_threads] = '1'

# Both encoders inherit the same logical CPU as the solver and rasterizer.
if hasattr(os, 'sched_getaffinity'):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from appearance import Renderer
from physics import DEFAULT, simulate
from scene import initial_scene


def video(path):
    import imageio_ffmpeg

    writer = imageio_ffmpeg.write_frames(
        str(path), (640, 480), fps=10, pix_fmt_in='bgr24', pix_fmt_out='yuv420p',
        codec='libx264', quality=8, macro_block_size=1,
        input_params=['-threads', '1', '-filter_threads', '1'],
        output_params=['-threads', '1', '-preset', 'veryfast'],
    )
    writer.send(None)
    return writer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)

    image = cv2.imread(str(args.input / 'first.png'))
    mask = cv2.imread(str(args.input / 'mask_door.png'), cv2.IMREAD_GRAYSCALE) > 0
    origin, axes, initial_angle = initial_scene(image, mask)
    with np.load(args.input / 'robot.npz') as motion:
        joints = np.column_stack((motion['joints'], motion['gripper']))
        timestamps = motion['t']
    material = DEFAULT | json.loads(Path(__file__).with_name('material.json').read_text())
    states = simulate(joints, timestamps, origin, axes, material, initial_angle=initial_angle)
    renderer = Renderer(image, mask, origin, axes, states[0][2], material, args.render, initial_angle)
    masks = np.empty((len(timestamps), 480, 640), dtype=bool)

    with ExitStack() as writers:
        if args.render:
            camera = video(args.output / 'camera.mp4')
            writers.callback(camera.close)
            novel = video(args.output / 'novel.mp4')
            writers.callback(novel.close)
        for frame, state in enumerate(states):
            door, recorded_view, novel_view = renderer.frame(state, args.render)
            masks[frame] = door if frame else mask
            if args.render:
                camera.send(recorded_view if frame else image)
                novel.send(novel_view)
    np.savez_compressed(args.output / 'masks.npz', door=masks)


if __name__ == '__main__':
    main()
