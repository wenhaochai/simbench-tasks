"""Simulate and observe a tabletop grasp from a recorded tool trajectory."""
import os

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

from appearance import Appearance, View, novel_camera
from dynamics import simulate
from geometry import fit_block
from scene import Assembly


@contextmanager
def writer(path):
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y',
        '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', '224x224',
        '-framerate', '5', '-i', '-', '-an', '-c:v', 'libx264', '-crf', '17',
        '-pix_fmt', 'yuv420p', '-threads', '1', str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        yield lambda image: process.stdin.write(np.ascontiguousarray(image).tobytes())
    finally:
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f'Encoding failed for {path}')


def visible_red(image, surface_ids):
    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    red = ((hue < 10) | (hue > 170)) & (saturation > 140) & (value > 90)
    coverage = cv2.resize((surface_ids == 1).astype(np.uint8), (224, 224), interpolation=cv2.INTER_AREA)
    optical_region = cv2.dilate(coverage, np.ones((17, 9), np.uint8)).astype(bool)
    return red & optical_region


def run(src, out, render):
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=True, parents=True)
    first = cv2.imread(str(src / 'first.png'))
    initial_mask = cv2.imread(str(src / 'mask_block.png'), cv2.IMREAD_GRAYSCALE) > 0
    with np.load(src / 'robot.npz') as motion:
        times, state = motion['t'], motion['state']

    params = fit_block(first, initial_mask, prior=(.199, .424))
    path, rows, hands = simulate(params, times, state)
    assembly = Assembly(params)
    initial_scene = assembly.components(path[0], hands[0], rows[0])
    appearance = Appearance(first, initial_mask, initial_scene)
    masks = np.empty((len(times), 224, 224), dtype=bool)

    with ExitStack() as outputs:
        if render:
            camera = outputs.enter_context(writer(out / 'camera.mp4'))
            novel = outputs.enter_context(writer(out / 'novel.mp4'))
            alternate = View(novel_camera(), 2, appearance.bg)
        for i, (block, hand, row) in enumerate(zip(path, hands, rows)):
            scene = assembly.components(block, hand, row)
            image = appearance.render(appearance.recorded, scene, block, hand)
            masks[i] = visible_red(image, appearance.recorded.c.id) if i else initial_mask
            if render:
                camera(image if i else first)
                novel(appearance.render(alternate, scene, block, hand))
    np.savez_compressed(out / 'masks.npz', block=masks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    run(args.src, args.out, args.render)
