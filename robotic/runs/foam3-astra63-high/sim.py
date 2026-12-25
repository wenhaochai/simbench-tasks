"""Run the tabletop simulation and project its poses into the cameras."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import argparse
from contextlib import ExitStack, closing
from pathlib import Path

import cv2
import numpy as np
from dynamics import run
from scene import initial
from views import silhouette, Renderer, table
from model import foam, transform, robot

cv2.setNumThreads(1)


def writer(path):
    import imageio_ffmpeg
    encoder = imageio_ffmpeg.write_frames(
        str(path), (640, 480), fps=10, quality=8, pix_fmt_in='bgr24',
        output_params=['-threads', '1', '-preset', 'veryfast'])
    encoder.send(None)
    return encoder


def simulate(src, dst, render=False):
    dst.mkdir(parents=True, exist_ok=True)
    mask = cv2.imread(str(src / 'mask_foam.png'), cv2.IMREAD_GRAYSCALE)
    with np.load(src / 'robot.npz') as data:
        pos, rotations, arms = run(data, initial(mask))
    masks = np.empty((len(pos), 480, 640), bool)
    bench = table()
    with ExitStack() as stack:
        if render:
            view = Renderer(cv2.imread(str(src / 'first.png')))
            videos = [stack.enter_context(closing(writer(dst / path)))
                      for path in ['camera.mp4', 'novel.mp4']]
        for i in range(len(pos)):
            block = transform(foam(), pos[i], rotations[i])
            scene = np.concatenate([block, robot(arms[0], i), robot(arms[1], i), bench])
            masks[i] = silhouette(scene, len(scene) - len(bench))
            if render:
                for stream, im in zip(videos, view.frames(scene)):
                    stream.send(im)
    np.savez_compressed(dst / 'masks.npz', foam=masks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('src', type=Path)
    parser.add_argument('dst', type=Path)
    parser.add_argument('--render', action='store_true')
    simulate(**vars(parser.parse_args()))
