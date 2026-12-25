"""Run the mug-tree simulation and optionally render both camera views."""
import os
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from physics import simulate
from render import SceneRenderer
from scene import mug_setup, tree_setup


def open_video(path, stack):
    import imageio_ffmpeg
    writer = imageio_ffmpeg.write_frames(str(path), (640,360), fps=10,
                                         codec='libx264', pix_fmt_in='bgr24',
                                         macro_block_size=1, quality=None,
                                         output_params=['-crf','16','-preset','veryfast','-threads','1'])
    writer.send(None)
    stack.callback(writer.close)
    return writer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    first = cv2.imread(str(args.input/'first.png'))
    mask = cv2.imread(str(args.input/'mask_mug.png'), cv2.IMREAD_GRAYSCALE)>0
    mug = mug_setup(mask, first)
    tree = tree_setup(first)
    with np.load(args.input/'robot.npz') as log:
        states = simulate(log, mug, tree)
    renderer = SceneRenderer(first, mask, tree, states[0], args.render)
    args.output.mkdir(exist_ok=True, parents=True)
    masks = np.empty((len(states),360,640), bool)
    with ExitStack() as stack:
        if args.render:
            camera = open_video(args.output/'camera.mp4', stack)
            novel = open_video(args.output/'novel.mp4', stack)
        for i,state in enumerate(states):
            masks[i], primary, other = renderer.frame(state)
            if args.render:
                camera.send(first if i==0 else primary)
                novel.send(other)
    np.savez_compressed(args.output/'masks.npz', mug=masks)


if __name__=='__main__':
    main()
