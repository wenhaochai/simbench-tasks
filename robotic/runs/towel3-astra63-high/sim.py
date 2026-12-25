"""Towel folding. Run with python sim.py INPUT OUTPUT [--render]."""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path

import cv2
import numpy as np

from scene import arm, camera
from cloth import simulate
from draw import Render, other_view

cv2.setNumThreads(1)


@contextmanager
def movie(path):
    import imageio_ffmpeg
    writer = imageio_ffmpeg.write_frames(
        str(path), (640, 480), fps=10, pix_fmt_in='bgr24', pix_fmt_out='yuv420p',
        codec='libx264', quality=None, macro_block_size=1,
        input_params=['-threads', '1'],
        output_params=['-threads', '1', '-filter_threads', '1', '-preset', 'veryfast',
                       '-crf', '15', '-movflags', '+faststart'])
    writer.send(None)
    try:
        yield writer
    finally:
        writer.close()


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('input', type=Path)
    args.add_argument('output', type=Path)
    args.add_argument('--render', action='store_true')
    opt = args.parse_args()
    inp, out = opt.input, opt.output
    out.mkdir(parents=True, exist_ok=True)
    mask = cv2.imread(str(inp / 'mask_towel.png'), cv2.IMREAD_GRAYSCALE)
    first = cv2.imread(str(inp / 'first.png'))
    with np.load(inp / 'robot.npz') as f:
        signals = dict(f)
    arms = [arm(signals, h) for h in range(2)]
    positions, boxes = simulate(mask, arms)

    # All views share this trajectory, mesh and depth test. The label buffer
    # is sampled at native resolution even when supersampling the RGB images.
    renderer = Render(arms, boxes, positions[0], first, mask, opt.render)
    masks = np.empty((len(positions), 480, 640), bool)
    with ExitStack() as files:
        videos = []
        if opt.render:
            for cam, name in ((camera, 'camera'), (other_view(), 'novel')):
                writer = files.enter_context(movie(out / (name + '.mp4')))
                videos.append((cam, renderer.background(cam, 1.5), writer))
        for j, p in enumerate(positions):
            mesh = renderer.mesh(j, p)
            masks[j] = renderer.raster(mesh) == 1
            for cam, bg, writer in videos:
                _, frame = renderer.raster(mesh, cam, bg, 1.5)
                writer.send(cv2.GaussianBlur(frame, (3, 3), .52))
    np.savez_compressed(out / 'masks.npz', towel=masks)


if __name__ == '__main__':
    main()
