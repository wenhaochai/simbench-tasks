"""Simulate three inverted cups under a prescribed Piper trajectory."""
import argparse
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import cv2
import numpy as np
from physics import simulate, motion
from camera import fit_initial
from visual import scene_states, Renderer

cv2.setNumThreads(1)
SUBSTEPS = 300  # per 100 ms frame
SAMPLES = 100   # retain a pose every 1 ms for the renderer


def scan(states, index, strips=16, offset=0):
    # From wrist feature residuals vs image row, readout takes ~33 ms.
    # Sample poses directly from the integrated trajectory at those times.
    times = (np.arange(strips) + .5) / strips * .33 - .158 + offset
    idx = index * SAMPLES + np.rint(times * SAMPLES).astype(int)
    return states[np.clip(idx, 0, len(states) - 1)]


def video(out, states, renderer):
    import imageio_ffmpeg
    writer = imageio_ffmpeg.write_frames(
        str(out), (640, 480), pix_fmt_in='bgr24', fps=10, codec='libx264', quality=None,
        output_params=['-threads', '1', '-filter_threads', '1', '-preset', 'fast', '-crf', '17'])
    writer.send(None)
    try:
        for j, state in enumerate(states[::SAMPLES]):
            if renderer.novel:
                frame = renderer.render(state)
            else:
                # Temporal anti-aliasing for RGB exposure. Sample more times
                # when the wrist or fingers move quickly during readout.
                bands = scan(states, j)
                a, b = bands[0], bands[-1]
                travel = np.linalg.norm(a[36:39] - b[36:39]) + abs(a[60] - b[60]) * .5
                exposure = None
                if travel > 3:
                    count = 3 if travel < 9 else 5
                    exposure = [scan(states, j, 20, d) for d in np.linspace(-.08, .08, count)]
                frame = renderer.render(bands, exposure=exposure)
            writer.send(frame)
    finally:
        writer.close()


def run(src, out, render=False):
    first = cv2.imread(str(src / 'first.png'))
    mask = cv2.imread(str(src / 'mask_cups.png'), 0)
    xy = fit_initial(first, mask)
    with np.load(src / 'robot.npz') as f:
        data = dict(f)
    hands = motion(data, SUBSTEPS)
    cups = simulate(xy, hands, SUBSTEPS, samples=SAMPLES)
    states = scene_states(data, cups, hands[::SUBSTEPS // SAMPLES])

    cam = Renderer(first, mask) if render else Renderer()
    silhouettes = np.empty((len(data['t']), 480, 640), dtype=bool)
    for j in range(len(silhouettes)):
        ids, _, _ = cam.raster(scan(states, j))
        silhouettes[j] = ids != 0
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'masks.npz', cups=silhouettes)
    if render:
        video(out / 'camera.mp4', states, cam)
        video(out / 'novel.mp4', states, Renderer(first, mask, True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('src', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--render', action='store_true')
    run(**vars(parser.parse_args()))
