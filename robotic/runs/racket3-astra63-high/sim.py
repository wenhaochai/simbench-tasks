"""Simulate the entire sequence once, then project its geometry."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
import model
import start
import views


def videos(directory, image, mask, state, poses, hands, samples):
    from imageio_ffmpeg import write_frames
    renderer = views.Render(image, mask, state)
    streams = []
    try:
        for name in ('camera', 'novel'):
            stream = write_frames(str(directory / (name + '.mp4')), (640, 480),
                                  pix_fmt_in='bgr24', codec='libx264', fps=10,
                                  quality=None, input_params=['-threads', '1'],
                                  output_params=['-threads', '1', '-filter_threads', '1',
                                                 '-crf', '15', '-movflags', '+faststart'])
            stream.send(None)
            streams.append(stream)
        for i in range(0, len(poses), samples):
            for writer, frame in zip(streams, renderer.make(poses, hands, i, exposure=True)):
                writer.send(np.ascontiguousarray(frame))
    finally:
        for writer in streams:
            writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(args.input / 'first.png'))
    mask = cv2.imread(str(args.input / 'mask_ball.png'), cv2.IMREAD_GRAYSCALE)
    with np.load(args.input / 'robot.npz') as log:
        motion = dict(log)
    state = start.initial(image, mask)
    samples = 20 if args.render else 1
    poses, hands = model.run(motion, state, full=True, samples=samples)
    camera = views.camera()
    visible = np.empty((len(motion['t']), 480, 640), dtype=bool)
    for i in range(len(visible)):
        geometry = views.scene(poses, hands, i*samples, True)
        materials, _ = views.draw(camera, geometry.result())
        visible[i] = materials == 1
    np.savez_compressed(args.output / 'masks.npz', ball=visible)
    if args.render:
        videos(args.output, image, mask, state, poses, hands, samples)


if __name__ == '__main__':
    main()
