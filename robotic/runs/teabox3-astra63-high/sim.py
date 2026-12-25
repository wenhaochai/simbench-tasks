"""Predict the visible front panel of the upper tea bin."""
import os
import argparse
from pathlib import Path
import subprocess

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np
import cv2
cv2.setNumThreads(1)
from scene import fit_pose, robot
from physics import run, params
from render import draw, Stage


def movie(path, stage, states, arm):
    from imageio_ffmpeg import get_ffmpeg_exe
    cmd = [get_ffmpeg_exe(), '-loglevel', 'error', '-y',
           '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'bgr24',
           '-s', '640x480', '-r', '10', '-threads', '1', '-i', '-',
           '-an', '-filter_threads', '1', '-pix_fmt', 'yuv420p', '-vcodec', 'libx264',
           '-crf', '15', '-threads', '1', '-preset', 'veryfast', str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for state, parts in zip(states, arm):
            proc.stdin.write(stage.frame(state, parts, params).tobytes())
    if proc.returncode:
        raise RuntimeError('video encoding failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    image = cv2.imread(str(args.source / 'first.png'))
    door = cv2.imread(str(args.source / 'mask_door.png'), cv2.IMREAD_GRAYSCALE)
    pose = fit_pose(image, door)
    with np.load(args.source / 'robot.npz') as record:
        parts = robot(record)
    states = run(pose, parts)
    arm = np.ascontiguousarray(np.stack(parts, axis=1))
    masks = np.empty((len(states), 480, 640), dtype=bool)
    for i, (state, q) in enumerate(zip(states, arm)):
        masks[i] = draw(state, q, params, mask=True)
    np.savez_compressed(args.output / 'masks.npz', door=masks)
    if args.render:
        for novel, name in [(False, 'camera.mp4'), (True, 'novel.mp4')]:
            movie(args.output / name, Stage(image, pose, novel), states, arm)


if __name__ == '__main__':
    main()
