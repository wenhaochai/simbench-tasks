"""Simulate a scoop working in a bed of split peas."""
import os
import argparse
from pathlib import Path
import subprocess
import time

for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '1'

import cv2
import numpy as np
import graphics
import scene

cv2.setNumThreads(1)


def mass_in_tray(positions, radii, tray, yaw):
    """Measure mass geometrically, without modeling the scale's electronics."""
    cx, cy, hx, hy, base, rim = tray
    cs, sn = np.cos(yaw), np.sin(yaw)
    # The impulse solver uses equal masses with small variations in contact radius.
    gram_per_grain = 0.00158 * (4 * np.pi / 3) * np.mean(radii**3)
    grams = []
    for pos in positions:
        x, y, z = pos.T
        u = cs * (x - cx) + sn * (y - cy)
        v = cs * (y - cy) - sn * (x - cx)
        inside = (np.abs(u) < hx) & (np.abs(v) < hy) & (z >= base) & (z < rim)
        grams.append(gram_per_grain * np.count_nonzero(inside))
    return np.asarray(grams)


def video(output_path, mode, renderer, positions, poses, joints):
    import imageio_ffmpeg
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
               '-y', '-threads', '1', '-filter_threads', '1', '-f', 'rawvideo',
               '-pix_fmt', 'bgr24', '-s', '640x480', '-r', '10', '-i', '-',
               '-an', '-vcodec', 'libx264', '-preset', 'veryfast', '-crf', '16',
               '-threads', '1', '-pix_fmt', 'yuv420p', str(output_path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for state, tool, q in zip(positions, poses, joints):
            proc.stdin.write(renderer.frame(state, tool, q, mode))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Could not encode ' + str(output_path))


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('source', type=Path)
    arg.add_argument('out', type=Path)
    arg.add_argument('--render', action='store_true')
    args = arg.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    frame = cv2.imread(str(args.source / 'first.png'))
    region = cv2.imread(str(args.source / 'region.png'), 0) > 0
    initial = cv2.imread(str(args.source / 'mask_peas.png'), 0) > 0
    robot = np.load(args.source / 'robot.npz')
    vessels = scene.vessels(region)
    yaw = graphics.yaw_angle(frame, region)
    shape = scene.scoop(pitch=-1.5, z=-38, d=55, w=64)
    pos, r, poses = scene.run(robot, vessels, shape, yaw=yaw, radius=3.08, fill=36.0,
                              mu=.245, scoopmu=.16, wall=.16, bounce=.37, thick=.7, sleep=38)
    grams = mass_in_tray(pos, r, vessels[1], yaw)
    np.savez_compressed(args.out / 'scale.npz', grams=grams)
    print(f'{len(pos)} frames, {len(r)} grains. Simulated in {time.monotonic()-start:.1f}s.', flush=True)
    mask = graphics.labels(pos, r, poses, vessels, shape, frame, region, initial)
    np.savez_compressed(args.out / 'masks.npz', peas=mask)
    del mask
    if args.render:
        renderer = graphics.Renderer(vessels, shape, frame, region, r, ss=2 if len(pos) <= 780 else 1)
        for mode, name in enumerate(('camera.mp4', 'novel.mp4'), 1):
            video(args.out / name, mode, renderer, pos, poses, robot['joints'])
            print(f'Wrote {name} at {time.monotonic()-start:.1f}s.', flush=True)


if __name__ == '__main__':
    main()
