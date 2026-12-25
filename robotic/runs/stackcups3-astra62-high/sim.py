"""Simulate a Piper trajectory and rasterize the visible cups."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
from contextlib import ExitStack
from pathlib import Path
import cv2
import numpy as np
from physics import TABLE, dim, simulate, robot_at_exposure
from scene import CAM, initial_centers
from geometry import links
from scipy.spatial.transform import Rotation
from render import NOVEL, Scene

cv2.setNumThreads(1)


def writer(path):
    import imageio_ffmpeg
    stream = imageio_ffmpeg.write_frames(
        str(path), (640, 480), pix_fmt_in='bgr24', pix_fmt_out='yuv420p',
        fps=10, codec='libx264', quality=8,
        output_params=['-threads', '1', '-preset', 'veryfast'],
    )
    stream.send(None)
    return stream


def motion_probes(joints, hand, rotation, cups):
    flange = Rotation.from_euler('xyz', rotation)
    wrist = hand + flange.apply([[0., 0., -.065], [0., 0., .045],
                                 [0., -.05, .13], [0., .05, .13]])
    chain = links(joints)
    directions = Rotation.from_quat(np.roll(cups[:, 3:], -1, axis=1)).as_matrix()[:, :, 2]
    return np.vstack([wrist, chain[1][:3, 3], chain[2][:3, 3],
                      cups[:, :3], cups[:, :3] + directions * dim(TABLE)[2]])


def shutter_samples(start, end, cam):
    mid = (start + end) * .5
    pixels = cam.project(mid)
    visible = ((mid - cam.eye) @ cam.matrix[2] > .025) & np.all(
        (pixels > [-65, -65]) & (pixels < [705, 545]), axis=1)
    distance = np.linalg.norm(cam.project(start[visible]) - cam.project(end[visible]), axis=1)
    span = distance.max(initial=0.)
    if span < 1.3:
        return (2,)
    if span < 4.5:
        return (0, 2, 4)
    return (0, 1, 2, 3, 4)


def main(ind, out, render=False):
    out.mkdir(parents=True, exist_ok=True)
    first = cv2.imread(str(ind / 'first.png'))
    mask = cv2.imread(str(ind / 'mask_cups.png'), cv2.IMREAD_GRAYSCALE)
    with np.load(ind / 'robot.npz') as data:
        robot = dict(data)

    centers = initial_centers(first, mask, TABLE, *dim(TABLE))
    offsets = [-.0048, -.0024, 0., .0024, .0048] if render else [0.]
    times, poses, openings = simulate(robot, centers, shutter_offsets=offsets)
    n, samples = times.shape
    telemetry = robot_at_exposure(robot, times.ravel())
    joints, hands, rotations = [value.reshape(n, samples, -1) for value in telemetry]
    scene = Scene(first, mask, centers, TABLE, render)
    masks = np.empty((n, 480, 640), dtype=np.bool_)
    with ExitStack() as stack:
        if render:
            writers = [writer(out / name) for name in ('camera.mp4', 'novel.mp4')]
            for stream in writers:
                stack.callback(stream.close)
        for frame in range(n):
            if render:
                ends = [motion_probes(joints[frame, s], hands[frame, s], rotations[frame, s],
                                      poses[frame, s]) for s in (0, 4)]
                cameras = [(cam, shutter_samples(*ends, cam)) for cam in (CAM, NOVEL)]
                totals = [np.zeros((480, 640, 3), dtype=np.uint16) for _ in cameras]
            else:
                cameras = [(CAM, (0,))]
            for s in sorted({index for _, indices in cameras for index in indices}):
                hand = hands[frame, s]
                parts = scene.objects(joints[frame, s], hand, rotations[frame, s],
                                      poses[frame, s], openings[frame, s])
                for view, (cam, indices) in enumerate(cameras):
                    if s in indices:
                        silhouette, image = scene.draw(parts, cam, hand, render)
                        if cam is CAM and s == samples // 2:
                            masks[frame] = silhouette
                        if render:
                            totals[view] += image
            if render:
                for stream, total, (cam, indices) in zip(writers, totals, cameras):
                    count = len(indices)
                    averaged = ((total + count // 2) // count).astype(np.uint8)
                    stream.send(scene.sensor(averaged, cam))
    np.savez_compressed(out / 'masks.npz', cups=masks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('ind', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    main(args.ind, args.out, args.render)
