"""Simulate and render a two-arm towel manipulation from its measured start."""
import os

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
import ctypes as ct
from pathlib import Path

import cv2
import numpy as np

from geometry import Camera, arm, TOOL_Y

cv2.setNumThreads(1)
ROOT = Path(__file__).resolve().parent


def resample(edge, count):
    lengths = np.linalg.norm(np.diff(edge, axis=0), axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    samples = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(samples, arc, axis) for axis in edge.T], axis=1)


def cloth_grid(mask, cam, height, spacing):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)[:, 0]
    world = cam.to_plane(contour, height)
    corners = cv2.convexHull(world[:, :2].astype('f4').copy(), returnPoints=False).ravel().tolist()
    # Simplify the convex hull to four corners, keeping the observed curves
    # between them. Interpolate the two pairs of boundaries across the sheet.
    while len(corners) > 4:
        points = world[corners, :2]
        a = points - np.roll(points, 1, axis=0)
        b = np.roll(points, -1, axis=0) - points
        corners.pop(np.argmin(abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])))
    corners.sort()
    edges = [world[corners[i]:corners[i + 1] + 1] for i in range(3)]
    edges.append(np.vstack([world[corners[-1]:], world[:corners[0] + 1]]))
    width, height = [max(5, round(np.mean([np.linalg.norm(e[-1] - e[0]) for e in pair]) / spacing) + 1)
                     for pair in (edges[::2], edges[1::2])]
    top, right, bottom, left = [resample(e, n) for e, n in zip(edges, (width, height, width, height))]
    u = np.linspace(0, 1, width)[None, :, None]
    v = np.linspace(0, 1, height)[:, None, None]
    middle = (1 - v) * top + v * bottom[::-1]
    return np.ascontiguousarray(middle + (1 - u) * (left[::-1, None] - middle[:, :1])
                                + u * (right[:, None] - middle[:, -1:]))


def bodies(robot, steps):
    n = len(robot['t'])
    indices = np.arange(n)
    # The rigid tracking calibration estimates a quarter-frame offset between
    # the logged kinematics and the centre of the camera exposure.
    times = np.maximum(0, np.arange((n - 1) * steps + 1) / steps - .25)
    jaws, chains, solids = [], [], []
    for side, suffix in enumerate(('left', 'right')):
        def sample(name):
            return np.stack([np.interp(times, indices, x) for x in robot[f'{name}_{suffix}'].T], axis=-1)

        p, r = arm(sample('joints'), sample('hand'), side)
        opening = np.clip(1 - np.interp(times, indices, robot[f'gripper_{suffix}']), 0, 1)
        axes = r.swapaxes(-2, -1).reshape(len(times), 7, 9)
        jaws.append(np.column_stack([p[:, -1] + TOOL_Y * r[:, -1, :, 1], axes[:, -1], opening]))
        chains.append((p[::steps].copy(), r[::steps].copy(), opening[::steps].copy()))
        solids.append(np.concatenate((p, axes), axis=2))
    jaws = np.ascontiguousarray(np.stack(jaws, axis=1))
    return jaws, chains, np.ascontiguousarray(np.stack(solids, axis=1))


def simulate(mask, robot):
    cam = Camera()
    steps = 24
    table, thickness = -.034, .004
    grid = cloth_grid(mask, cam, table + thickness / 2, .0075)
    # Place the thicker hem on the same table while preserving its measured
    # image boundary. All subsequent positions come from the cloth solver.
    height, width = grid.shape[:2]
    rows, cols = np.indices((height, width))
    border = np.minimum.reduce([rows, height-1-rows, cols, width-1-cols])
    hem = np.where(border == 0, 1., np.where(border == 1, .65, 0.))
    eye = -cam.t @ cam.r
    scale = (grid[:, :, 2] + .0013*hem - eye[2]) / (grid[:, :, 2] - eye[2])
    grid = np.ascontiguousarray(eye + (grid-eye)*scale[:, :, None])
    jaws, chains, solids = bodies(robot, steps)
    intervals = np.round(np.diff(robot['t']), 8)
    config = np.r_[table, .72, 1.12, .0045, thickness, .32, 7, intervals]
    out = np.empty((len(robot['t']), height, width, 3))
    lib = ct.CDLL(str(ROOT / 'cloth.so'))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    lib.simulate.argtypes = [ct.c_int] * 4 + [ptr] * 5 + [ct.c_int, ptr, ptr]
    lib.simulate.restype = None
    with np.load(ROOT / 'hulls.npz') as geometry:
        shapes, planes = geometry['shapes'], geometry['planes']
    lib.simulate(height, width, len(out), steps, grid, jaws, config, out,
                 solids, len(shapes), shapes, planes)
    return out, chains, cam, table


def triangles(height, width):
    a = np.arange(height * width).reshape(height, width)[:-1, :-1].ravel()
    strips = np.stack([np.column_stack([a, a + width, a + 1]),
                       np.column_stack([a + width + 1, a + 1, a + width])], axis=1)
    return np.ascontiguousarray(strips.reshape(-1, 3), np.int32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    first = cv2.imread(str(args.input / 'first.png'))
    mask = cv2.imread(str(args.input / 'mask_towel.png'), cv2.IMREAD_GRAYSCALE) > 0
    with np.load(args.input / 'robot.npz') as robot:
        positions, chains, cam, table = simulate(mask, robot)

    from rendering import Scene, Video
    scene = Scene(first, mask, cam, table, positions, chains, triangles(*positions.shape[1:3]), args.render)
    videos = [Video(args.out / name) for name in ('camera.mp4', 'novel.mp4')] if args.render else []
    masks = np.empty((len(positions), *mask.shape), bool)
    try:
        for index, cloth in enumerate(positions):
            masks[index], images = scene.frame(index, cloth)
            if index == 0:
                masks[0] = mask
                if images:
                    images[0] = first
            for video, frame in zip(videos, images):
                video.write(frame)
    finally:
        for video in videos:
            video.close()
    np.savez_compressed(args.out / 'masks.npz', towel=masks)


if __name__ == '__main__':
    main()
