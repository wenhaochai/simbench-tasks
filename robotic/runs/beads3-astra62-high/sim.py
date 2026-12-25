import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from appearance import Renderer, Movie
from pack import Pack, MATERIAL
from scene import Arms


def seed_mask(mask, arms):
    # A few bright red reflections on the raised brush can be marked as beads.
    seed = mask.copy()
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    seen = np.isfinite(arms.raster(0, painted=False)[1]) | arms.initial_mask.astype(bool)
    seen = cv2.dilate(seen.astype('uint8'), np.ones((5,5), np.uint8))
    for j in range(1, len(stats)):
        if stats[j, -1] < mask.sum()*.035:
            comp = labels == j
            if seen[comp].mean() > .5:
                seed[comp] = False
    return seed


def visible_mask(zr, zb):
    alpha = cv2.resize((zb < zr).astype('f'), (224,224), interpolation=cv2.INTER_AREA)
    alpha = cv2.GaussianBlur(alpha, (3,3), .53)
    return cv2.medianBlur((alpha >= MATERIAL['thresh']).astype('uint8'), 3).astype(bool)


def run(src, out, render):
    cv2.setNumThreads(1)
    if hasattr(os, 'sched_getaffinity'):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    out.mkdir(exist_ok=True, parents=True)
    first = cv2.imread(str(src / 'first.png'))
    mask = cv2.imread(str(src / 'mask_beads.png'), cv2.IMREAD_GRAYSCALE) > 0
    with np.load(src / 'robot.npz') as robot:
        times = robot['t']
        arms = Arms(robot)
    arms.set_initial(first)
    masks = np.empty((len(times),224,224), bool)
    masks[0] = mask
    with ExitStack() as resources:
        bed = Pack(first, seed_mask(mask, arms), arms)
        resources.callback(bed.close)
        bed.settle()
        if render:
            renderer = Renderer(first, mask, arms)
            camera = Movie(out / 'camera.mp4')
            resources.callback(camera.close)
            novel = Movie(out / 'novel.mp4')
            resources.callback(novel.close)
            camera.write(first)
            novel.write(renderer.novel(arms, bed, 0))
        for i in range(1, len(times)):
            bed.advance(i, times[i]-times[i-1])
            arm, zr = arms.raster(i, 2, bed=bed, painted=render)
            beads, zb = bed.render(2)
            masks[i] = visible_mask(zr, zb)
            if render:
                camera.write(renderer.compose(arm, zr, beads, zb, bed, None))
                novel.write(renderer.novel(arms, bed, i))
    np.savez_compressed(out / 'masks.npz', beads=masks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    run(args.input, args.output, args.render)
