"""Robot brush and bead simulator. Usage: python sim.py IN OUT [--render]."""
import os
for key in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS']:
    os.environ[key] = '1'

import argparse
from pathlib import Path
import cv2
import numpy as np
import scene
import render


def simulate(source, target, make_videos):
    cv2.setNumThreads(1)
    target.mkdir(parents=True, exist_ok=True)
    opt = scene.params
    mask = cv2.imread(str(source/'mask_beads.png'), cv2.IMREAD_GRAYSCALE) > 0
    with np.load(source/'robot.npz') as data:
        arms = [scene.Arm(data, side) for side in range(2)]
    grains = scene.populate(mask, opt)
    xy = scene.dynamics(arms, grains, opt)
    models = render.Models(arms, opt)
    occlusion = np.stack(list(render.visibility(models)))
    visible = scene.silhouette(xy, grains, occlusion, opt)
    beads = visible.repeat(2, axis=1).repeat(2, axis=2)
    np.savez_compressed(target/'masks.npz', beads=beads)
    if make_videos:
        first = cv2.imread(str(source/'first.png'))[:, :, ::-1]
        render.video(target/'camera.mp4', models, grains, xy, scene.camera, 3, first)
        render.video(target/'novel.mp4', models, grains, xy, render.novel_camera(), 2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    simulate(args.source, args.target, args.render)
