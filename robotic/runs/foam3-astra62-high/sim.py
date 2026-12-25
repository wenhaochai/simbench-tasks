"""Predict the visible tray mask and optionally render both views."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
import json
from pathlib import Path
import cv2
import numpy as np

from dynamics import simulate
from graphics import MovingScene, Renderer
from physics import dimensions, drives, arm_frames, FLOOR_REF, DIM_REF
from scene import ROOT, CAL, fit_start, tray, relief


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    first = cv2.imread(str(args.input / 'first.png'))
    mask = cv2.imread(str(args.input / 'mask_foam.png'), cv2.IMREAD_GRAYSCALE) > 0
    with np.load(args.input / 'robot.npz') as archive:
        data = dict(archive)
    c = json.loads((ROOT / 'material.json').read_text())
    dims = dimensions(c['floor'])
    start = fit_start(mask, first, tray(*DIM_REF), FLOOR_REF)
    start[:2] = CAL[5:7] + (start[:2] - CAL[5:7]) * (dims[0]/DIM_REF[0])
    boxes = relief(tray(*dims), dims[0], dims[2], c['inset'], c['rise'])
    frames = arm_frames(data)
    drive = drives(data, frames, c)
    # Base registration is global and applies to every link of each arm.
    offsets = [np.array([c['lx'], c['ly'], 0]), np.array([c['rx'], c['ry'], c['rz']])]
    for j, offset in enumerate(offsets):
        for col in (0, 9, 16, 23):
            col += 30*j
            drive[1][:,col:col+3] += offset
        frames[j] = [(p+offset,r) for p,r in frames[j]]
    states = simulate(boxes, dims, start, drive, c)
    scene = MovingScene(boxes, states, frames, data, c)
    masks = np.empty((len(states), *mask.shape), bool)
    writers = []
    try:
        if args.render:
            renderer = Renderer(scene, first, mask)
            for name in ('camera', 'novel'):
                writer = cv2.VideoWriter(str(args.output / (name+'.mp4')),
                                         cv2.VideoWriter_fourcc(*'mp4v'), 10., (640,480))
                if not writer.isOpened():
                    raise RuntimeError(f'Could not open {name}.mp4')
                writers.append(writer)
        for t in range(len(states)):
            if args.render:
                (camera, visible), (novel, _) = renderer.render(t)
                writers[0].write(camera if t else first)
                writers[1].write(novel)
            else:
                visible = scene.mask(t)
            masks[t] = visible if t else mask
    finally:
        for writer in writers:
            writer.release()
    np.savez_compressed(args.output / 'masks.npz', foam=masks)


if __name__ == '__main__':
    main()
