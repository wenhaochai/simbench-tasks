#!/usr/bin/env python
"""python sim.py IN OUT [--render]"""
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
sys.dont_write_bytecode = True                      # the submission folder is read-only
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

import init
import masks
import physics

cv2.setNumThreads(1)


def main():
    args = [a for a in sys.argv[1:] if a != '--render']
    render_videos = '--render' in sys.argv[1:]
    if len(args) != 2:
        sys.exit(__doc__)
    src, dst = args
    os.makedirs(dst, exist_ok=True)
    rec = np.load(os.path.join(src, 'robot.npz'))
    t, state = rec['t'].astype(float), rec['state'].astype(float)
    mask = cv2.imread(os.path.join(src, 'mask_pot.png'), cv2.IMREAD_GRAYSCALE) > 127
    first = cv2.imread(os.path.join(src, 'first.png'), cv2.IMREAD_COLOR)

    # start state from the first frame, then one run of the physics over the whole recording
    x, y, yaw, z, iou = init.fit_pot(mask, state[0], first)
    print(f'pot start: x {x:.3f} y {y:.3f} z {z:.3f} yaw {np.degrees(yaw):.0f} deg, outline IoU {iou:.2f}')
    res = physics.simulate(state, t, (x, y), yaw, z)
    pot = masks.predict(res)
    np.savez_compressed(os.path.join(dst, 'masks.npz'), pot=pot)
    if render_videos:
        import render
        render.camera_video(os.path.join(dst, 'camera.mp4'), res, first, mask)
        render.novel_video(os.path.join(dst, 'novel.mp4'), res, first, mask)


if __name__ == '__main__':
    main()
