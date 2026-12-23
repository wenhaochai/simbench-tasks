"""python sim.py IN OUT [--render]"""
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import physics
import scene

cv2.setNumThreads(1)


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rob = dict(np.load(f'{src}/robot.npz'))
    first = cv2.imread(f'{src}/first.png')
    mask = cv2.imread(f'{src}/mask_door.png', 0) > 127
    theta0, dx, dz = scene.fit_start(mask, rob)         # start state, from the first frame only
    physics.BUTTON_X += dx                              # the button moves with the oven
    physics.BUTTON_Z += dz
    angles, button = physics.simulate(rob, theta0)      # one run, start to end
    cam = scene.Camera()
    door = np.stack([scene.door_mask(cam, rob, i, angles[i]) for i in range(len(angles))])
    np.savez_compressed(f'{out}/masks.npz', door=door)
    print(f'start angle {np.degrees(theta0):.1f} deg, oven shift {dx * 1000:.1f} {dz * 1000:.1f} mm, '
          f'largest angle {np.degrees(angles.max()):.1f} deg, final {np.degrees(angles[-1]):.1f} deg')
    if '--render' in sys.argv:
        import render
        render.render_videos(out, first, rob, angles, button)


if __name__ == '__main__':
    main()
