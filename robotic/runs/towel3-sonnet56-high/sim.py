"""python sim.py IN OUT [--render]

IN:  first.png, mask_towel.png, robot.npz
OUT: masks.npz (towel: visible towel per frame), and with --render camera.mp4 and novel.mp4
"""
import os
import sys

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2          # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    inp, out = sys.argv[1], sys.argv[2]
    render = '--render' in sys.argv[3:]
    import robot
    import scene
    rob = dict(np.load(os.path.join(inp, 'robot.npz')))
    mask = cv2.imread(os.path.join(inp, 'mask_towel.png'), cv2.IMREAD_GRAYSCALE)
    first = cv2.imread(os.path.join(inp, 'first.png'), cv2.IMREAD_COLOR)
    os.makedirs(out, exist_ok=True)

    traj, par = scene.run_sim(rob, mask)                      # one run, first frame to last
    masks = robot.towel_masks(rob, par, traj)
    np.savez_compressed(os.path.join(out, 'masks.npz'), towel=masks)
    if render:
        import render as rd
        rd.render_videos(out, first, mask, rob, par, traj)


if __name__ == '__main__':
    main()
