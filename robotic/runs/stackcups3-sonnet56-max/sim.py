"""python sim.py IN OUT [--render]

IN:  first.png, mask_cups.png, robot.npz      OUT: masks.npz (and camera.mp4, novel.mp4 with --render)
1. fit the three cup positions on the table to the first mask,
2. simulate them as free rigid bodies; the recorded robot motion only moves the robot's own parts,
3. draw cups and robot in the calibrated camera and keep the visible cup pixels."""
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
sys.dont_write_bytecode = True

import cv2
import numpy as np

import model as M
import physics as PH
import render as RD

cv2.setNumThreads(1)


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    if len(args) != 2:
        sys.exit(__doc__)
    inp, out = args
    os.makedirs(out, exist_ok=True)
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_cups.png'), cv2.IMREAD_GRAYSCALE)
    rob = dict(np.load(os.path.join(inp, 'robot.npz')))
    rob['t'] = np.asarray(rob['t'], float) - float(rob['t'][0])

    cup_xy, iou = PH.estimate_cups(mask)
    print('cups on the table (x, y):', np.round(cup_xy, 3).tolist(), 'mask IoU %.3f' % iou, flush=True)
    poses = PH.simulate(rob, cup_xy)             # one run of the simulation, first frame to last

    cam, scene = M.Camera(), RD.Scene()
    masks = np.zeros((len(rob['t']), M.H, M.W), bool)
    for k, t in enumerate(rob['t']):
        q, g = RD.robot_state(rob, t)
        masks[k] = scene.mask(cam, poses[k], q, g)
    np.savez_compressed(os.path.join(out, 'masks.npz'), cups=masks)
    print('wrote masks.npz', flush=True)

    if '--render' in argv:
        import video
        video.render_videos(out, first, mask, rob, poses)
        print('wrote camera.mp4, novel.mp4')


if __name__ == '__main__':
    main(sys.argv[1:])
