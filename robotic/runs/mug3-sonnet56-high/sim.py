"""python sim.py IN OUT [--render]

IN:  first.png, mask_mug.png, robot.npz
OUT: masks.npz (and camera.mp4, novel.mp4 with --render)

1. perception: pose of the mug tree and of the mug on the table, from the first frame
2. physics:    one MuJoCo run; the robot motion drives the gripper, the mug moves only by contact and gravity
3. render:     visible part of the mug as the calibrated camera sees it (and the videos)
"""
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
sys.dont_write_bytecode = True

import time
import numpy as np
import cv2

cv2.setNumThreads(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import perception
import physics
import render
import scene


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    if len(args) != 2:
        sys.exit('usage: python sim.py IN OUT [--render]')
    src, dst = args
    os.makedirs(dst, exist_ok=True)
    t0 = time.time()
    first = cv2.imread(os.path.join(src, 'first.png'), cv2.IMREAD_COLOR)
    mask = cv2.imread(os.path.join(src, 'mask_mug.png'), cv2.IMREAD_GRAYSCALE)
    robot = dict(np.load(os.path.join(src, 'robot.npz')))

    tree_pose, _ = perception.detect_tree(first)
    mug_pose, _ = perception.detect_mug(mask)
    print(f'start state: tree {np.round(tree_pose, 3)}, mug {np.round(mug_pose, 3)} ({time.time() - t0:.1f} s)', flush=True)

    z = scene.TABLE_Z
    tree_pose, mug_pose = scene.scaled(tree_pose, z), scene.scaled(mug_pose, z)
    mug, tree = scene.mug_dims(z), scene.tree_dims(z)
    mug_T, opening, hand_T, pegs = physics.simulate(robot, tree_pose, mug_pose)
    print(f'simulated ({time.time() - t0:.1f} s)', flush=True)

    masks = render.make_masks(mug_T, opening, hand_T, tree_pose, mug, tree, z)
    np.savez_compressed(os.path.join(dst, 'masks.npz'), mug=masks)
    print(f'masks written ({time.time() - t0:.1f} s)', flush=True)

    if '--render' in argv:
        import video
        video.render_videos(dst, first, mask, robot, tree_pose, mug, tree, z, mug_T, opening, hand_T, pegs)
        print(f'videos written ({time.time() - t0:.1f} s)', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
