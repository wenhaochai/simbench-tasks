"""python sim.py IN OUT [--render]"""
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
sys.dont_write_bytecode = True

import numpy as np
import cv2

cv2.setNumThreads(1)

import scene
import perceive
import physics
import masks as maskmod


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if len(args) != 2:
        sys.exit(__doc__)
    inp, out = args
    render = '--render' in sys.argv
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mug_mask = cv2.imread(os.path.join(inp, 'mask_mug.png'), 0) > 127
    with np.load(os.path.join(inp, 'robot.npz')) as z:
        rec = {k: z[k] for k in z.files}

    mug_pose, mug_cost = perceive.fit_mug(mug_mask)
    tree_pose, tree_cost = perceive.fit_tree(first)
    print(f'mug  x={mug_pose[0]:.4f} y={mug_pose[1]:.4f} yaw={mug_pose[2]:.3f} (mismatch {mug_cost:.3f})')
    print(f'tree x={tree_pose[0]:.4f} y={tree_pose[1]:.4f} yaw={tree_pose[2]:.3f} (mismatch {tree_cost:.3f})')
    print(f'start state fitted in {time.time() - t0:.1f} s', flush=True)

    t1 = time.time()
    run = physics.simulate(rec, mug_pose, tree_pose)
    print(f'simulated {len(run["tf"])} frames in {time.time() - t1:.1f} s, '
          f'final mug position {np.round(run["mug"][-1, :3], 3).tolist()}', flush=True)

    t1 = time.time()
    masks = maskmod.visible_masks(rec, run, tree_pose)
    np.savez_compressed(os.path.join(out, 'masks.npz'), mug=masks)
    print(f'masks rendered in {time.time() - t1:.1f} s', flush=True)

    if render:
        import video
        t1 = time.time()
        video.write_videos(out, first, mug_mask, rec, run, tree_pose)
        print(f'videos rendered in {time.time() - t1:.1f} s', flush=True)
    print(f'total {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
