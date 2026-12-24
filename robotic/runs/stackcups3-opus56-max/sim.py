#!/usr/bin/env python
"""Simulator of the cup-stacking scene.   python sim.py IN OUT [--render]
The recorded joints move the arm, the recorded opening is the set point of a force-limited gripper drive. The three cups are
free rigid bodies (6 dof each) which only feel gravity and the contact/friction forces that MuJoCo computes."""
import os, sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'LP_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time
import numpy as np, cv2
cv2.setNumThreads(1)
import physics, view

def main():
    t0 = time.time(); inp, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    rob = dict(np.load(os.path.join(inp, 'robot.npz')))
    mask0 = cv2.imread(os.path.join(inp, 'mask_cups.png'), 0) > 0
    xy = view.fit_cups(mask0)                                  # start state from the first frame
    print('start', np.round(xy, 4).tolist(), 'time %.1f' % (time.time()-t0), flush=True)
    run = physics.simulate(rob, xy)                            # one run, first frame to last
    print('physics done %.1f' % (time.time()-t0), flush=True)
    masks = view.cup_masks(rob, run)
    np.savez_compressed(os.path.join(out, 'masks.npz'), cups=masks)
    print('masks done %.1f' % (time.time()-t0), flush=True)
    if '--render' in sys.argv:
        import render
        render.render(inp, out, rob, run)
        print('render done %.1f' % (time.time()-t0), flush=True)
    return run

if __name__ == '__main__':
    main()
