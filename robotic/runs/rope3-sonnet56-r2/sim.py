#!/usr/bin/env python
"""python sim.py IN OUT [--render]"""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
sys.dont_write_bytecode = True
import numpy as np, cv2
import model as M

def main():
    cv2.setNumThreads(1)
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    first = cv2.imread(os.path.join(src, 'first.png'))
    mask = cv2.imread(os.path.join(src, 'mask_rope.png'), 0) > 127
    rob = dict(np.load(os.path.join(src, 'robot.npz')))
    p = M.params()
    X, rad, isbead = M.simulate(first, mask, rob, p)          # one run, first frame to last
    zr = M.robot_depth(rob, p)                                 # the arm hides what is behind it
    rope = np.stack([M.rope_mask(X[k], rad, zr[k]) for k in range(len(X))])
    np.savez_compressed(os.path.join(out, 'masks.npz'), rope=rope)
    if '--render' in sys.argv[3:]:
        import render
        render.render(out, first, mask, rob, p, X, rad, isbead)

if __name__ == '__main__':
    main()
