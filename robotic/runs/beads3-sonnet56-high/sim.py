#!/usr/bin/env python
"""python sim.py IN OUT [--render]"""
import os, sys, time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np, cv2
import scene


def main():
    args = [a for a in sys.argv[1:] if a != '--render']
    if len(args) != 2:
        sys.exit('usage: python sim.py IN OUT [--render]')
    src, out = args
    cv2.setNumThreads(1)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    with np.load(os.path.join(src, 'robot.npz')) as d:
        data = {k: d[k] for k in d.files}
    mask0 = cv2.imread(os.path.join(src, 'mask_beads.png'), 0)
    first = cv2.imread(os.path.join(src, 'first.png'))
    prm = scene.load_params()
    masks, pos, strands, robot, occ = scene.simulate(data, mask0, prm)
    np.savez_compressed(os.path.join(out, 'masks.npz'), beads=masks)
    print(f'{robot.n} frames, {pos.shape[1]} beads, masks in {time.time() - t0:.1f} s', flush=True)
    if '--render' in sys.argv:
        import render
        render.render(out, first, mask0, prm['ztable'], strands, robot, pos, prm)
        print(f'videos in {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
