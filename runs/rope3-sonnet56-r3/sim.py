#!/usr/bin/env python
"""python sim.py IN OUT [--render]"""
import os, sys, json
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
sys.dont_write_bytecode = True
import numpy as np, cv2
cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import physics, perceive, core

def main(inp, out, render):
    os.makedirs(out, exist_ok=True)
    p = dict(physics.P0, **json.load(open(os.path.join(HERE, 'params.json'))))
    img = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_rope.png'), 0)
    rob = np.load(os.path.join(inp, 'robot.npz'))
    joints, gripper = rob['joints'].astype(float), rob['gripper'].astype(float)
    start = perceive.rope_start(img, mask, p['length'])
    nodes, rots, jaws = physics.simulate(p, start, joints, gripper)
    np.savez_compressed(os.path.join(out, 'masks.npz'), rope=core.masks(p, joints, nodes, rots, jaws))
    if render:
        import render as rd
        rd.videos(out, img, p, joints, nodes, rots, jaws, perceive.segment(img, mask)[0])

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], '--render' in sys.argv[3:])
