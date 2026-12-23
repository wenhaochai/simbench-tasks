"""usage: python sim.py IN OUT [--render]"""
import os, sys
sys.dont_write_bytecode = True
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from core import *
cv2.setNumThreads(1)

def main(inp, out, render):
    rob = dict(np.load(os.path.join(inp, 'robot.npz')))
    mask = cv2.imread(os.path.join(inp, 'mask_box.png'), 0)
    p = load_params()
    pose0 = fit_box_pose(mask, CAL['dims'])          # only the start state uses the image
    states, dims = simulate(rob, pose0, p)           # one run, first frame to last
    masks = np.array([box_mask(s, dims, rob['joints'][k], p) for k, s in enumerate(states)])
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, 'masks.npz'), box=masks)
    if render:
        from render import render_all
        render_all(out, cv2.imread(os.path.join(inp, 'first.png')), rob, states, dims, p)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], '--render' in sys.argv[3:])
