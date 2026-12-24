"""Usage: python sim.py IN OUT [--render]"""
import os, sys, json
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np, cv2
cv2.setNumThreads(1)
sys.dont_write_bytecode = True
from world import *
from mesh import *

def params():
    P = dict(P0)
    f = os.path.join(HERE, 'params.json')
    if os.path.exists(f): P.update(json.load(open(f)))
    return P

def main():
    inp, outp = sys.argv[1], sys.argv[2]
    P = params()
    r = np.load(os.path.join(inp, 'robot.npz'))
    t, joints, grip = r['t'].astype(float), r['joints'].astype(float), r['gripper'].astype(float)
    mask = cv2.imread(os.path.join(inp, 'mask_band.png'), 0) > 127
    X = simulate(P, t, joints, grip, mask)
    band = band_masks(P, X, joints, grip)
    os.makedirs(outp, exist_ok=True)
    np.savez_compressed(os.path.join(outp, 'masks.npz'), band=band)
    if '--render' in sys.argv:
        from render import render
        render(P, X, joints, grip, cv2.imread(os.path.join(inp, 'first.png')), mask, outp)

if __name__ == '__main__':
    main()
