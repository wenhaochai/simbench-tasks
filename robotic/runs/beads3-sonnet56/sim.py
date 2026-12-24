"""python sim.py IN OUT [--render]"""
import os, sys, json
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
cv2.setNumThreads(1)
from scene import Camera, LAG, HERE
from model import DEFAULT, init_beads, simulate, occluder, bead_mask

def main(inp, out, do_render):
    os.makedirs(out, exist_ok=True)
    prm = dict(DEFAULT)
    prm.update(json.load(open(os.path.join(HERE, 'params.json'))))
    robot = dict(np.load(os.path.join(inp, 'robot.npz')))
    mask = cv2.imread(os.path.join(inp, 'mask_beads.png'), cv2.IMREAD_GRAYSCALE) > 127
    n = len(robot['t'])
    x0, rad = init_beads(mask, prm)
    if len(rad):
        X = simulate(robot, x0, rad, prm)
    else:
        X = np.zeros((n, 0, 3), np.float32)
    cam = Camera()
    lag = LAG + prm['lag']
    beads = np.zeros((n, 224, 224), bool)
    for k in range(n):
        beads[k] = bead_mask(X[k], rad, cam, prm['draw_r']) & ~occluder(robot, lag + k - LAG, cam)
    np.savez_compressed(os.path.join(out, 'masks.npz'), beads=beads)
    if do_render:
        from render import render
        first = cv2.cvtColor(cv2.imread(os.path.join(inp, 'first.png')), cv2.COLOR_BGR2RGB)
        render(out, first, mask, robot, X, rad, prm['draw_r'], lag)

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--render']
    main(args[0], args[1], '--render' in sys.argv[1:])
