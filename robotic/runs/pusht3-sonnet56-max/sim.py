#!/usr/bin/env python
"""python sim.py IN OUT [--render]
Simulates the T-block pushed by the robot's stick from the first frame and the recorded stick positions."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, json
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
from geo import Cam, silhouette, fit_pose
import physics

def load(path):
    with open(os.path.join(HERE, path)) as f: return json.load(f)

def main():
    args = [a for a in sys.argv[1:] if a != '--render']
    if len(args) != 2: sys.exit(__doc__)
    inp, out = args; render = '--render' in sys.argv
    cv2.setNumThreads(1)
    G, P = load('geom.json'), load('params.json')
    cam = Cam(G['cam'])
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_T.png'), cv2.IMREAD_GRAYSCALE) > 127
    R = np.load(os.path.join(inp, 'robot.npz'))
    t, tip = np.asarray(R['t'], float), np.asarray(R['tip'], float)
    good = np.isfinite(tip).all(1)                     # fill gaps in the recorded motion, if any
    if not good.all():
        tip = np.stack([np.interp(t, t[good], tip[good, k]) for k in (0, 1)], 1)
    q0, cost = fit_pose(cam, G['dims'], G['h'], mask)  # start pose of the block from the first mask
    poses = physics.simulate(P, G['dims'], t, tip, q0)
    masks = np.array([silhouette(cam, G['dims'], G['h'], p) for p in poses])
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, 'masks.npz'), T=masks)
    if render:
        import video
        video.render(out, G, P, cam, first, mask, t, tip, poses)

if __name__ == '__main__':
    main()
