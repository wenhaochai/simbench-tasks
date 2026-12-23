"""python sim.py IN OUT [--render]"""
import os, sys, json
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
sys.dont_write_bytecode = True
import numpy as np, cv2
cv2.setNumThreads(1)
from scene import simulate
from render import MaskRenderer
from init import initial_pose

def main():
    args = [a for a in sys.argv[1:] if a != '--render']
    if len(args) != 2:
        sys.exit(__doc__)
    inp, out = args
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params.json')) as f:
        P = json.load(f)
    p, camp = P['phys'], P['camera']
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_pot.png'), cv2.IMREAD_GRAYSCALE)
    rb = np.load(os.path.join(inp, 'robot.npz'))
    t, state = rb['t'].astype(float), rb['state'].astype(float)
    pot0 = initial_pose(p, camp, mask, first)          # fitted to the first frame only
    pose, tip, fing = simulate(p, t, state, pot0)      # one run, start to end
    os.makedirs(out, exist_ok=True)
    masks = MaskRenderer(p, camp, scale=3).masks(pose, tip, fing)
    np.savez_compressed(os.path.join(out, 'masks.npz'), pot=masks.astype(bool))
    if '--render' in sys.argv:
        from video import make_videos
        make_videos(out, p, camp, first, mask, pose, tip, fing)

if __name__ == '__main__':
    main()
