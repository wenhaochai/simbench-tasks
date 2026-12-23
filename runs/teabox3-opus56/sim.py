"""python sim.py IN OUT [--render]"""
import os, sys
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
cv2.setNumThreads(1)
from scene import load
from start import start_pose
from physics import simulate
import render
def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; src, out = a[:2]; os.makedirs(out, exist_ok=True)
    p = load(); img = cv2.imread(f'{src}/first.png'); mask = cv2.imread(f'{src}/mask_door.png', 0)
    r = np.load(f'{src}/robot.npz'); J = np.c_[r['joints'], r['gripper']]; t = r['t']
    pose = start_pose(p, img, mask)                       # start state from the first frame
    P, R, A = simulate(p, pose, t, J)                     # one forward run
    np.savez_compressed(f'{out}/masks.npz', door=render.masks(p, P, R))
    if '--render' in sys.argv:
        import video
        video.write(p, pose, img, P, R, out)
if __name__ == '__main__': main()
