"""python sim.py IN OUT [--render]      IN: first.png, mask_block.png, robot.npz      OUT: masks.npz (+ camera.mp4, novel.mp4)"""
import os, sys
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
import numpy as np, cv2
cv2.setNumThreads(1)
import physics, masks, robot
from clock import row_times
from startpose import fit_start

def run(src):
    first = cv2.imread(os.path.join(src, 'first.png')); mask = cv2.imread(os.path.join(src, 'mask_block.png'), 0)
    z = np.load(os.path.join(src, 'robot.npz')); t, state = z['t'].astype(float), z['state'].astype(float)
    if not state[:, 3:6].any(): state[:, 3:6] = 1.8, 0, 0.9                   # no orientation given: gripper straight down
    t = t-t[0]; state[:, 3:6] = np.unwrap(state[:, 3:6], axis=0, period=3.6)  # angles jump between -180 and +180 degrees
    start = fit_start(first, mask); rows = row_times(t, state)              # block on the table; time stamps of the robot rows
    traj = physics.simulate(rows, state, start, t)                           # one run, first frame to last
    st = np.stack([np.interp(t, rows, state[:, c]) for c in range(7)], 1)    # robot at the time of each image (for drawing)
    return first, mask, t, st, traj

def main(src, dst, render=False, raw=False):
    os.makedirs(dst, exist_ok=True); first, mask, t, st, traj = run(src)
    tcp = st[:, :3]*0.1; parts = [robot.occluders(st[i], traj[i, 7:11], 0. if raw else masks.P['margin']) for i in range(len(t))]
    M = masks.silhouettes(traj, tcp, lambda i: parts[i], mask, raw=raw, rots=[robot.rot(q) for q in st])
    np.savez_compressed(os.path.join(dst, 'masks.npz'), block=M)
    if render:
        import render as rd
        rd.videos(first, mask, t, st, traj, dst)

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    main(a[0], a[1], '--render' in sys.argv, '--raw' in sys.argv)
