"""python sim.py IN OUT [--render] : simulate the foam box pushed by the two recorded arms."""
import os, sys
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
import numpy as np, cv2
from simcore import Sim, P0
from startfit import camera, fit_start
from scene import Scene
cv2.setNumThreads(1)


def main(inp, out, render=False):
    rob = dict(np.load(os.path.join(inp, 'robot.npz')))
    img = cv2.imread(os.path.join(inp, 'first.png')); mask = cv2.imread(os.path.join(inp, 'mask_foam.png'), 0)
    os.makedirs(out, exist_ok=True); P = dict(P0)
    # 1. start pose of the box from the first frame (dark pixels are the robot)
    dark = cv2.dilate((cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 75).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    start, _ = fit_start(P, mask, dark)
    # 2. one run of the physics, from the first frame to the last
    pos, rot, joints = Sim(rob, P).run(*start)
    # 3. what the recorded camera sees
    sc = Scene(P, camera(P))
    M = np.array([sc.visible_foam(p, R, j) for p, R, j in zip(pos, rot, joints)])
    np.savez_compressed(os.path.join(out, 'masks.npz'), foam=M)
    print('start (x, y, yaw):', np.round(start, 4), 'frames:', len(M))
    if render:
        from render import render_videos
        render_videos(P, img, pos, rot, joints, out)


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    main(a[0], a[1], '--render' in sys.argv)
