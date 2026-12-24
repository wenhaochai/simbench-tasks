"""python sim.py IN OUT [--render]

Reads IN/first.png, IN/mask_door.png, IN/robot.npz; writes OUT/masks.npz (and camera.mp4, novel.mp4).
The only thing fitted to IN is the start pose of the box (from the first-frame door mask). One MuJoCo run
follows: the recorded joints drive the robot, everything else moves through contact, friction and gravity.
"""
import json
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scene
import render


def main(in_dir, out_dir, do_render):
    t0 = time.time()
    cv2.setNumThreads(1)
    os.makedirs(out_dir, exist_ok=True)
    P = json.load(open(os.path.join(HERE, 'params.json')))
    mask = cv2.imread(os.path.join(in_dir, 'mask_door.png'), cv2.IMREAD_GRAYSCALE)
    rec = np.load(os.path.join(in_dir, 'robot.npz'))
    t, joints, gripper = rec['t'].astype(float), rec['joints'].astype(float), rec['gripper'].astype(float).reshape(-1)

    pose = scene.fit_box_pose(mask > 127)
    pose = scene.refine_box_pose(P, mask > 127, pose, joints, gripper, verbose=True)
    for halvings in range(3):
        try:
            states = scene.simulate(dict(P, dt=P['dt'] / 2 ** halvings), pose, t, joints, gripper)
            break
        except FloatingPointError:  # numerical blow-up only: repeat with a finer time step
            if halvings == 2:
                raise
    print(f'simulated {len(t)} frames in {time.time() - t0:.1f} s; final door angle '
          f'{np.degrees(states["theta"][-1]):.1f} deg')

    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), door=render.door_masks(P, states))
    print(f'masks written at {time.time() - t0:.1f} s')

    if do_render:
        import video
        first = cv2.imread(os.path.join(in_dir, 'first.png'))
        video.render_videos(P, first, states, out_dir)
        print(f'videos written at {time.time() - t0:.1f} s')


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--render']
    if len(args) != 2:
        sys.exit(__doc__)
    main(args[0], args[1], '--render' in sys.argv[1:])
