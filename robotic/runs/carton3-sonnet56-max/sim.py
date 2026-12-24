"""python sim.py IN OUT [--render]"""
import json
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2
import scene
import physics
import render

cv2.setNumThreads(1)


def main(in_dir, out_dir, with_video):
    os.makedirs(out_dir, exist_ok=True)
    P = json.load(open(os.path.join(scene.HERE, 'params.json')))
    cam = scene.Camera.calibrated()
    motion = scene.Motion(os.path.join(in_dir, 'robot.npz'))
    mask = cv2.imread(os.path.join(in_dir, 'mask_box.png'), cv2.IMREAD_GRAYSCALE) > 127
    pose, up = scene.fit_box(mask, cam, scene.CAL['dims'], scene.CAL['zt'])
    print(f'box start: x {pose[0]:.3f} y {pose[1]:.3f} yaw {pose[2]:.3f} resting face {up}', flush=True)
    hand = scene.Hand.from_params(P)
    sim = physics.simulate(motion, pose, up, P, hand)
    joints, _ = motion.at(np.clip(motion.t - P['lag'] * 0.1, 0, None))
    box = render.masks(cam, hand, joints, sim)
    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), box=box)
    if with_video:
        import video
        first = cv2.imread(os.path.join(in_dir, 'first.png'))
        video.render_videos(out_dir, first, mask, cam, hand, motion, sim, joints)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--render']
    main(args[0], args[1], '--render' in sys.argv)
