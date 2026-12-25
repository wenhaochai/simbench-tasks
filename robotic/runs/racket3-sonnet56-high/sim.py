"""python sim.py IN OUT [--render]

Simulates the scene of IN (first.png, mask_ball.png, robot.npz) and writes OUT/masks.npz (visible part of the ball
per frame); with --render also OUT/camera.mp4 and OUT/novel.mp4."""
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

import camera
import detect
import params as P
import physics
import render


def load(in_dir):
    img = cv2.imread(os.path.join(in_dir, 'first.png'), cv2.IMREAD_COLOR)
    mask = cv2.imread(os.path.join(in_dir, 'mask_ball.png'), cv2.IMREAD_GRAYSCALE) > 127
    with np.load(os.path.join(in_dir, 'robot.npz')) as z:
        rec = {k: np.asarray(z[k], float) for k in z.files}
    return img, mask, rec


def main(in_dir, out_dir, make_videos=False):
    cv2.setNumThreads(1)
    os.makedirs(out_dir, exist_ok=True)
    img, mask, rec = load(in_dir)
    cam = camera.recorded()

    # start state, from the first frame only
    ball0 = detect.ball_start(cam, mask)
    pose = detect.racket_start(cam, img, rec)
    colours = detect.colours(img, mask)

    # one run of the physics over the whole recording
    sim = physics.simulate(rec, ball0, pose)

    arm_pts = render.arm_points(rec)
    n = len(rec['t'])
    masks = np.zeros((n, P.IMG_H, P.IMG_W), bool)
    for k in range(n):
        masks[k] = render.ball_mask(cam, sim, rec, k, arm_pts, colours)
    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), ball=masks)

    if make_videos:
        import video
        video.render_videos(out_dir, cam, img, rec, mask, pose, sim, arm_pts, colours)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--render']
    if len(args) != 2:
        sys.exit('usage: python sim.py IN OUT [--render]')
    main(args[0], args[1], '--render' in sys.argv[1:])
