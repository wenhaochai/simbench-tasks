"""python sim.py IN OUT [--render]"""
import json
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

from perceive import initial_state          # noqa: E402
from scene import simulate, table_height    # noqa: E402
from view import Camera, ball_mask          # noqa: E402

cv2.setNumThreads(1)


def load(in_dir):
    img = cv2.imread(os.path.join(in_dir, 'first.png'))
    mask = cv2.imread(os.path.join(in_dir, 'mask_ball.png'), cv2.IMREAD_GRAYSCALE) > 127
    robot = dict(np.load(os.path.join(in_dir, 'robot.npz')))
    return img, mask, robot


def run(in_dir, phys=None, init_override=None, keep_geoms=True, prm=None):
    from render import scene_from_model
    if prm is None:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params.json')) as fh:
            prm = json.load(fh)
    img, mask, robot = load(in_dir)
    cam = Camera(R.from_rotvec(prm['rvec']).as_matrix(), prm['tvec'], prm['f'], prm['k1'])
    init = initial_state(img, mask, cam, prm, table_height(prm))
    init.update(init_override or {})
    model, frames = simulate(robot, prm, init, phys=dict(prm.get('phys', {}), **(phys or {})), keep_geoms=keep_geoms)
    masks = np.array([ball_mask(cam, f['ball'], init['ball_radius'], scene_from_model(model, f, 'occluders'))
                      for f in frames])
    return dict(img=img, mask=mask, robot=robot, cam=cam, prm=prm, init=init, model=model, frames=frames, masks=masks)


def main():
    args = [a for a in sys.argv[1:] if a != '--render']
    if len(args) != 2:
        sys.exit(__doc__)
    in_dir, out_dir = args
    os.makedirs(out_dir, exist_ok=True)
    res = run(in_dir)
    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), ball=res['masks'])
    if '--render' in sys.argv:
        from render import render_videos
        render_videos(out_dir, res['img'], res['mask'], res['cam'], res['model'], res['frames'],
                      table_height(res['prm']), res['init']['ball_radius'])


if __name__ == '__main__':
    main()
