"""python sim.py IN OUT [--render]"""
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
sys.dont_write_bytecode = True

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene as S
import raycast as rc
import physics
import vision
from masks import visible_masks
from robot_model import Arm

cv2.setNumThreads(1)


def load(indir):
    r = np.load(os.path.join(indir, 'robot.npz'))
    img = cv2.cvtColor(cv2.imread(os.path.join(indir, 'first.png')), cv2.COLOR_BGR2RGB)
    red = cv2.imread(os.path.join(indir, 'mask_cube.png'), 0) > 127
    return (r['t'].astype(float), r['joints'].astype(float), r['gripper'].astype(float)), img, red


def initial_state(robot, img, red, P, cam, arm):
    t, joints, gripper = robot
    path = physics.robot_path(t, joints, gripper, P)
    posed = arm.posed(path['q'][0], path['jaw'][0])
    robot_mask = np.isfinite(rc.depth_map(cam, posed))
    near = cv2.dilate(robot_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    pts = vision.contour_points(red, keep=~near)
    if len(pts) < 12:
        pts = vision.contour_points(red)
    red_pose, _ = vision.fit_cube_pose(cam, pts, P['cube'], P['zt'])
    black_pose = None
    black = vision.find_black_cube(img, robot_mask, red)
    if black is not None:
        bpts = vision.contour_points(black)
        if len(bpts) >= 12:
            black_pose, _ = vision.fit_cube_pose(cam, bpts, P['black'], P['zt'])
    return red_pose, black_pose, path, black, robot_mask


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    if len(args) != 2:
        sys.exit(__doc__)
    indir, outdir = args
    os.makedirs(outdir, exist_ok=True)
    robot, img, red = load(indir)
    cam, arm = rc.Camera.recorded(), Arm()
    P = dict(physics.DEFAULT)
    red_pose, black_pose, path, black, robot_mask = initial_state(robot, img, red, P, cam, arm)
    sim = physics.simulate(*robot, red_pose, black_pose, P, path=path)
    masks = visible_masks(sim, cam, arm)
    np.savez_compressed(os.path.join(outdir, 'masks.npz'), cube=masks)
    if '--render' in argv:
        import render
        render.videos(outdir, sim, img, red, black, cam, arm)


if __name__ == '__main__':
    main(sys.argv[1:])
