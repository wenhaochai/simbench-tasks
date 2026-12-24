"""Simulator of the toy-kitchen scene.

    python sim.py IN OUT [--render]

IN:  first.png, mask_pot.png, robot.npz (t, state[frames,7])
OUT: masks.npz (pot, bool [len(t),224,224]); with --render also camera.mp4 and novel.mp4
"""
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

import initial
import physics
import scene as sc
from raster import rasterise

cv2.setNumThreads(1)
SS = 3      # supersampling of the masks


def load_inputs(folder):
    robot = np.load(os.path.join(folder, 'robot.npz'))
    t, state = np.asarray(robot['t'], float), np.asarray(robot['state'], float)
    mask = cv2.imread(os.path.join(folder, 'mask_pot.png'), cv2.IMREAD_GRAYSCALE)
    image = cv2.imread(os.path.join(folder, 'first.png'), cv2.IMREAD_COLOR)
    if mask is None or image is None:
        raise FileNotFoundError('first.png or mask_pot.png missing in ' + folder)
    return t, state, image[..., ::-1].copy(), mask > 127


def robot_at(traj, t):
    tip, _, opening = traj(t + sc.TIME_LAG)
    return tip, opening, traj.rotation(t + sc.TIME_LAG)


def render_masks(t, traj, poses, cam):
    """visible part of the pot per frame: z-buffer of kitchen, robot and pot"""
    V, F, _, _ = sc.static_mesh()
    static = rasterise(cam, V, F)
    pv, pf, _, _ = sc.pot_mesh()
    masks = np.zeros((len(t), cam.height, cam.width), bool)
    for k, (pos, R) in enumerate(poses):
        buf = static.copy()
        rv, rf, _, _ = sc.robot_mesh(*robot_at(traj, t[k]))
        rasterise(cam, rv, rf, buf, len(F))
        rasterise(cam, pv @ R.T + pos, pf, buf, len(F) + len(rf))
        pot = (buf.face >= len(F) + len(rf)).astype(np.float32)
        masks[k] = cv2.resize(pot, (cam.width, cam.height), interpolation=cv2.INTER_AREA) >= 0.5
    return masks


def main(argv):
    if len(argv) < 3:
        sys.exit('usage: python sim.py IN OUT [--render]')
    in_dir, out_dir = argv[1], argv[2]
    os.makedirs(out_dir, exist_ok=True)
    t, state, image, mask = load_inputs(in_dir)
    traj = physics.Trajectory(t, state)
    pos, yaw, iou = initial.estimate_pose(mask, robot_at(traj, t[0]), image)
    print(f'first frame: pot at {pos.round(3).tolist()} yaw {yaw:.2f} rad, silhouette IoU {iou:.3f}')
    poses = physics.simulate(t, state, pos, yaw, {})
    masks = render_masks(t, traj, poses, sc.CAMERA.scaled(SS))
    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), pot=masks)
    if '--render' in argv[3:]:
        import video
        video.write_videos(out_dir, t, [robot_at(traj, tk) for tk in t], poses, image, mask)


if __name__ == '__main__':
    main(sys.argv)
