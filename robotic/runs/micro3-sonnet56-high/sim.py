"""python sim.py IN OUT [--render]

IN:  first.png, mask_door.png, robot.npz          OUT: masks.npz [camera.mp4, novel.mp4]
"""
import argparse
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.dont_write_bytecode = True

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import simulate          # noqa: E402
from raster import rasterize          # noqa: E402
from robot import RobotModel, SIDES, frame_of   # noqa: E402
from scene import Scene, window_contour   # noqa: E402

cv2.setNumThreads(1)


def visible_door(scene, robot, pose, theta, frame):
    """The door as the recorded camera sees it: its silhouette minus what the robot hides."""
    sil = scene.door_silhouette(pose, theta)
    ys, xs = np.nonzero(sil)
    if len(xs) == 0:
        return sil
    roi = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    T, _ = robot.triangles(frame)
    zr = rasterize(scene.cam, T, roi=roi)[0]
    if not np.isfinite(zr[sil]).any():
        return sil
    zd = rasterize(scene.cam, scene.door_triangles(pose, theta), roi=roi)[0]
    return sil & ~(zr < zd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--render', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    first = cv2.imread(os.path.join(a.inp, 'first.png'), cv2.IMREAD_COLOR)
    mask = cv2.imread(os.path.join(a.inp, 'mask_door.png'), cv2.IMREAD_GRAYSCALE) > 127
    with np.load(os.path.join(a.inp, 'robot.npz')) as z:
        motion = {k: np.asarray(z[k], float) for k in z.files}
    os.makedirs(a.out, exist_ok=True)

    scene = Scene()
    pose = scene.fit_pose(mask, window_contour(first, mask))
    print('oven pose (yaw, x, y): %s' % np.round(pose, 4), flush=True)

    # one run of the physics, first frame to last
    R, t = scene.mw_transform(pose)
    theta = simulate(scene.geo, scene.button, scene.arms, motion, R, t)
    print('simulated %d frames, largest door angle %.1f deg (%.1f s)' %
          (len(theta), np.degrees(theta.max()), time.time() - t0), flush=True)

    robot = RobotModel(scene.arms)
    door = np.zeros((len(theta), 480, 640), bool)
    cache = None
    for i in range(len(theta)):
        fr = frame_of(motion, i)
        key = np.r_[theta[i], np.concatenate([np.r_[fr[s]['q'], fr[s]['grip'] / 1000.0] for s in SIDES])]
        if cache is not None and np.abs(key - cache).max() < 5e-4:
            door[i] = door[i - 1]
            continue
        door[i] = visible_door(scene, robot, pose, theta[i], fr)
        cache = key
    np.savez_compressed(os.path.join(a.out, 'masks.npz'), door=door)
    print('masks written (%.1f s)' % (time.time() - t0), flush=True)

    if a.render:
        from render import render_videos
        render_videos(scene, robot, pose, theta, motion, first, a.out)
        print('videos written (%.1f s)' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
