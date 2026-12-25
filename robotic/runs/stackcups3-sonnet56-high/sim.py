"""python sim.py IN OUT [--render]"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import sys
import json
import time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phys
from render import Camera, Scene, rasterize
from world import Robot, Cups, visible_cups, ROBOT_LABEL, CABLE_LABEL
from fit import fit_cups

cv2.setNumThreads(1)


def main(argv):
    inp, out = argv[1], argv[2]
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = json.load(open(os.path.join(here, 'params.json')))
    rec = np.load(os.path.join(inp, 'robot.npz'))
    t, joints, grip = rec['t'].astype(float), rec['joints'].astype(float), rec['gripper'].astype(float)
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_cups.png'), cv2.IMREAD_GRAYSCALE) > 127

    cam = Camera.from_params(cfg['cam'])
    rob, cups = Robot(), Cups(cfg['cup'])
    sc = Scene()
    rob.add(sc, joints[0], grip[0])
    tri, nrm, _, _ = sc.arrays()
    hidden = (rasterize(cam, tri, nrm)[1] >= 0).reshape(cam.h, cam.w) & ~mask
    xy = fit_cups(cam, cups, cfg, mask, hidden)
    print('start positions (m):', np.round(xy, 3).tolist(), ' %.1f s' % (time.time() - t0))

    poses = phys.simulate(cfg, xy, t, joints, grip)
    print('simulated %d frames, %.1f s' % (len(t), time.time() - t0))
    print('final positions (m):', np.round(poses[-1][:, :3, 3], 3).tolist())

    masks = np.array([visible_cups(cam, rob, cups, joints[k], grip[k], poses[k], cfg) for k in range(len(t))])
    np.savez_compressed(os.path.join(out, 'masks.npz'), cups=masks)
    print('masks written, %.1f s' % (time.time() - t0))
    if '--render' in argv:
        import video
        video.render_videos(out, cfg, first, mask, t, joints, grip, poses, rob, cups)
        print('videos written, %.1f s' % (time.time() - t0))


if __name__ == '__main__':
    main(sys.argv)
