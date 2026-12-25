"""Push-T simulator:  python sim.py IN OUT [--render]

IN:  first.png, mask_T.png, robot.npz (t, tip)
OUT: masks.npz (T: bool (len(t), 240, 320)); with --render also camera.mp4 and novel.mp4
"""
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
sys.dont_write_bytecode = True                 # the submission folder is read-only

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry
import model

cv2.setNumThreads(1)


def load(in_dir):
    d = np.load(os.path.join(in_dir, 'robot.npz'))
    t = np.asarray(d['t'], float)
    tip = np.asarray(d['tip'], float).copy()
    for a in range(2):                         # tolerate gaps in the measurement
        ok = np.isfinite(tip[:, a])
        if not ok.all():
            tip[:, a] = np.interp(t, t[ok], tip[ok, a])
    mask = cv2.imread(os.path.join(in_dir, 'mask_T.png'), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError('cannot read mask_T.png')
    return t, tip, mask


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    if len(args) != 2:
        sys.exit(__doc__)
    in_dir, out_dir = args
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    t, tip, mask = load(in_dir)

    # start state from the first frame only; after this nothing looks at any image
    pose0, iou = geometry.fit_pose(mask)
    print(f'start pose x={pose0[0]:.3f} y={pose0[1]:.3f} angle={np.degrees(pose0[2]):.1f} deg '
          f'(silhouette overlap {iou:.3f})')

    poses = model.simulate(t, tip, pose0)
    masks = np.stack([geometry.silhouette(p) for p in poses])
    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), T=masks)
    print(f'{len(t)} frames simulated in {time.time() - t0:.1f} s')

    if '--render' in argv:
        import render
        first = cv2.imread(os.path.join(in_dir, 'first.png'), cv2.IMREAD_COLOR)
        render.videos(out_dir, first, tip, poses)
        print(f'videos written after {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main(sys.argv[1:])
