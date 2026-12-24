"""usage: python sim.py IN OUT [--render]"""
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import numpy as np
import cv2

import masks
import physics

cv2.setNumThreads(1)


def load_inputs(folder):
    robot = np.load(os.path.join(folder, 'robot.npz'))
    t, state = np.asarray(robot['t'], float), np.asarray(robot['state'], float)
    image = cv2.imread(os.path.join(folder, 'first.png'), cv2.IMREAD_COLOR)
    mask = cv2.imread(os.path.join(folder, 'mask_block.png'), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise FileNotFoundError('first.png / mask_block.png not readable in ' + folder)
    return t, state, cv2.cvtColor(image, cv2.COLOR_BGR2RGB), mask > 127


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    render = '--render' in argv
    if len(args) != 2:
        print(__doc__)
        return 2
    src, dst = args
    os.makedirs(dst, exist_ok=True)
    start = time.time()
    t, state, image, mask = load_inputs(src)
    traj = physics.Trajectory(t, state)

    init = masks.fit_initial(mask, image)
    print('start: block at x=%.3f y=%.3f m, yaw %.0f deg, silhouette IoU %.2f' %
          (init['xy'][0], init['xy'][1], np.degrees(init['yaw']), init['iou']))
    run = physics.simulate(traj, t, init['xy'], init['yaw'])
    block = masks.predict_masks(run, init)
    np.savez_compressed(os.path.join(dst, 'masks.npz'), block=block)
    print('masks written after %.1f s' % (time.time() - start))
    if render:
        import render as video
        video.write_videos(dst, image, mask, run, init)
        print('videos written after %.1f s' % (time.time() - start))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
