"""python sim.py IN OUT [--render]   microwave door scene: physics from robot motion, see NOTES.md"""
import os, sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'LP_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
os.environ.setdefault('MUJOCO_GL', 'egl')
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
import model, physics, silhouette


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    src, dst = args[0], args[1]
    os.makedirs(dst, exist_ok=True)
    cv2.setNumThreads(1)
    robot = dict(np.load(os.path.join(src, 'robot.npz')))
    mask = cv2.imread(os.path.join(src, 'mask_door.png'), cv2.IMREAD_GRAYSCALE)
    first = cv2.imread(os.path.join(src, 'first.png'))
    pose, err = model.fit_pose(mask, first)
    print('microwave pose (x, y, yaw):', np.round(pose, 4), 'mask fit px:', round(err, 2))
    mj, Q, log = physics.simulate(robot, pose)
    masks = silhouette.door_masks(mj, Q, pose)
    np.savez_compressed(os.path.join(dst, 'masks.npz'), door=masks)
    th = np.degrees(log[:, 0])
    print('door: max angle %.1f deg, final angle %.1f deg' % (th.max(), th[-1]))
    if '--render' in sys.argv:
        import render
        render.run(src, dst, pose, Q)


if __name__ == '__main__':
    main()
