"""python sim.py IN OUT [--render]"""
import json, os, sys, time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np, cv2
cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import scene, bandinit, physics, render


def params():
    return json.load(open(os.path.join(HERE, 'params.json')))


def load_inputs(d):
    mask = cv2.imread(os.path.join(d, 'mask_band.png'), cv2.IMREAD_GRAYSCALE)
    rob = np.load(os.path.join(d, 'robot.npz'))
    return mask, rob['joints'].astype(float), rob['gripper'].astype(float).reshape(-1)


def simulate(mask, joints, gripper, P):
    if np.count_nonzero(mask) < 60:      # no band in the first frame: nothing to simulate (kept out of sight)
        return np.full((len(joints), int(P['N']), int(P['R']), 3), -5.0)
    ribbon, L = bandinit.ribbon_from_mask(mask, scene.CAM, P)
    B = physics.run(ribbon, L, joints, gripper, P)
    return B


def frame_links(joints, gripper, P):
    j, g = scene.sample_motion(joints, gripper, np.arange(len(joints)) + P['frame_lag'])
    return scene.link_mats(j, g)


def main(argv):
    t0 = time.time()
    args = [a for a in argv if not a.startswith('--')]
    in_dir, out_dir = args[0], args[1]
    os.makedirs(out_dir, exist_ok=True)
    P = params()
    mask, joints, gripper = load_inputs(in_dir)
    B = simulate(mask, joints, gripper, P)
    if not np.isfinite(B).all():
        B = np.nan_to_num(B)
    M = frame_links(joints, gripper, P)
    masks = render.band_masks(B, M, P)
    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), band=masks)
    print('masks written after %.1f s' % (time.time() - t0))
    if '--render' in argv:
        import video
        video.write(in_dir, out_dir, B, M, P)
        print('videos written after %.1f s' % (time.time() - t0))


if __name__ == '__main__':
    main(sys.argv[1:])
