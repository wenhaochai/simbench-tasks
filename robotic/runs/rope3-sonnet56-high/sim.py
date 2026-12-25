"""python sim.py IN OUT [--render]"""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2
cv2.setNumThreads(1)

import robot, rope_init, simcore, render


def load(folder):
    first = cv2.imread(os.path.join(folder, 'first.png'))
    mask = cv2.imread(os.path.join(folder, 'mask_rope.png'), cv2.IMREAD_GRAYSCALE)
    d = np.load(os.path.join(folder, 'robot.npz'))
    return first, mask, d['t'].astype(float), d['joints'].astype(float), d['gripper'].astype(float)


def masks_from_states(X, u, S, t, joints, gripper, P):
    R, p = robot.poses(*robot.resample(t, joints, gripper, simcore.frame_times(t)))
    cam = render.Camera()
    return np.stack([render.rope_mask(X[k], S, u[k], R[k], p[k], P, cam) for k in range(len(t))])


def main():
    inp, out = sys.argv[1], sys.argv[2]
    first, mask, t, joints, gripper = load(inp)
    os.makedirs(out, exist_ok=True)
    obs = rope_init.observe(first, mask)
    X, u, S = simcore.simulate(obs, t, joints, gripper)
    rope = masks_from_states(X, u, S, t, joints, gripper, simcore.PARAMS)
    np.savez_compressed(os.path.join(out, 'masks.npz'), rope=rope)
    if '--render' in sys.argv[3:]:
        import video
        video.render_videos(out, first, mask, obs, X, u, S, t, joints, gripper)


if __name__ == '__main__':
    main()
