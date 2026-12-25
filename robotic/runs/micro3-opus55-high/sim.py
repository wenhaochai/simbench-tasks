"""Microwave door simulator.  usage: python sim.py IN OUT [--render]"""
import os, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scene import P, R_WC, CAM_POS, hand_frames, mw_axes, fit_microwave, door_local_mask
import raycast, physics, render


def load(inp):
    rb = dict(np.load(os.path.join(inp, 'robot.npz')))
    mask = cv2.imread(os.path.join(inp, 'mask_door.png'), cv2.IMREAD_GRAYSCALE)
    first = cv2.imread(os.path.join(inp, 'first.png'), cv2.IMREAD_COLOR)
    return rb, mask, first


def simulate(rb, mask, cam, first=None):
    q = fit_microwave(mask, cam, first)
    loc = door_local_mask(mask, cam, *q)
    M = mw_axes(q[2]); pos = np.array([q[0], q[1], P['hinge_z']])
    S = physics.Sim(rb, pos, M, P['door_W'], P['door_H'], P['hinge_a'], hand_frames)
    theta = S.run()
    return q, loc, theta, S


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    do_render = '--render' in sys.argv
    inp, out = args[0], args[1]
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    rb, mask, first = load(inp)
    cam = raycast.Camera(P['f'], P['cx'], P['cy'], P['k1'], R_WC, CAM_POS)
    q, loc, theta, S = simulate(rb, mask, cam, first)
    HF = {s: hand_frames(rb, s) for s in ('left', 'right')}
    grip = {s: np.clip(rb['gripper_' + s] / 1000.0, 0, 1) for s in ('left', 'right')}
    n = len(rb['t'])
    masks = np.zeros((n, 480, 640), bool)
    for f in range(n):
        masks[f] = render.door_mask(cam, loc, q, theta[f], HF, grip, f)
    np.savez_compressed(os.path.join(out, 'masks.npz'), door=masks)
    np.save(os.path.join(out, 'theta.npy'), theta)
    print(f'masks done in {time.time() - t0:.1f}s', flush=True)
    if do_render:
        import video
        video.render_videos(out, rb, first, mask, cam, q, loc, theta, HF, grip, S)
        print(f'videos done in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
