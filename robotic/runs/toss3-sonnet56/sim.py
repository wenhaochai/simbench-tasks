"""python sim.py IN OUT [--render]"""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.dont_write_bytecode = True
import numpy as np, cv2
from model import P, Camera, arm_parts, body_poses, cube_part, depth_of, RED
from physics import simulate, rows_at
from fit import start_state

def cube_masks(robot, poses, size, other_size, lag_ph):
    """Visible part of the red cube: nearest surface among red cube, black cube and arm."""
    cam = Camera.recorded(); parts = arm_parts()
    red = cube_part('red', size, RED)
    out = np.zeros((len(poses), cam.h, cam.w), bool)
    other = cube_part('other', other_size, RED)
    for k, T in enumerate(poses):
        zr = depth_of(cam, [(red, T[0])])
        m = np.isfinite(zr)
        if m.any():
            B = body_poses(*rows_at(robot, k, lag_ph))
            occ = [(p, B[p.body]) for p in parts]
            if len(T) > 1:
                occ.append((other, T[1]))
            ys, xs = np.nonzero(m)
            m &= zr < depth_of(cam, occ, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        out[k] = m
    return out

def main():
    inp, outp = sys.argv[1], sys.argv[2]
    cv2.setNumThreads(1)
    img = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_cube.png'), 0) > 127
    r = np.load(os.path.join(inp, 'robot.npz'))
    robot = (r['joints'].astype(float), r['gripper'].astype(float))
    n = len(r['t']); ph = P['phys']; size = P['cube']
    cubes = start_state(img, mask, robot[0][0], robot[1][0])
    poses = simulate(robot, n, cubes, size, ph)
    os.makedirs(outp, exist_ok=True)
    np.savez_compressed(os.path.join(outp, 'masks.npz'), cube=cube_masks(robot, poses, size, cubes[-1][3], ph))
    if '--render' in sys.argv:
        from render import render_videos
        render_videos(outp, img, mask, robot, poses, size, cubes[-1][3], ph)

if __name__ == '__main__':
    main()
