"""python sim.py IN OUT [--render]
Forward simulation of an SO-100 arm that grips a red cube and throws it over a table.
IN: first.png, mask_cube.png, robot.npz.  OUT: masks.npz and, with --render, camera.mp4 and novel.mp4."""
import os, sys
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
os.environ.setdefault('LP_NUM_THREADS', '0'); os.environ.setdefault('MESA_SHADER_CACHE_DISABLE', 'true')   # software OpenGL: draw in this thread, write no cache
sys.dont_write_bytecode = True                       # the submission folder is read-only
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subprocess, time
os.environ['MUJOCO_GL'] = 'egl' if '--render' in sys.argv else 'disable'         # the physics needs no OpenGL
if '--render' in sys.argv:           # is there an off-screen OpenGL? Tried in a separate process, so that a broken driver cannot stop the simulation
    try: ok = subprocess.run([sys.executable, '-c', 'import mujoco; mujoco.GLContext(64, 64).make_current()'], capture_output=True, timeout=60).returncode == 0
    except Exception: ok = False
    if not ok: os.environ['MUJOCO_GL'] = 'disable'; print('no OpenGL')           # render.py then draws in software
import numpy as np, cv2
cv2.setNumThreads(1)
import scene, physics
from masks import Masker


def main(inp, out, render):
    t0 = time.time(); os.makedirs(out, exist_ok=True)
    img = cv2.imread(os.path.join(inp, 'first.png')); mask = cv2.imread(os.path.join(inp, 'mask_cube.png'), 0) > 127
    rob = np.load(os.path.join(inp, 'robot.npz')); t, joints, grip = rob['t'], rob['joints'], rob['gripper']
    cam = scene.Camera()
    # start state from the first frame: both cubes stand on the table
    M = Masker(cam, physics.RED, physics.BLACK); arm = cv2.dilate(M.cover(physics.robot_pose(t, joints, grip)), np.ones((5, 5), np.uint8)) > 0
    red, e = scene.fit_cube(mask, physics.RED, cam, arm & ~mask if (arm & mask).any() else None); print('red cube x, y, yaw', np.round(red, 4), 'silhouette mismatch', round(e, 3))
    b = scene.find_black(img, mask); black = None
    if b is not None: black, e = scene.fit_cube(b, physics.BLACK, cam); print('black cube x, y, yaw', np.round(black, 4), 'mismatch', round(e, 3))
    # one run from the first to the last frame; extra times inside the exposure only serve the motion blur of the rendering
    off = np.array([-.008, -.004, 0, .004, .008]); run = physics.simulate(t, joints, grip, red, black, offsets=off); S = len(off)
    main_ = {k: run[k][S // 2::S] for k in ('pos', 'mat', 'qpos')}; main_['names'] = run['names']
    names = run['names']; T = len(t)
    m = np.array([M.frame({n: (main_['pos'][i, k], main_['mat'][i, k]) for k, n in enumerate(names)}) for i in range(T)])
    np.savez_compressed(os.path.join(out, 'masks.npz'), cube=m); print('masks written', m.shape, 'red cube ends at', np.round(main_['pos'][-1, names.index('red')], 3), f'{time.time() - t0:.1f} s', flush=True)
    if render:
        import render as R; R.render_all(img, red, black, main_, run, out); print(f'videos written, {time.time() - t0:.1f} s')


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; main(a[0], a[1], '--render' in sys.argv)
