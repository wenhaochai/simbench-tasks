"""python sim.py IN OUT [--render]
IN: first.png, mask_mug.png, robot.npz.  OUT: masks.npz (mug), with --render also camera.mp4 and novel.mp4."""
import os, sys, time
T0 = time.time()
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
os.environ['LP_NUM_THREADS'] = '0'                       # Mesa rasterises in the calling thread
os.environ['MUJOCO_GL'] = 'egl' if '--render' in sys.argv else 'disabled'      # the simulation itself needs no GL
try:
    import mujoco
except Exception as e:                                   # no usable EGL: simulate anyway, render.py then draws in software
    print('EGL not available:', str(e)[:200], flush=True)
    for _m in [m for m in sys.modules if m.split('.')[0] in ('mujoco', 'OpenGL')]:
        del sys.modules[_m]
    os.environ['MUJOCO_GL'] = 'disabled'; import mujoco
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
cv2.setNumThreads(1)
import scene, fit, physics, masks


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; IN, OUT = a[0], a[1]; render = '--render' in sys.argv; t0 = T0
    os.makedirs(OUT, exist_ok=True); p = scene.P
    first = cv2.imread(os.path.join(IN, 'first.png')); mask0 = cv2.imread(os.path.join(IN, 'mask_mug.png'), 0); z = np.load(os.path.join(IN, 'robot.npz')); robot = {k: z[k] for k in z.files}
    mug, c1 = fit.fit_mug(mask0, p); tree, c2 = fit.fit_tree(first, p)
    print('start state: mug x,y,yaw', mug.round(4), 'residual', round(c1, 1), '| tree', tree.round(4), 'residual', round(c2, 1), flush=True)
    sim = physics.simulate(p, robot, tree, mug)
    print('simulated', len(robot['t']), 'frames, %.1f s' % (time.time()-t0), flush=True)
    M = masks.MaskCam(p).masks(sim); np.savez_compressed(os.path.join(OUT, 'masks.npz'), mug=M)
    print('masks written, %.1f s' % (time.time()-t0), flush=True)
    if render:
        import render as r
        r.render(p, sim, first, mask0, tree, OUT, t0=t0); print('videos written, %.1f s' % (time.time()-t0), flush=True)


if __name__ == '__main__':
    main()
