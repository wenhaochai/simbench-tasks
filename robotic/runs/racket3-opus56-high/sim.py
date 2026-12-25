"""python sim.py IN OUT [--render]
One physics run from the first frame to the last. See NOTES.md."""
import os, sys, json
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'LP_NUM_THREADS'): os.environ.setdefault(k, '1')
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
if '--render' in sys.argv and 'MUJOCO_GL' not in os.environ:      # pick a GL backend that works, before mujoco is imported
    import subprocess
    for gl in ('egl', 'osmesa', 'disable'):
        if gl == 'disable' or subprocess.run([sys.executable, '-c', 'import mujoco;c=mujoco.GLContext(64,64);c.make_current();mujoco.MjrContext(mujoco.MjModel.from_xml_string("<mujoco/>"),150)'], env={**os.environ, 'MUJOCO_GL': gl}, capture_output=True).returncode == 0: break
    os.environ['MUJOCO_GL'] = gl
import numpy as np, cv2
cv2.setNumThreads(1)
import model, start, masks


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; src, out = a[0], a[1]; os.makedirs(out, exist_ok=True)
    img = cv2.imread(os.path.join(src, 'first.png')); mk = cv2.imread(os.path.join(src, 'mask_ball.png'), 0) > 127
    rob = dict(np.load(os.path.join(src, 'robot.npz')))
    p = {**model.P, **json.load(open(os.path.join(HERE, 'params.json')))}
    xy, rack = start.start_state(img, mk, p)                       # start state: from the first frame only
    o = model.simulate(rob, xy, rack, p)                           # the one simulation run
    np.savez_compressed(os.path.join(out, 'masks.npz'), ball=masks.ball_masks(o))
    if '--render' in sys.argv:
        import render
        render.render(o, img, mk, rack, xy, out)


if __name__ == '__main__':
    main()
