"""python sim.py IN OUT [--render]   (see NOTES.md)"""
import os, sys
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time
import numpy as np, cv2
cv2.setNumThreads(1)
import startfit, physics, render

def main():
    t0 = time.time(); IN, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
    img = cv2.imread(f'{IN}/first.png'); mask = cv2.imread(f'{IN}/mask_rope.png', 0); robot = dict(np.load(f'{IN}/robot.npz'))
    xy, sn, c = startfit.fit(img, mask, verbose=True); print('start state', round(time.time() - t0, 1), 's', flush=True)
    par = dict(physics.PAR)
    while True:                       # same physics with a smaller time step if the integration is unstable
        try: m, pos, rot = physics.simulate(robot, (xy, sn), par); break
        except FloatingPointError:
            par['dt'] /= 2; print('smaller step', par['dt'])
            if par['dt'] < 2e-4: raise
    print('simulated', round(time.time() - t0, 1), 's', flush=True)
    sc = render.Scene(m, par); cam = render.Cam()
    rope = np.array([sc.mask(cam, pos[i], rot[i]) for i in range(len(pos))]); np.savez_compressed(f'{OUT}/masks.npz', rope=rope)
    print('masks', rope.shape, round(time.time() - t0, 1), 's', flush=True)
    if '--render' in sys.argv:
        import video; video.render_all(img, startfit.refine(img, mask) | (mask > 0).astype(np.uint8), sc, pos, rot, OUT); print('videos', round(time.time() - t0, 1), 's', flush=True)

if __name__ == '__main__': main()
