"""python sim.py IN OUT [--render]     See NOTES.md."""
import sys, os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
import core, ren, robot
from scenedraw import draw_scene
cv2.setNumThreads(1)
SB = 4  # oversampling of the silhouettes

def silhouettes(X, B, R, P):
    cam = core.camera(P); out = np.zeros((len(X), 224, 224), bool); L = np.array([0, 0, -1.])
    for k in range(len(X)):
        F = ren.Frame(224 * SB, 224 * SB); draw_scene(F, cam, SB, R, k, X[k], B[k], P, None, L)
        out[k] = core.to_mask((F.id == 1), P)
    return out

def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; IN, OUT = a[0], a[1]; os.makedirs(OUT, exist_ok=True)
    P = core.params(); rob = dict(np.load(os.path.join(IN, 'robot.npz'))); mask = cv2.imread(os.path.join(IN, 'mask_beads.png'), 0)
    R = robot.Robot(rob, P)
    X, B = core.simulate(rob, core.table_mask(mask, R, P), P)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), beads=silhouettes(X, B, R, P))
    if '--render' in sys.argv:
        import render
        render.videos(cv2.imread(os.path.join(IN, 'first.png')), mask, X, B, R, P, OUT)

if __name__ == '__main__':
    main()
