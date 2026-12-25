"""python sim.py IN OUT [--render]"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
import sys, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); cv2.setNumThreads(1)
import scene as S, physics, start

def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; src, dst = a[0], a[1]; os.makedirs(dst, exist_ok=True)
    r = np.load(os.path.join(src, 'robot.npz')); t, joints, grip = r['t'].astype(float), r['joints'].astype(float), r['gripper'].astype(float)
    mask = cv2.imread(os.path.join(src, 'mask_cups.png'), 0)
    xy, iou = start.fit(mask); print('start', xy.round(4).tolist(), 'IoU', round(float(iou), 3))
    at = (t[:, None]+[-.009, 0, .009]).ravel()  # one run, reported at each frame and just around it (motion blur)
    P, L = physics.simulate(t, joints, grip, S.CUP, S.FLOOR, S.DQ, xy, S.C.get('physics', {}), at=at); P = P.reshape(-1, 3, 3, 7); L = L.reshape(-1, 3, 7, 4, 4); G = np.interp(at, t, grip).reshape(-1, 3)
    np.savez_compressed(os.path.join(dst, 'masks.npz'), cups=S.masks(P[:, 1], L[:, 1], G[:, 1]))
    if '--render' in sys.argv:
        import render
        render.videos(cv2.imread(os.path.join(src, 'first.png')), mask, P, L, G, dst)
if __name__ == '__main__': main()
