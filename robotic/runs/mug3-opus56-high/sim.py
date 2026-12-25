"""python sim.py IN OUT [--render]"""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
import numpy as np, cv2
import physics, scene, render

# Row of the robot log that is visible in video frame i: the camera lags the log by
# about 0.2 s and the 10 fps video is a resampled 7.5 fps one (period of 4 frames).
LAG = np.array([-2.5, -1.75, -2.23, -2.25])

def main(IN, OUT, do_render):
    cv2.setNumThreads(1); os.makedirs(OUT, exist_ok=True)
    img = cv2.imread(f'{IN}/first.png'); mask = cv2.imread(f'{IN}/mask_mug.png', 0); z = np.load(f'{IN}/robot.npz'); rob = {k: z[k] for k in z.files}; n = len(rob['t'])
    mug = scene.find_mug(mask)[0]
    try: tree = scene.find_tree(img, mask)[0]
    except Exception as e: print('tree not found, using its usual place:', e); tree = np.array([-.634, -.065, 3.173])
    x = np.clip(np.arange(n) + LAG[np.arange(n) % 4], 0, n - 1)
    Q, m = physics.simulate(rob, mug, tree, x)
    r = render.Renderer(m, tree); M = np.zeros((n, scene.H, scene.W), bool)
    for i in range(n): M[i] = r.pose(Q[i]).mug_mask()
    np.savez_compressed(f'{OUT}/masks.npz', mug=M)
    if do_render:
        import video
        video.write(OUT, img, mask, rob, x, Q, r, tree)

if __name__ == '__main__':
    a = [v for v in sys.argv[1:] if not v.startswith('--')]; main(a[0], a[1], '--render' in sys.argv)
