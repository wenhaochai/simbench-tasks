"""python sim.py IN OUT [--render]  -- see NOTES.md"""
import os, sys, time
T0 = time.time()
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
cv2.setNumThreads(1)
from scene import load_params, real_camera, W_IMG, H_IMG
from physics import simulate
from observe import Observer, fit_start


def main(src, dst, render):
    os.makedirs(dst, exist_ok=True)
    r = np.load(os.path.join(src, 'robot.npz')); t = np.asarray(r['t'], float)
    joints = {s: np.asarray(r['joints_' + s], float) for s in ('left', 'right')}      # the only robot data that is used
    m0 = cv2.imread(os.path.join(src, 'mask_foam.png'), cv2.IMREAD_GRAYSCALE) > 127
    P = load_params()
    # 1. start pose of the resting box from the first frame
    start, info = fit_start(P, real_camera(P, .25), {s: joints[s][:1] for s in joints}, m0, cv2.imread(os.path.join(src, 'first.png')))
    print('start pose: 1-IoU %.3f, x y yaw %s' % (info[0], np.round(info[2], 3)), flush=True)
    # 2. one physics run
    R, p, q = simulate(P, t, joints, start)
    # 3. what the camera sees of the box
    ob = Observer(P, real_camera(P)); M = np.zeros((len(t), H_IMG, W_IMG), bool)
    for i in range(len(t)): M[i] = ob.mask(R[i], p[i], ob.robot_solids(q, i), q['flap'][i])
    np.savez_compressed(os.path.join(dst, 'masks.npz'), foam=M)
    print('masks written after %.1f s' % (time.time() - T0), flush=True)
    if render: movies(P, src, dst, R, p, q)


def movies(P, src, dst, R, p, q):
    import imageio_ffmpeg
    from render import Renderer
    first = cv2.imread(os.path.join(src, 'first.png')); n = len(R)
    w = {k: imageio_ffmpeg.write_frames(os.path.join(dst, k + '.mp4'), (W_IMG, H_IMG), fps=10, codec='libx264', quality=8, macro_block_size=16,
                                        output_params=['-threads', '1']) for k in ('camera', 'novel')}
    for v in w.values(): v.send(None)
    ss = 2; rr = Renderer(P, first, (R[0], p[0]), q, ss); t0 = time.time(); last = None
    for i in range(n):
        if ss == 2 and i >= 5 and (time.time() - t0) / i * (n - i) + time.time() - T0 > 430:      # slow machine: no supersampling
            ss = 1; rr = Renderer(P, first, (R[0], p[0]), q, ss)
        if time.time() - T0 < 560: last = rr.frame((R[i], p[i]), q, i)
        for k, v in w.items(): v.send(np.ascontiguousarray(last[k][..., ::-1]))
    for v in w.values(): v.close()
    print('movies written after %.1f s (supersampling %d)' % (time.time() - T0, ss), flush=True)


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--render']
    main(a[0], a[1], '--render' in sys.argv)
