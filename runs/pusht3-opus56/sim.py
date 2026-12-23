"""python sim.py IN OUT [--render]  -- see NOTES.md"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(k, '1')
import sys, json
import numpy as np, cv2
cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import physics
from render import silhouette, Scene

EPS = np.array([.001, .001, .01])


def fit_pose(params, mask, q, iters):
    """Levenberg-Marquardt on the blurred silhouette difference (first frame only)"""
    m = mask.astype(np.float32)
    ys, xs = np.where(mask)
    sl = np.s_[max(ys.min() - 25, 0):ys.max() + 26, max(xs.min() - 25, 0):xs.max() + 26]
    res = lambda q: cv2.GaussianBlur((silhouette(params, q) - m)[sl], (0, 0), 1.2).ravel()
    r = res(q)
    c, lam = r @ r, 1e-3
    for _ in range(iters):
        J = np.stack([(res(q + e) - res(q - e)) / 2 for e in np.diag(EPS)], 1)
        A, g = J.T @ J, J.T @ r
        for _ in range(6):
            q2 = q - np.clip(np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-6), g), -20, 20) * EPS
            r2 = res(q2)
            if r2 @ r2 < c:
                break
            lam *= 5
        else:
            break
        done = c - r2 @ r2 < 1e-5 * c
        q, r, c, lam = q2, r2, r2 @ r2, max(lam / 5, 1e-7)
        if done:
            break
    return q, c


def start_pose(params, mask):
    c = params['camera']
    L, W1, SL, W2, H, z0 = params['block']
    ys, xs = np.where(mask)
    R = cv2.Rodrigues(np.array(c[:3]))[0]
    C = -R.T @ np.array(c[3:6])
    d = np.array([(xs.mean() - c[7]) / c[6], (ys.mean() - c[8]) / c[6], 1.]) @ R
    ctr = (C + d * (z0 + H / 2 - C[2]) / d[2])[:2]
    gv = SL * W2 * (W1 + SL) / 2 / (L * W1 + SL * W2)
    best = [fit_pose(params, mask, np.array([ctr[0] + np.sin(a) * gv, ctr[1] - np.cos(a) * gv, a]), 6) for a in np.arange(12) * np.pi / 6]
    return fit_pose(params, mask, min(best, key=lambda b: b[1])[0], 40)[0]


class Video:
    def __init__(s, path):
        import imageio_ffmpeg
        s.w = imageio_ffmpeg.write_frames(path, (320, 240), fps=10, codec='libx264', quality=None, macro_block_size=8,
                                          output_params=['-crf', '14', '-threads', '1'], pix_fmt_in='bgr24', ffmpeg_log_level='error')
        s.w.send(None)

    def add(s, f):
        s.w.send(np.ascontiguousarray(f))

    def close(s):
        s.w.close()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    IN, OUT = args[:2]
    os.makedirs(OUT, exist_ok=True)
    params = json.load(open(f'{HERE}/params.json'))
    rob = np.load(f'{IN}/robot.npz')
    n = len(rob['t'])
    tip = rob['tip'].astype(float)[:n]
    mask = cv2.imread(f'{IN}/mask_T.png', cv2.IMREAD_GRAYSCALE) > 127
    q0 = start_pose(params, mask)
    poses = physics.simulate(params['physics'], params['block'], tip, q0)
    np.savez_compressed(f'{OUT}/masks.npz', T=np.array([silhouette(params, q) >= .5 for q in poses]))
    if '--render' in sys.argv:
        S = Scene(params, cv2.imread(f'{IN}/first.png'))
        for cam, name in ((S.real, 'camera'), (S.novel, 'novel')):
            v = Video(f'{OUT}/{name}.mp4')
            for i in range(n):
                v.add(S.frame(cam, tip[i], poses[i]))
            v.close()


if __name__ == '__main__':
    main()
