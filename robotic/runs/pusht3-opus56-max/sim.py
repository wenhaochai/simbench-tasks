"""python sim.py IN OUT [--render] : simulate a robot stick pushing a T block, see NOTES.md"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
import sys, json, time
import numpy as np, cv2
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from physics import Block, simulate
from camera import Camera, silhouette, fit_pose

def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]; IN, OUT = args[:2]; os.makedirs(OUT, exist_ok=True); cv2.setNumThreads(1)
    P = json.load(open(os.path.join(HERE, 'params.json'))); cam = Camera(P['camera']); dims = P['dims']; phys = P['physics']
    rob = np.load(os.path.join(IN, 'robot.npz')); t = rob['t'].astype(float); tip = rob['tip'].astype(float); n = len(t)
    mask = cv2.imread(os.path.join(IN, 'mask_T.png'), 0) > 127
    if mask.sum() < 50:                                                          # no usable mask: take the red pixels of the first image
        im = cv2.imread(os.path.join(IN, 'first.png')).astype(int); mask = (im[:, :, 2] > 80) & (im[:, :, 2] > 2 * im[:, :, 1])
    q0 = fit_pose(mask, dims, cam)                                               # start state: the only use of the images
    # stick path: the recorded tip, smoothly interpolated between the frames
    sub = [max(1, int(round((t[i + 1] - t[i]) / P['h']))) for i in range(n - 1)]  # steps per frame
    tt = np.concatenate([t[i] + (t[i + 1] - t[i]) * np.arange(m) / m for i, m in enumerate(sub)] + [t[-1:]])
    ts = np.clip(tt + phys['dt'], t[0], t[-1])
    stick = CubicSpline(t, tip)(ts) if n > 2 else np.stack([np.interp(ts, t, tip[:, k]) for k in (0, 1)], 1)
    poses = simulate(Block(dims, phys), phys, stick + [phys['dx'], phys['dy']], tt, q0)[np.r_[0, np.cumsum(sub)].astype(int)]
    T = np.array([silhouette(q, dims, cam) for q in poses]); np.savez_compressed(os.path.join(OUT, 'masks.npz'), T=T)
    if '--render' in sys.argv:
        from render import render_videos
        render_videos(IN, OUT, P, cam, t, tip, poses)

if __name__ == '__main__': main()
