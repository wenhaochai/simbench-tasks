"""python sim.py IN OUT [--render]   -- see NOTES.md"""
import os
import sys
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import json
import cv2
import numpy as np
from scipy.interpolate import CubicSpline
import physics
import scene


def stick_path(t, tip, q, dt, n, centre):
    """Recorded stick position on the table at every physics step (spline between the 10 Hz samples)."""
    ts = np.clip(np.arange(n) * dt + q['lag'] + t[0], t[0], t[-1])
    x = CubicSpline(t, tip)(ts) if len(t) > 2 else np.stack([np.interp(ts, t, tip[:, k]) for k in (0, 1)], 1)
    return centre + (x - centre) * (1 + q['alpha']) + [q['ox'], q['oy']]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    IN, OUT = args[:2]
    cv2.setNumThreads(1)
    P = json.load(open(os.path.join(HERE, 'params.json')))
    q, geo, c, dt = P['physics'], np.array(P['geometry']), P['camera'], P['dt']
    cam = scene.Camera(c['f'], c['cx'], c['cy'], c['rvec'], c['tvec'])
    r = np.load(os.path.join(IN, 'robot.npz'))
    t, tip = r['t'].astype(float), r['tip'].astype(float)
    mask = cv2.imread(os.path.join(IN, 'mask_T.png'), 0) > 127
    pose0 = scene.fit_pose(cam, geo, mask)
    # the camera frames are a little older than the robot samples with the same index
    rec = np.maximum(np.round((t - t[0] + P['frame_delay'] * (np.arange(len(t)) > 0)) / dt).astype(int), 0)
    path = stick_path(t, tip, q, dt, int(rec[-1]) + 2, cam.C[:2])
    poses, forces = physics.simulate(q, geo, pose0, path, dt, rec)
    os.makedirs(OUT, exist_ok=True)
    T = np.stack([scene.silhouette(cam, geo, p, mask.shape) for p in poses])
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), T=T)
    if '--render' in sys.argv:
        import render
        render.videos(IN, OUT, cam, geo, poses, path[rec], q, P)


if __name__ == '__main__':
    main()
