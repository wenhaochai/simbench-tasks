#!/usr/bin/env python
"""python sim.py IN OUT [--render]
1. start pose of the block: silhouette fit to IN/mask_T.png (only the first frame)
2. one forward run of the contact/friction simulation (push.c), driven by the robot tip
3. silhouettes (and optionally videos) of the simulated poses."""
import os, sys, json, ctypes, subprocess, tempfile
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2
cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scene import Camera, silhouette, fit_start, G

P = json.load(open(os.path.join(HERE, 'params.json')))


def load_engine():
    try:
        lib = ctypes.CDLL(os.path.join(HERE, 'libpush.so'))
    except OSError:                       # different machine: build from the source next to it
        so = os.path.join(tempfile.mkdtemp(), 'libpush.so')
        subprocess.check_call(['gcc', '-O3', '-ffast-math', '-shared', '-fPIC',
                               os.path.join(HERE, 'push.c'), '-o', so, '-lm'])
        lib = ctypes.CDLL(so)
    dp = np.ctypeslib.ndpointer(np.float64, flags='C')
    lib.simulate.argtypes = [ctypes.c_int, dp, dp, dp, dp, dp, ctypes.c_double, dp]
    return lib


def simulate(t, tip, pose0):
    """poses (frames, 3): bar centre x, y (m) and yaw (rad)."""
    a = lambda v: np.ascontiguousarray(v, np.float64)
    t, tip = a(t), a(tip)
    if len(t) < 2:
        return a(pose0)[None].repeat(len(t), 0)
    out = np.zeros((len(t), 3))
    load_engine().simulate(len(t), t, tip, a(P['geom']), a(P['par']), a(pose0), 4e-4, out)
    return out


def main():
    args = [x for x in sys.argv[1:] if x != '--render']
    IN, OUT = args
    os.makedirs(OUT, exist_ok=True)
    d = np.load(os.path.join(IN, 'robot.npz'))
    t, tip = d['t'].astype(float), d['tip'].astype(float)
    mask = cv2.imread(os.path.join(IN, 'mask_T.png'), cv2.IMREAD_GRAYSCALE) > 127
    cam = Camera.recorded()
    pose0 = fit_start(cam, mask)
    poses = simulate(t, tip, pose0)
    T = np.stack([silhouette(cam, p) for p in poses])
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), T=T)
    if '--render' in sys.argv:
        from render import render_videos
        first = cv2.imread(os.path.join(IN, 'first.png'))[..., ::-1]
        render_videos(OUT, poses, t, tip, first, mask)


if __name__ == '__main__':
    main()
