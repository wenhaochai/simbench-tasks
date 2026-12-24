#!/usr/bin/env python
"""Peas, scoop, box and tray: python sim.py IN OUT [--render]
IN: first.png, mask_peas.png, region.png, robot.npz.  OUT: masks.npz, scale.npz (and camera.mp4, novel.mp4).
The recorded joints move the scoop (kinematic body); the peas move only by contact, friction and gravity (dem.c)."""
import os, sys, time
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
T0 = time.time()
import numpy as np, cv2
from scipy.interpolate import PchipInterpolator
cv2.setNumThreads(1)
from scene import *
from surface import fit_surface, fit_tray, height, PRIOR
from view import Masker, PEA0, project

LAG = 0.02      # s, the picture shows the robot 0.02 s earlier than the log
DZ = 0.006      # m, the heap is filled a little above the fitted height map (fitted to the scale)
SUB = 5         # DEM steps between two interpolated scoop poses

def load(IN):
    r = np.load(os.path.join(IN, 'robot.npz')); im = lambda n, f: cv2.imread(os.path.join(IN, n), f)
    first = im('first.png', cv2.IMREAD_COLOR); m = im('mask_peas.png', cv2.IMREAD_GRAYSCALE); g = im('region.png', cv2.IMREAD_GRAYSCALE)
    return np.asarray(r['t'], float), np.asarray(r['joints'], float), first, m, g

def start_state(first, mask, J0, bed=None, seed=0):
    try: tray = fit_tray(first)
    except Exception as e: print('tray fit failed, usual place taken:', e); tray = dict(TRAY)
    try: H = fit_surface(first, mask, J0)
    except Exception as e: print('heap fit failed, usual shape taken:', e); H = PRIOR
    b = np.load(os.path.join(HERE, 'bed.npz') if bed is None else bed); x, rad = b['x'].astype(np.float32), b['rad'].astype(np.float32)
    keep = x[:, 2] + 0.3 * rad < height(H, cup_local(BOX, x)) + DZ; return x[keep], rad[keep], tray, H

def clean(m, region):
    """same steps as a colour mask of the video: close the gaps between peas, drop single peas"""
    a = m.astype(np.uint8); a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); a = cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8)); return (a > 0) & region

def simulate(t, J, x, rad, tray, par=None, states=False, limit=1e9, log=False, on_frame=None):
    """one run from the first to the last frame.  If the computer is too slow for `limit` (s of wall clock), the contacts are
    made softer and the time step longer (same laws); as a last resort the state is held."""
    d = Dem(x, rad, par or {}, BOX, tray); p = d.par; f = PchipInterpolator(t, J, axis=0) if len(t) > 1 else (lambda s: np.tile(J[0], (len(s), 1)))
    pose = lambda s: np.concatenate([q.reshape(len(s), -1) for q in fk(f(np.clip(s, t[0], t[-1])))], 1)
    n0 = int(round(0.15 / p['dt'] / SUB)); d.run(n0 * SUB, pose(np.full(n0 + 1, t[0])), SUB)  # settle, robot at rest
    X, Q, G, wall, soft = [], [], [], [time.time()], 0; c0 = time.process_time(); N = len(t)
    for k in range(N):
        s = d.get(); G.append(d.mass[in_cup(tray, s[0])].sum() * 1000)
        if states: X.append(s[0]); Q.append(d.quat().astype(np.float16))
        if on_frame: on_frame(k, s[0])
        if log and k % 50 == 0: print(k, 'tray %.1f g' % G[-1], 'awake', int(s[3].sum()), 'cpu %.1f s' % (time.process_time() - c0), 'wall %.1f s' % (time.time() - T0), flush=True)
        now = time.time(); wall.append(now); m = min(len(wall) - 1, 80); used = (now - T0) / limit
        if soft < 3 and m >= (40 if soft == 0 else 20) and now - T0 + (N - k) * (now - wall[-1 - m]) / m > limit * (1.05 + 0.7 * max(0, 1 - used)): d.soften(0.55); soft += 1; wall = [now]; print('slow computer: softer contacts, dt %.1e s, frame %d' % (d.dt(), k), flush=True)
        if k + 1 < N and now - T0 < limit * 1.12: n = max(1, int(round((t[k + 1] - t[k]) / d.dt() / SUB))); d.run(n * SUB, pose(np.linspace(t[k], t[k + 1], n + 1) - LAG), SUB)
    d.close(); return X, Q, np.array(G)

class MaskSink:
    """visible peas of every frame, taken while the simulation runs"""
    def __init__(self, t, J, rad, tray, region):
        self.M = Masker(tray); self.R, self.p = fk(PchipInterpolator(t, J, axis=0)(np.clip(t - LAG, t[0], t[-1])) if len(t) > 1 else J); self.rad = rad; self.region = region; self.out = np.zeros((len(t), 480, 640), bool)
    def __call__(self, k, x): self.out[k] = clean(self.M(x, self.rad, self.R[k], self.p[k]) >= PEA0, self.region)

def main():
    a = [s for s in sys.argv[1:] if not s.startswith('--')]; IN, OUT = a[0], a[1]; render = '--render' in sys.argv; os.makedirs(OUT, exist_ok=True)
    t, J, first, mask, region = load(IN); x, rad, tray, H = start_state(first, mask, J[0]); print('peas', len(x), 'tray', {k: round(float(v), 4) for k, v in tray.items()}, '%.1f s' % (time.time() - T0), flush=True)
    M = MaskSink(t, J, rad, tray, region > 0); X, Q, G = simulate(t, J, x, rad, tray, states=render, limit=145, log=True, on_frame=M)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), peas=M.out); np.savez(os.path.join(OUT, 'scale.npz'), grams=G); print('masks written %.1f s' % (time.time() - T0), flush=True)
    if render: from movie import movies; movies(OUT, first, mask, region, t, J, X, Q, rad, tray, LAG, T0 + 540); print('videos written %.1f s' % (time.time() - T0), flush=True)

if __name__ == '__main__': main()
