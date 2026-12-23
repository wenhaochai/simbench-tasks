import sys, os, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2
cv2.setNumThreads(1)
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from physics import simulate, half_gap
from vision import load_cam, first_pose, predict_masks

def ensemble(t, S, p0, P, log=print, n=48, budget=28):
    """Several runs around the estimated start; keep those whose fingers are stopped by the block the way the
    recorded opening says, then return the most central run (contact is chaotic, the centre is the safest guess)."""
    rng = np.random.default_rng(0); runs = []; wide = 1.; T0 = time.time()
    for k in range(n):
        Q = dict(P); q = np.array(p0, float)
        if k == n//2 and sum(o['cost'] < .012 for o in runs) < 4: wide = 2.5  # start probably misjudged: search wider
        if k:
            z = rng.normal(size=6)*wide; q += z[:3]*[.012, .015, .10]
            Q['muf'] = P['muf']*np.exp(.15*z[3]); Q['yf'] = P['yf']+.012*z[4]; Q['mut'] = P['mut']*np.exp(.2*z[5])
        try: o = simulate(t, S, q, Q)
        except Exception as e: log('run failed', e); continue
        if not np.isfinite(o['pos']).all(): continue
        g = o['traj'][:, 6]; w = g < 4.4
        o['cost'] = float(np.abs(o['hg'].mean(1)-half_gap(g, P))[w].mean()) if w.any() else 0.
        runs.append(o)
        if time.time()-T0 > budget: break
    c = np.array([o['cost'] for o in runs]); X = np.array([o['pos'] for o in runs])
    ok = np.nonzero(c <= c.min()+.008)[0]
    D = np.linalg.norm(X[ok][:, None]-X[ok][None], axis=-1).mean(-1).mean(1)
    i = ok[D.argmin()]
    log('runs', len(runs), 'consistent', len(ok), 'cost', c.min().round(4), c.max().round(4), 'spread', D.min().round(3))
    return runs[i]

def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; IN, OUT = a[:2]; os.makedirs(OUT, exist_ok=True)
    P = json.load(open(H+'/params.json')); cam = load_cam(P)
    img = cv2.imread(IN+'/first.png'); mask = cv2.imread(IN+'/mask_block.png', 0) > 127; r = np.load(IN+'/robot.npz'); t = r['t'].astype(float); S = r['state'].astype(float)
    p0, tab, M0 = first_pose(cam, img, mask, P); print('start pose', p0.round(3))
    s = ensemble(t, S, p0, P)
    np.savez_compressed(OUT+'/masks.npz', block=predict_masks(cam, s, P, mask, M0))
    if '--render' in sys.argv:
        from render import render; render(OUT, img, mask, s, P, cam, t)

if __name__ == '__main__': main()
