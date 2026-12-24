"""When was each row of robot.npz really recorded?

The images are evenly spaced (5 Hz) but the robot rows are samples of a slower, asynchronous log (about 7 Hz): between two rows the
log advanced by 1 or 2 samples, so a steady motion shows up as steps of alternating size.  On the dev videos this explains timing
errors of up to 0.1 s (2-3 px).  The number of log samples between rows is recovered from the robot motion alone: a regular clock with
unknown phase, plus the assumption that the arm moves smoothly.  Only the time stamps of the robot rows change, never a position."""
import numpy as np

RATE, LAG = 1.392, -0.70         # log samples per image; delay of the image behind the row, in log samples (dev videos)

def _path(x, base, frac, w_off, w_acc):
    """best sample numbers k = base + j, j in (-1, 0, 1), for one clock phase (dynamic programming over the last two choices)"""
    n = len(x); J = np.array([-1, 0, 1]); BIG = 1e9
    off = w_off*np.stack([np.maximum(0, frac-0.05)+0.35, np.zeros(n), np.maximum(0, 0.95-frac)+0.35], 1)   # leaving the regular clock costs more when far from a tick
    D = np.full((3, 3), BIG); back = []
    for a in range(3):
        for b in range(3):
            if base[1]+J[b]-base[0]-J[a] >= 1: D[a, b] = off[0, a]+off[1, b]
    for i in range(2, n):
        N = np.full((3, 3), BIG); P = np.zeros((3, 3), int)
        for b in range(3):
            for c in range(3):
                d2 = base[i]+J[c]-base[i-1]-J[b]
                if d2 < 1 or d2 > 3: continue
                v2 = (x[i]-x[i-1])/d2; best = BIG; arg = 0
                for a in range(3):
                    if D[a, b] >= BIG: continue
                    d1 = base[i-1]+J[b]-base[i-2]-J[a]
                    c_ = D[a, b]+w_acc*np.linalg.norm(v2-(x[i-1]-x[i-2])/d1)
                    if c_ < best: best, arg = c_, a
                N[b, c] = best+off[i, c]; P[b, c] = arg
        D = N; back.append(P)
    b, c = np.unravel_index(np.argmin(D), D.shape); cost = D[b, c]; seq = [c, b]
    for P in back[::-1]: seq.append(P[seq[-1], seq[-2]])
    return cost, base+J[np.array(seq[::-1])]

def row_times(t, state, w_off=0.05, w_acc=1.0, info=False):
    """time (s, on the clock of the images) at which each row of `state` was recorded"""
    n = len(t); 
    if n < 4: return np.asarray(t, float)
    dt = (t[-1]-t[0])/(n-1); x = np.asarray(state, float)[:, :3]; i = np.arange(n); best = None
    for r in (RATE-0.004, RATE, RATE+0.004):
        for ph in np.arange(0, 1, 0.05):
            u = r*i+ph; base = np.floor(u+1e-9); cost, k = _path(x, base, u-base, w_off, w_acc)
            if best is None or cost < best[0]: best = (cost, k, r, ph)
    cost, k, r, ph = best; tt = t[0]+(k-ph-LAG)/r*dt
    return (tt, best) if info else tt
