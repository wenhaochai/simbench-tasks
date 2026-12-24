"""Camera side: fit of the start state to the first mask, and exact silhouettes of the simulated bodies."""
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
import scene as sc, robot_model as rm

_A = np.linspace(0, 2*np.pi, 48, endpoint=False); _CS = np.c_[np.cos(_A), np.sin(_A), 0*_A]
def _ring(r, z): return _CS*r + [0, 0, z]
CONE = np.r_[_ring(sc.R_TOP, sc.CUP_H), _ring(sc.R_BOT, sc.H_RIM)]; RIM = np.r_[_ring(sc.R_RIM, .0004), _ring(sc.R_RIM, sc.H_RIM)]
def hull(P): return cv2.convexHull(P.astype(np.float32))[:, 0].astype(float)
def cup_polys(p, M=np.eye(3)):
    return [hull(sc.project(V @ M.T + p)[0]) for V in (CONE, RIM)]

def sdist(P, a):
    """signed distance of points to a convex polygon, inside > 0"""
    b = np.roll(a, -1, 0); e = b-a; L = np.linalg.norm(e, axis=1)+1e-9; n = np.c_[e[:, 1], -e[:, 0]]/L[:, None]
    d = P[:, None]-a[None]; h = (d*n[None]).sum(2)*-np.sign(np.sum(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]))
    t = np.clip((d*e[None]).sum(2)/(L*L), 0, 1); q = np.linalg.norm(d-t[..., None]*e[None], axis=2).min(1)
    return np.where(h.min(1) > 0, q, -q)

MEAN_START = np.array([[.3672, .1690], [.3603, .0815], [.2851, .1278]])     # typical places of cup 1, 2, 3
def fit_cups(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    P = np.concatenate([c[:, 0] for c in cs if len(c) > 40]).astype(float); ys, xs = np.nonzero(mask); c0 = np.array([xs.mean(), ys.mean()])
    def fit(x0, n, nfev):
        Q = P[np.linspace(0, len(P)-1, min(n, len(P))).astype(int)]
        def one(q):
            d = np.full(len(Q), -1e9)
            for pl in cup_polys(np.r_[q, sc.TABLE]): d = np.maximum(d, sdist(Q, pl))
            return d
        def gap(q): return [3000*min(0, np.linalg.norm(q[i]-q[j])-2*sc.R_RIM) for i, j in ((0, 1), (0, 2), (1, 2))]
        def res(x): q = x.reshape(-1, 2); return np.r_[np.max([one(a) for a in q], 0)-.5, gap(q)]
        def jac(x):                                                 # each cup is moved alone: 6 cheap evaluations
            q = x.reshape(-1, 2); D = np.array([one(a) for a in q]); r0 = np.r_[D.max(0)-.5, gap(q)]; J = np.zeros((len(r0), 6)); h = 2e-4
            for k in range(6): p = q.copy(); p[k//2, k % 2] += h; E = D.copy(); E[k//2] = one(p[k//2]); J[:, k] = (np.r_[E.max(0)-.5, gap(p)]-r0)/h
            return J
        return least_squares(res, x0.ravel(), jac=jac, loss='soft_l1', f_scale=1.5, x_scale=.01, max_nfev=nfev)
    best = None; rng = np.random.default_rng(0)
    for k in range(10):
        x0 = MEAN_START + (rng.normal(0, .012, (3, 2)) if k else 0)
        m = np.concatenate([np.concatenate(cup_polys(np.r_[q, sc.TABLE])) for q in x0]).mean(0); x0 = x0 + np.array([(c0-m)[1], (c0-m)[0]])/1000.*(k % 3 != 1)
        s = fit(x0, 90, 14); e = np.sqrt(np.mean(s.fun[:-3]**2))
        if best is None or e < best[0]: best = (e, s.x)
        if best[0] < 1.3: break
    s = fit(best[1], 220, 12)
    print('start fit: %.2f px rms after %d tries' % (np.sqrt(np.mean(s.fun[:-3]**2)), k+1), flush=True)
    return s.x.reshape(-1, 2)

def robot_parts(rob, i, fing):
    """[(vertices in the world, material, name)] of all convex robot parts at frame i"""
    Ts = rm.fk_all(rob['joints'][i]); out = []
    for n, P, m in rm.hand_parts(): out.append((P @ Ts[6][:3, :3].T + Ts[6][:3, 3], m, n))
    for s, f in ((1, fing[0]), (-1, fing[1])):
        for P in rm.finger_parts(s): out.append(((P+[0, rm.Y0+s*f, 0]) @ Ts[6][:3, :3].T + Ts[6][:3, 3], 'black', 'finger'))
    for l, ps in rm.arm_parts().items():
        for n, P, m in ps: out.append((P @ Ts[l][:3, :3].T + Ts[l][:3, 3], m, n))
    return out

def _fill(m, pl, S, x0=0, y0=0):
    # a pixel is covered if its centre is inside: draw on an S times finer grid
    q = (np.clip(pl, -900, 1600)+.5)*S-.5-[x0, y0]; cv2.fillConvexPoly(m, np.round(q*16).astype(np.int32), 1, shift=4)

def cup_masks(rob, run):
    """visible part of the cups: silhouettes of the three cups minus the robot parts in front of each of them"""
    n = len(rob['t']); out = np.zeros((n, 480, 640), bool); S = 2; last = None
    # all robot vertices in link frames, stacked: link number, finger sign, slices of the single parts
    P = [(6, 0, V) for _, V, _ in rm.hand_parts()]+[(6, s, V+[0, rm.Y0, 0]) for s in (1, -1) for V in rm.finger_parts(s)]+[(l, 0, V) for l, ps in rm.arm_parts().items() for _, V, _ in ps]
    X = np.concatenate([V for _, _, V in P]); L = np.concatenate([np.full(len(V), l) for l, _, V in P]); G = np.concatenate([np.full(len(V), s) for _, s, V in P]); st = np.r_[0, np.cumsum([len(V) for _, _, V in P])]
    for i in range(n):
        key = np.r_[run['poses'][i].ravel(), rob['joints'][i], run['fingers'][i]]
        if last is not None and np.abs(key-last).max() < 1e-5: out[i] = out[i-1]; continue
        last = key; Ts = np.array(rm.fk_all(rob['joints'][i])); f = run['fingers'][i]; Y = X.copy(); Y[:, 1] += np.where(G > 0, f[0], 0)-np.where(G < 0, f[1], 0)
        W = np.einsum('nij,nj->ni', Ts[L, :3, :3], Y)+Ts[L, :3, 3]; u, z = sc.project(W); lo_, hi_, zm = np.minimum.reduceat(u, st[:-1]), np.maximum.reduceat(u, st[:-1]), np.minimum.reduceat(z, st[:-1]); fl = []
        for k in np.nonzero((zm > .05) & (hi_[:, 0] > 0) & (lo_[:, 0] < 640) & (hi_[:, 1] > 0) & (lo_[:, 1] < 480))[0]: fl.append((W[st[k]:st[k+1]], u[st[k]:st[k+1]], lo_[k], hi_[k]))
        M = np.zeros((480*S, 640*S), np.uint8); box_ = [640, 480, 0, 0]
        for p in run['poses'][i]:
            Rm = R.from_quat([p[4], p[5], p[6], p[3]]).as_matrix(); cp = cup_polys(p[:3], Rm); A = np.concatenate(cp); lo, hi = A.min(0), A.max(0)
            x0, y0 = max(0, int(lo[0])-1), max(0, int(lo[1])-1); x1, y1 = min(640, int(hi[0])+2), min(480, int(hi[1])+2)
            if x1 <= x0 or y1 <= y0: continue
            C = np.zeros(((y1-y0)*S, (x1-x0)*S), np.uint8)
            for pl in cp: _fill(C, pl, S, x0*S, y0*S)
            for V, pl, l2, h2 in fl:
                if h2[0] < x0 or l2[0] > x1 or h2[1] < y0 or l2[1] > y1 or not hides(V, p[:3], Rm[:, 2]): continue
                Q = np.zeros_like(C); _fill(Q, hull(pl), S, x0*S, y0*S); C[Q > 0] = 0
            M[y0*S:y1*S, x0*S:x1*S] |= C; box_ = [min(box_[0], x0), min(box_[1], y0), max(box_[2], x1), max(box_[3], y1)]
        x0, y0, x1, y1 = box_
        if x1 > x0: c = M[y0*S:y1*S, x0*S:x1*S]; out[i, y0:y1, x0:x1] = c[::2, ::2]+c[1::2, ::2]+c[::2, 1::2]+c[1::2, 1::2] >= 2      # S = 2
    return out

def hides(V, lo, a):
    """does a convex robot part hide the cup (axis lo + s*a)? Compare the depth of both along the common line of sight."""
    c = V.mean(0); eye = sc.EYE; d = c-eye; d /= np.linalg.norm(d)
    # ray through the part: is the cup hit nearer or farther? cup as a cone; use the closest approach of the ray to the cup axis
    w = eye-lo; b = d@a; den = 1-b*b; s = np.clip(((w@a)-(w@d)*b)/den if den > 1e-6 else 0, 0, sc.CUP_H); q = lo+s*a
    tc = (q-eye)@d; tp = (c-eye)@d
    r = sc.R_TOP+(sc.R_BOT-sc.R_TOP)*(1-s/sc.CUP_H); off = np.linalg.norm(eye+d*tc-q)
    front = tc - np.sqrt(max(r*r-off*off, 0))/max(np.sqrt(den), .3)
    return tp < front if off < r else tp < tc
