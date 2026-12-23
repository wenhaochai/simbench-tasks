"""Small software ray caster (numpy only): silhouettes for masks.npz and shaded frames for the videos."""
import numpy as np, cv2
from scipy.spatial import ConvexHull
from scene import *
from physics import finger_parts, R as ROPE, layout
W, H = 640, 480
YEL, FLUFF, NUT, WHITE, BLACK, GREEN = (142, 218, 226), (165, 222, 228), (58, 60, 62), (236, 238, 241), (30, 27, 27), (34, 140, 100)

class Cam:
    def __init__(s, pos=None, look=None, f=None, sub=1):
        u, v = np.meshgrid(np.arange(W), np.arange(H)); s.novel = pos is not None
        if not s.novel: s.o = CAM; s.D = rays(u, v); s.R = RC; s.f = C['f']
        else:
            s.o = np.array(pos, float); z = np.array(look) - s.o; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x); s.R = np.c_[x, np.cross(z, x), z]; s.f = f
            s.D = np.stack([(u - 320)/f, (v - 240)/f, np.ones_like(u, float)], -1) @ s.R.T
        s.D = s.D.astype(np.float32)
    def proj(s, P):
        if not s.novel: return project(P)
        X = (np.asarray(P) - s.o) @ s.R; z = np.maximum(X[..., 2], .01); return np.stack([320 + s.f*X[..., 0]/z, 240 + s.f*X[..., 1]/z], -1), X[..., 2]

def box(c, h, eul=None):
    v = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])*np.array(h)
    if eul is not None: v = v @ cv2.Rodrigues(np.array(eul, float))[0].T
    return v + np.array(c)

def cyl(c, axis, r, h, n=14):
    a = np.arange(n)*2*np.pi/n; e = [i for i in range(3) if i != axis]; v = np.zeros((2*n, 3)); v[:, e[0]] = np.tile(r*np.cos(a), 2); v[:, e[1]] = np.tile(r*np.sin(a), 2)
    v[:, axis] = np.r_[np.full(n, -h), np.full(n, h)]; return v + np.array(c)

def hull(v):
    v = np.asarray(v, float); e = np.unique(np.round(ConvexHull(v).equations, 5), axis=0); return v, e[:, :3], -e[:, 3]

def robot_parts(par):
    from physics import jaw_turn
    F, M = finger_parts(par); g = C['green']; P = []
    add = lambda b, v, c, t=0: P.append((b, hull(v if b != 'jaw' or t or c is GREEN else v @ jaw_turn().T), c, t))
    for v in F: add('gripper', v, WHITE, 1)
    for v in M: add('jaw', v, WHITE, 2)
    # green pads
    def pad(tip, cen, z, sgn, y0, wid):
        t = np.array(tip); c = np.array(cen); b = t + (c - t)*1.5; t = t + (c - t)*.15; w = wid/2
        v = [[t[0], t[1], z[0]], [b[0] - w, b[1], z[1]*1.1], [b[0] + w, b[1], z[1]*1.1]]; v = np.array(v); v[:, 2] = sgn*(.0063 - par['fz']); q = v.copy(); q[:, 2] = -sgn*.002; return np.vstack([v, q])
    add('gripper', pad(g['ft'], g['fc'], g['fz'], -1, 0, .0140), GREEN); add('jaw', pad(g['mt'], g['mc'], [-g['mz'][0], -g['mz'][1]], 1, 0, .0140), GREEN)
    add('gripper', box([.0225, -.0225, .006], [.0135, .0145, .013]), WHITE); add('gripper', box([-.001, -.011, .012], [.0365, .0035, .019]), WHITE)
    add('gripper', box([-.0150, -.0270, .016], [.0210, .0125, .016]), BLACK)
    add('jaw', np.vstack([cyl([-.001, -.002, .009], 2, .0118, .003), box([-.004, -.022, .009], [.010, .009, .003])]), WHITE)
    for i, j in ((-1, -1), (-1, 1), (1, -1), (1, 1)): add('jaw', cyl([-.001 + .0048*i, -.004 + .0055*j, .0115], 2, .0018, .001, 8), (110, 112, 118))
    add('gripper', cyl([0, -.004, 0], 1, .018, .005), WHITE)
    # wrist, lower arm, upper arm, shoulder, base (rough boxes along the links of the public model)
    add('wrist', box([0, -.028, .003], [.013, .0250, .022]), WHITE); add('wrist', box([.0, -.030, .0265], [.0105, .016, .0025]), BLACK); add('wrist', cyl([0, 0, 0], 0, .0145, .019), WHITE)
    add('lower', box([0, .004, .068], [.0155, .0145, .048]), WHITE); add('lower', cyl([0, 0, 0], 0, .018, .021), WHITE); add('lower', box([0, .005, .118], [.0165, .013, .0225]), BLACK)
    add('upper', box([0, .057, .012], [.016, .046, .0145]), WHITE); add('upper', box([0, .100, .026], [.0165, .0225, .013]), BLACK); add('upper', cyl([0, 0, 0], 0, .019, .021), WHITE)
    add('shoulder', box([0, .098, .024], [.0225, .0225, .0145]), WHITE); add('shoulder', box([0, .060, .012], [.0215, .021, .024]), WHITE); add('shoulder', box([0, .104, .024], [.0165, .0215, .013]), BLACK)
    add('shoulder', cyl([0, .085, .046], 2, .0155, .008), BLACK)
    return P

class Scene:
    def __init__(s, m, par, arm_from=0):
        s.par = par; r = ROPE; ks, L = layout(r); s.prims = []; bid = lambda n: m.body(n).id
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]; bn = m.body(b).name; Rg = np.zeros(9); import mujoco; mujoco.mju_quat2Mat(Rg, m.geom_quat[g]); Rg = Rg.reshape(3, 3); p = m.geom_pos[g]; sz = m.geom_size[g]
            if bn == 'nut': s.prims.append(('hull', b, hull(box([0, 0, 0], sz) @ Rg.T + p), NUT, 0, 1))
            elif bn[0] == 'r' and bn[1:].isdigit():
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE: s.prims.append(('cap', b, (p, p, sz[0]), YEL, 0, 2))
                else: s.prims.append(('cap', b, (p - Rg[:, 2]*sz[1], p + Rg[:, 2]*sz[1], sz[0]), FLUFF if sz[0] > r['rad']*1.2 else YEL, 0, 2))
        for bn, h, c, t in robot_parts(par): s.prims.append(('hull', bid(bn), h, c, t, 3))
        # static base of the arm (body 0 = world)
        for c, h, q in (([0, -.030, .022], [.034, .046, .018], WHITE), ([0, .035, .012], [.050, .040, .010], WHITE), ([0, -.036, .046], [.026, .034, .012], WHITE), ([.0, -.0, .0025], [.055, .080, .0022], (70, 130, 20)), ([-.004, -.096, .040], [.016, .012, .019], BLACK), ([-.004, -.098, .014], [.018, .014, .008], (90, 130, 40))):
            s.prims.append(('hull', 0, hull(box(c, h)), q, 0, 3))

    def cast(s, cam, pos, rot, shade=False, near_only=False, skip_base=False):
        Z = np.full((H, W), np.inf, np.float32); ID = np.zeros((H, W), np.uint8); col = np.zeros((H, W, 3), np.float32) if shade else None
        lim = [0, 0, W, H]; first = True
        light = np.array([-.25, .25, .93]); light /= np.linalg.norm(light)
        for kind, b, geo, c, tag, idn in s.prims:
            if skip_base and b == 0: continue
            pb, Rb = pos[b], rot[b]
            if kind == 'hull':
                V = geo[0] @ Rb.T + pb; uv, z = cam.proj(V)
            else:
                a, e, r = geo; a = Rb @ a + pb; e = Rb @ e + pb; uv, z = cam.proj(np.array([a, e])); q = r*cam.f/np.maximum(z, .03) + 2; uv = np.vstack([uv - q[:, None], uv + q[:, None]])
            if z.min() < .025: continue
            u0, v0 = np.floor(uv.min(0)).astype(int) - 1; u1, v1 = np.ceil(uv.max(0)).astype(int) + 2
            if near_only and idn == 3:      # masks: occluders matter only where the rope is
                if first:
                    first = False; yy, xx = np.nonzero(ID)
                    if not len(yy): return Z, ID, col
                    lim = [xx.min(), yy.min(), xx.max() + 1, yy.max() + 1]
            u0, v0 = max(u0, lim[0]), max(v0, lim[1]); u1, v1 = min(u1, lim[2]), min(v1, lim[3])
            if u1 <= u0 or v1 <= v0: continue
            D = cam.D[v0:v1, u0:u1]; O = cam.o
            if kind == 'hull':
                N = geo[1] @ Rb.T; o = geo[2] - N @ (O - pb); dn = D @ N.T.astype(np.float32); t = o.astype(np.float32)/np.where(np.abs(dn) < 1e-9, 1e-9, dn)
                tn = np.where(dn < 0, t, -np.inf); k = tn.argmax(-1); t0 = np.take_along_axis(tn, k[..., None], -1)[..., 0]; t1 = np.where(dn > 0, t, np.inf).min(-1); hit = (t0 < t1) & (t0 > 0)
                nrm = N[k] if shade else None
            else:
                x = e - a; L2 = x @ x; dd = (D*D).sum(-1); m0 = O - a
                if L2 > 1e-12:
                    dx = D @ x; mx = m0 @ x; A = dd - dx*dx/L2; B = D @ m0 - dx*mx/L2; Cc = m0 @ m0 - mx*mx/L2 - r*r; disc = B*B - A*Cc
                    tt = (-B - np.sqrt(np.maximum(disc, 0)))/A; s1 = (mx + tt*dx)/L2; cylh = (disc > 0) & (s1 >= 0) & (s1 <= 1)
                else: tt = np.zeros(D.shape[:2]); cylh = np.zeros(D.shape[:2], bool); s1 = tt
                t0 = np.where(cylh, tt, np.inf); cen = a + np.where(cylh, s1, 0)[..., None]*x if shade else None
                for c0 in (a, e):
                    mm = O - c0; B = D @ mm; disc = B*B - dd*(mm @ mm - r*r); tt = np.where(disc > 0, (-B - np.sqrt(np.maximum(disc, 0)))/dd, np.inf); w = tt < t0
                    if shade: cen[w] = c0
                    t0 = np.where(w, tt, t0)
                hit = np.isfinite(t0)
                if shade: nrm = (O + np.where(hit, t0, 0)[..., None]*D - cen)/r
            sub = Z[v0:v1, u0:u1]; w = hit & (t0 < sub)
            if not w.any(): continue
            sub[w] = t0[w]; ID[v0:v1, u0:u1][w] = idn
            if shade:
                n = nrm[w]; view = -D[w]/np.linalg.norm(D[w], axis=1, keepdims=True); lam = np.clip(n @ light, 0, 1); q = .52 + .33*lam + .15*np.clip((n*view).sum(1), 0, 1)
                if idn == 2:   # faint braid pattern
                    X = (O + t0[w][:, None]*D[w] - pb) @ Rb; q = q*(1 + .05*np.sin(X[:, 0]*3500 + 3*np.arctan2(X[:, 2], X[:, 1])))
                col[v0:v1, u0:u1][w] = np.array(c, np.float32)*q[:, None]
        return Z, ID, col

    def mask(s, cam, pos, rot): return np.isin(s.cast(cam, pos, rot, near_only=True)[1], (1, 2))
