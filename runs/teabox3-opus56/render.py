"""Small software renderer: planar faces, exact per-pixel depth, projective texture from first.png."""
import numpy as np, cv2
from scene import *
from physics import BODIES, NSEG
IDX = {b: i for i, b in enumerate(BODIES)}
DOOR, STRAP, ROBOT, BOX, TRAY = 1, 2, 3, 4, 5
ORANGE = (30, 68, 188); BLACK = (27, 24, 23); SILVER = (168, 168, 166); WOOD = (128, 160, 186); BROWN = (58, 76, 104); STRAPC = (180, 189, 196)
class Part:
    def __init__(s, body, V, faces, col, id, tex=False, two=False, bias=1.):
        s.body, s.V, s.faces, s.col, s.id, s.tex, s.two, s.bias = body, np.asarray(V, float), faces, col, id, tex, two, bias
def boxp(body, a, b, col, id, **k):
    V = [(x,y,z) for x in (a[0],b[0]) for y in (a[1],b[1]) for z in (a[2],b[2])]
    return Part(body, V, [(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)], col, id, **k)
def quad(body, V, col, id, **k): return Part(body, V, [tuple(range(len(V)))], col, id, **k)
def loft(body, st, col, yc=0., ch=.3, id=ROBOT):
    """stations (z, x0, x1, halfwidth): octagonal rings joined by quads"""
    V, F = [], []
    for z, x0, x1, w in st:
        a, b = (x1-x0)*ch, min((x1-x0), 2*w)*ch*.8
        V += [(x0+a,yc-w,z),(x1-a,yc-w,z),(x1,yc-w+b,z),(x1,yc+w-b,z),(x1-a,yc+w,z),(x0+a,yc+w,z),(x0,yc+w-b,z),(x0,yc-w+b,z)]
    for i in range(len(st)-1):
        for j in range(8):
            a, b = i*8+j, i*8+(j+1) % 8; F += [(a, b, b+8), (a, b+8, a+8)]
    n = len(V); F += [tuple(range(8)), tuple(range(n-8, n))]
    return Part(body, V, F, col, id)
def disc(body, c, ax, r, col, id=ROBOT, n=18):
    t = np.arange(n)/n*2*np.pi; u, v = [(1,2),(0,2),(0,1)][ax]; V = np.tile(np.array(c, float), (n,1)); V[:,u] += r*np.cos(t); V[:,v] += r*np.sin(t)
    return Part(body, V, [tuple(range(n))], col, id, two=True)
def robot_parts(p, full=True):
    R = []; ho, ha, jw = 'hand', 'servo', 'jaw'
    R.append(loft(jw, [(.0775,-.0055,-.001,.0045),(.070,-.0085,.0015,.0075),(.055,-.0115,.0035,.0085),(.038,-.0105,.0055,.0115),(.027,-.0095,.006,.019),(.017,-.009,.007,.0245)], ORANGE, p['zM']*.8))
    for s in (1,-1): R.append(boxp(jw, (-.0095, s*.0225 if s > 0 else -.0265, -.0115), (.0085, .0265 if s > 0 else -.0225, .022), ORANGE, ROBOT))
    R.append(loft(ho, [(.1145,.0085,.0125,.0045),(.108,.0065,.0175,.0075),(.094,.0075,.0225,.0085),(.071,.008,.029,.0115),(.060,.009,.0315,.019),(.050,.0105,.033,.0245)], ORANGE, p['zF']*.8))
    R.append(boxp(ho, (.010,-.0247,.018), (.0345,.0247,.050), ORANGE, ROBOT))
    R.append(boxp(ho, (-.028,-.0247,.004), (.033,.0247,.019), ORANGE, ROBOT))
    hx = p['yh']; hz = p['Lh']
    R.append(boxp(ho, (hx-.012,-.0205,hz-.017), (hx+.029,.0205,hz+.012), BLACK, ROBOT))
    R.append(boxp(ho, (-.0165,-.018,-.026), (.0165,.018,.004), BLACK, ROBOT))
    if not full: return R
    for y in (.0268,-.0268):
        for a in range(4): R.append(disc(jw, (.0062*np.cos(a*np.pi/2+.6), y, .0062*np.sin(a*np.pi/2+.6)), 1, .0019, SILVER))
    for y in (.0216,-.0216): R.append(disc(jw, (0,y,0), 1, .0105, SILVER))
    for x,z in ((.0165,.032),(.028,.030)): R.append(disc(ho, (x,.0249,z), 1, .0016, (20,40,110)))
    for z in (.03,.042,.054,.066): R.append(disc(jw, (-.003,p['zM']*.8+[.0175,.0112,.0093,.0085][int((z-.03)/.012+.1)],z), 1, .0008, (20,40,110)))
    xr, yr = p['xr'], p['yr']; dW, dE, dS = p['dW'], p['dE'], p['dS']; w = .042
    # wrist bracket (b3 frame origin = wrist axis)
    R.append(boxp('b3', (-.0125,dW-.003,-.0125), (.0125,dW,.026), BLACK, ROBOT)); R.append(boxp('b3', (-.0125,dW-w,-.0125), (.0125,dW-w+.003,.026), BLACK, ROBOT))
    R.append(boxp('b3', (min(xr-.0165,-.0125),dW-w,.0), (-.010,dW,.026), BLACK, ROBOT))
    for b, L, d0, d1 in (('b1', L1, dS, dE), ('b2', p['L2'], dE, dW)):
        n = .0125
        R.append(boxp(b, (-n,d0-.003,.0), (n,d0,.032), BLACK, ROBOT)); e = n if b != 'b1' else .008; R.append(boxp(b, (-e,d0-w,.0), (e,d0-w+.003,.032), BLACK, ROBOT))
        R.append(boxp(b, (-n,d0-w,.028), (n,d0,.032), BLACK, ROBOT))
        R.append(boxp(b, (-n,d0-.004,.032), (n,d0-.001,L-.040), BLACK, ROBOT)); R.append(boxp(b, (-n,d0-w+.001,.032), (n,d0-w+.004,L-.040), BLACK, ROBOT))
        R.append(boxp(b, (-n,d0-w,L-.043), (n,d0,L-.038), BLACK, ROBOT))
        R.append(boxp(b, (-n+.0005,d1-w+.004,L-.038), (n-.0005,d1-.004,L+.0105), BLACK, ROBOT))
        R.append(boxp(b, (-n+.003,d1-.004,L-.036), (n-.003,d1-.0032,L-.014), (36,38,46), ROBOT))
        R.append(disc(b, (0,d0-.0005+.001,(L-.008)/2), 1, .0042, (150,150,150)))
    for b, d in (('b1',dS),('b2',dE),('b3',dW)):
        R.append(disc(b, (0,d+.0004,-.003), 1, .0088, SILVER)); R.append(boxp(b, (-.0125,d+.0002,.0015), (.0125,d+.0012,.02), BLACK, ROBOT))
        for x,z in ((0,0),(.0062,.002),(-.0062,.002),(0,.0072)): R.append(disc(b, (x,d+.0016,z), 1, .0021, (165,165,165)))
    r0, zt = p['r0'], p['zt']
    R.append(boxp('b0', (r0-.0125,dS-w+.004,-.036), (r0+.0125,dS-.004,.0105), BLACK, ROBOT)); R.append(boxp('b0', (r0-.0145,dS-w,-.043), (r0+.0145,dS,-.036), BLACK, ROBOT))
    R.append(boxp('b0', (r0-.0145,dS-.004,-.040), (r0+.0145,dS,-.026), BLACK, ROBOT)); R.append(boxp('b0', (r0-.009,dS-.004,-.03), (r0+.009,dS-.0032,-.012), (36,38,46), ROBOT))
    R.append(boxp('world', (-.030,-.022,zt+.005), (.016,.018,-.045), BLACK, ROBOT)); R.append(boxp('world', (.020,-.030,zt+.003), (.036,.006,-.046), BLACK, ROBOT))
    R.append(boxp('world', (-.052,-.012,zt), (-.036,.014,zt+.030), BLACK, ROBOT)); R.append(boxp('world', (-.050,-.026,zt+.002), (.050,.012,zt+.009), BLACK, ROBOT))
    R.append(boxp('world', (.046,-.040,zt), (.054,-.022,zt+.030), BLACK, ROBOT))
    for x,z in ((-.021,-.057),(-.011,-.057),(-.016,-.065)): R.append(disc('world', (x,.0184,z), 1, .0021, SILVER))
    return R
def box_parts(p, full=True):
    W,H,D,m,r,dB,dT,zT,zB = [p[k] for k in 'W H D m rec dB dT zT zB'.split()]; T = p['T']; hy, hz = p['HY'], p['HZ']; X = []
    q = lambda V, col=WOOD, **k: X.append(quad('box', V, col, BOX, **k)); mm = max(m, .003)
    q([(0,0,0),(0,D,0),(0,D,H),(0,0,H)], tex=True); q([(W,0,0),(W,D,0),(W,D,H),(W,0,H)]); q([(0,0,H),(W,0,H),(W,D,H),(0,D,H)]); q([(0,D,0),(W,D,0),(W,D,H),(0,D,H)])
    q([(0,0,0),(W,0,0),(W,0,dB),(0,0,dB)], tex=True)                 # lower door and frame
    q([(0,0,dT),(W,0,dT),(W,0,H),(0,0,H)], tex=True)
    e = 1e-4; q([(0,0,dB),(m,0,dB),(m,0,dT),(0,0,dT)], tex=True); q([(W-m,0,dB),(W,0,dB),(W,0,dT),(W-m,0,dT)], tex=True)
    q([(m,0,dB),(W-m,0,dB),(W-m,D,dB),(m,D,dB)], (70,95,120), bias=.96); q([(m,0,dT),(W-m,0,dT),(W-m,D,dT),(m,D,dT)], (55,75,95), bias=.96)
    q([(m,0,dB),(m,D,dB),(m,D,dT),(m,0,dT)], (70,95,120), bias=.96); q([(W-m,0,dB),(W-m,D,dB),(W-m,D,dT),(W-m,0,dT)], (85,115,140), bias=.96); q([(m,D*.9,dB),(W-m,D*.9,dB),(W-m,D*.9,dT),(m,D*.9,dT)], (40,55,75), bias=.96)
    o = np.array([0, hy, hz]); C = door_corners(p)-o
    X.append(Part('door', C, [(0,4,5,1)], (165,178,180), DOOR, tex=True)); X.append(Part('door', C, [(0,1,3,2),(4,6,7,5),(2,3,7,6),(0,2,6,4),(1,5,7,3)], (60,84,118), DOOR))
    rr = (dT-hz)*.97; th = np.linspace(0, 1.50, 14); y0 = r+T-hy
    arc = [(y0,.004)]+[(y0+k*np.sin(a), max(k*np.cos(a), .004)) for a in th for k in [rr*(.86+.10*min(a, 1.))]]
    for x in (m+.002, m+(W-2*m)*.36, m+(W-2*m)*.68, W-m-.002): X.append(quad('door', [(x,y,z) for y,z in arc], BROWN, TRAY, two=True))
    return X
def strap_faces(nodes, xdir, updir, wid=.0052, opening=.0050):
    """teardrop band around the chain of strap nodes"""
    s = np.linspace(0, 1, 11); n = len(nodes)-1; C = np.array([[np.interp(a*n, np.arange(n+1), nodes[:,k]) for k in range(3)] for a in s])
    o = opening*np.sin(np.pi*np.clip(s, 0, 1)**1.35)**.8*(s < 1); o[-2] = max(o[-2], opening*.62)
    A = C+updir*o[:,None]; B = C-updir*o[:,None]; loop = np.vstack([A, B[::-1][1:]])
    t = np.gradient(loop, axis=0); nr = np.cross(t, xdir); nr /= np.linalg.norm(nr, axis=1, keepdims=True)+1e-9; F = []; h = .0011
    c = [loop+a*xdir*wid+b*nr*h for a, b in ((-1,-1),(1,-1),(1,1),(-1,1))]
    for i in range(len(loop)-1):
        for k in range(4): F.append(np.array([c[k][i], c[(k+1)%4][i], c[(k+1)%4][i+1], c[k][i+1]]))
    return F
class Raster:
    def __init__(s, cam, bg=None):
        s.c = cam; s.iz = np.full((cam.h, cam.w), 1e-6, np.float32); s.id = np.zeros((cam.h, cam.w), np.uint8)
        s.img = None if bg is None else bg.astype(np.float32).copy()
        s.light = np.array([-.35, .55, .75])/np.linalg.norm([-.35, .55, .75])
    def face(s, P, col, id, tex=None, shade=True, bias=1.):
        c = s.c; Y = c.cam(P)
        if (Y[:,2] < .02).any(): return
        q = c.px(Y); x0, y0 = np.floor(q.min(0)).astype(int); x1, y1 = np.ceil(q.max(0)).astype(int)+1
        x0, y0, x1, y1 = max(x0,0), max(y0,0), min(x1,c.w), min(y1,c.h)
        if x0 >= x1 or y0 >= y1: return
        n = np.zeros(3)
        for i in range(len(Y)): n += np.cross(Y[i]-Y[0], Y[(i+1)%len(Y)]-Y[0])
        L = np.linalg.norm(n)
        if L < 1e-12: return
        n /= L; d = n@Y.mean(0)
        if abs(d) < 6e-4: return             # seen edge-on
        M = np.zeros((y1-y0, x1-x0), np.uint8); cv2.fillPoly(M, [np.round((q-[x0,y0])*16).astype(np.int32).reshape(-1,1,2)], 1, shift=4)
        iz = (n[0]*c.X[y0:y1,x0:x1]+n[1]*c.Y[y0:y1,x0:x1]+n[2])/d; vz = 1/Y[:,2]; iz = np.clip(iz, vz.min(), vz.max())*bias
        w = (M > 0) & (iz > s.iz[y0:y1,x0:x1])
        if not w.any(): return
        s.iz[y0:y1,x0:x1][w] = iz[w]; s.id[y0:y1,x0:x1][w] = id
        if s.img is None: return
        k = 1.
        if shade:
            nw = n@c.R; nw = -nw if d > 0 else nw; k = .62+.45*max(0, nw@s.light)+.12*nw[2]
        if tex is None: s.img[y0:y1,x0:x1][w] = np.array(col, np.float32)*k
        else:
            z = 1/iz[w]; X = np.stack([c.X[y0:y1,x0:x1][w]*z, c.Y[y0:y1,x0:x1][w]*z, z], 1)@c.R+c.C; s.img[y0:y1,x0:x1][w] = tex(X)
    def add(s, part, pos, mat, tex=None):
        W = part.V@mat.T+pos
        for f in part.faces: s.face(W[list(f)], part.col, part.id, tex if part.tex else None, bias=part.bias)
def draw(ras, parts, P, R, p, tex=None):
    """P, R: poses of BODIES in one frame"""
    for q in parts:
        i = IDX.get(q.body); pos, mat = (np.zeros(3), np.eye(3)) if i is None else (P[i], R[i])
        ras.add(q, pos, mat, None if tex is None or not q.tex else (lambda X, b=q.body, pos=pos, mat=mat: tex(b, (X-pos)@mat)))
def strap_nodes(p, P, R):
    ls = p['hl']/NSEG; k = IDX['s0']; N = [P[k+i] for i in range(NSEG)]; N.append(N[-1]+R[k+NSEG-1]@[0,-ls,0]); return np.array(N)
def draw_strap(ras, p, P, R):
    k = IDX['s1']; m = R[k]
    for f in strap_faces(strap_nodes(p, P, R), m[:,0], m[:,2]): ras.face(f, STRAPC, STRAP)
def lower_strap(ras, p, P, R):
    b = IDX["box"]; ls = .031; o = np.array([p['W']/2+p['hx'], p['rec'], p['zT']-(p['dT']-p['hz'])]); a = np.linspace(0, 1, 6)
    N = np.stack([np.full(6, o[0]), o[1]-ls*a, o[2]+.004*a-.004*a*a], 1)@R[b].T+P[b]
    for f in strap_faces(N, R[b][:,0], R[b][:,2]): ras.face(f, STRAPC, BOX)
def masks(p, P, R, idx=None):
    cam = Camera.real(p); parts = box_parts(p)+robot_parts(p, False); idx = range(len(P)) if idx is None else idx
    out = np.zeros((len(idx), 480, 640), bool)
    for j, i in enumerate(idx):
        r = Raster(cam); draw(r, parts, P[i], R[i], p); draw_strap(r, p, P[i], R[i]); out[j] = r.id == DOOR
    return out
