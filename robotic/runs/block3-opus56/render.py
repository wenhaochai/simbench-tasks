"""Software renderer (numpy z-buffer, deferred shading). Used for the visible-block mask and both videos."""
import numpy as np, cv2
from physics import hexagon

# ---------------------------------------------------------------- mesh pieces: (vertices, triangles, normals per triangle corner)
def _flat(V, F):
    V = np.asarray(V, float); F = np.asarray(F, int); n = np.cross(V[F[:, 1]]-V[F[:, 0]], V[F[:, 2]]-V[F[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-12; c = V.mean(0)
    s = np.sign(((V[F].mean(1)-c)*n).sum(1)); n *= np.where(s == 0, 1, s)[:, None]
    return V[F], np.repeat(n[:, None], 3, 1)

def prism(P, axis, lo, hi):
    """convex polygon P (2D) extruded along axis; the other two axes keep their order"""
    P = np.asarray(P, float); n = len(P); o = [a for a in range(3) if a != axis]; V = np.zeros((2*n, 3))
    V[:n, o] = P; V[n:, o] = P; V[:n, axis] = lo; V[n:, axis] = hi
    F = [(0, i, i+1) for i in range(1, n-1)] + [(n, n+i, n+i+1) for i in range(1, n-1)]
    for i in range(n): j = (i+1) % n; F += [(i, j, n+j), (i, n+j, n+i)]
    return _flat(V, F)

def box(lo, hi):
    return prism([(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])], 2, lo[2], hi[2])

def tube(path, rad, n=20, caps=True):
    """smooth surface of revolution-like tube through path points with radii"""
    path = np.asarray(path, float); rad = np.asarray(rad, float); a = np.linspace(0, 2*np.pi, n, endpoint=False); R = []; N = []
    T = np.gradient(path, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)+1e-12; u = np.array([0, 1., 0]); 
    if abs(T[0] @ u) > .9: u = np.array([1., 0, 0])
    for p, r, t in zip(path, rad, T):
        e = u - t*(u@t); e /= np.linalg.norm(e); f = np.cross(t, e); d = np.cos(a)[:, None]*e + np.sin(a)[:, None]*f
        R.append(p+r*d); N.append(d)
    X = []; M = []
    for i in range(len(path)-1):
        ds = np.linalg.norm(path[i+1]-path[i])+1e-9; dr = (rad[i+1]-rad[i])/ds
        for j in range(n):
            k = (j+1) % n
            for tri in (((i, j), (i, k), (i+1, k)), ((i, j), (i+1, k), (i+1, j))):
                X.append([R[a_][b_] for a_, b_ in tri]); M.append([N[a_][b_]-dr*T[a_] for a_, b_ in tri])
    if caps:
        for i, s in ((0, -1), (len(path)-1, 1)):
            for j in range(n): X.append([path[i], R[i][j], R[i][(j+1) % n]]); M.append([s*T[i]]*3)
    X = np.array(X); M = np.array(M); M /= np.linalg.norm(M, axis=2, keepdims=True)+1e-12
    return X, M

def ball(c, r, n=10):
    a = np.linspace(-np.pi/2+.05, np.pi/2-.05, n//2+2); c = np.asarray(c, float)
    return tube(c+np.c_[0*a, 0*a, r*np.sin(a)], r*np.cos(a), n, False)

# ---------------------------------------------------------------- materials: diffuse colour (BGR), specular, emissive-like floor
MAT = {1: ((48, 62, 248), .10, .55), 2: ((252, 254, 252), .06, .93), 3: ((205, 206, 203), .35, .5), 4: ((34, 32, 30), .25, .45),
       5: ((205, 205, 200), .2, .75), 6: ((95, 95, 92), 0, .8), 7: ((115, 117, 115), .2, .6), 8: ((58, 57, 54), .2, .6)}
BLOCK = 1

def block_mesh(par, pose):
    V = hexagon(par) @ pose['block'][1].T + pose['block'][0]
    F = [(0, i+1, i) for i in range(1, 5)] + [(6, 6+i, 7+i) for i in range(1, 5)]
    for i in range(6): j = (i+1) % 6; F += [(i, j, 6+j), (i, 6+j, 6+i)]
    return [(_flat(V, F), BLOCK)]

def robot_mesh(par, pose, full=True):
    """gripper, flange and the last arm links, placed by the simulated gripper body"""
    g = []; y0 = par['yf']; y1 = y0+par['yd']; z0 = pose['arc']-.03; za = pose['arc']-par['tip']
    for s, h in ((-1, pose['gap'][0]), (1, pose['gap'][1])):
        q = lambda a, b: (min(s*a, s*b), max(s*a, s*b))
        a, b = q(h+.028, h+.065); g.append((box((a, y0, z0+.12), (b, y0+.05, z0+.64)), 5))      # pad: bright bevelled front edge
        g.append((prism([(s*(h+.028), y0+.05), (s*h, y0+.17), (s*h, y1), (s*(h+.05), y1), (s*(h+.05), y0+.05)], 2, z0+.12, z0+.64), 8))
        a, b = q(h+.035, h+.12); g.append((box((a, y0+.03, z0), (b, y1, z0+.86)), 4))          # finger
        P = [(s*(h+.02), .80+za), (s*(h+.17), .80+za), (s*(h+.33), 1.02+za), (s*(h+.24), 1.12+za), (s*(h+.04), 1.0+za)]
        g.append((prism(P, 1, y0+.02, y1-.02), 4))                                             # knuckle
        w = .40+.9*h; g.append((prism([(s*(h+.18), 1.0+za), (s*(h+.33), 1.02+za), (s*w, 1.36), (s*.45, 1.5)], 1, -.12, .16), 4))
        g.append((ball((s*(h+.105), y0-.01, .90+za), .032), 5)); g.append((ball((s*(h+.265), y0-.01, 1.06+za), .032), 5))
    if full:
        g.append((box((-.44, -.30, .92), (.44, .30, 1.12)), 4))                                # palm
        t = np.linspace(0, np.pi/2, 5); hw = [(.415, 1.99), (.45, 1.88), (.49, 1.68), (.505, 1.45), (.50, 1.25)]
        side = hw + [(.375+.125*np.cos(u), 1.20-.125*np.sin(u)) for u in t]
        P = [(x, z) for x, z in side] + [(-x, z) for x, z in side[::-1]]
        g.append((prism(P, 1, -.40, -.15), 2)); g.append((prism([(x*.86, min(z, 1.93)) for x, z in P], 1, -.15, .34), 2))
        for x, z in ((.336, 1.835), (.413, 1.655), (.412, 1.316)):
            for s in (-1, 1): g.append((box((s*x-.013, -.412, z-.016), (s*x+.013, -.39, z+.016)), 6))
        g.append((tube([(0, 0, 1.90), (0, 0, 2.26)], [.37, .37]), 3)); g.append((tube([(0, 0, 2.26), (0, 0, 2.285)], [.352, .352]), 7))
        g.append((tube([(0, 0, 2.285), (0, 0, 2.63)], [.37, .37]), 3)); g.append((tube([(-.34, -.1, 2.34), (-.52, -.1, 2.34)], [.05, .05], 10), 3))
        g.append((ball((-.53, -.1, 2.34), .075), 3))
    c, s = np.cos(par['yaw']), np.sin(par['yaw']); Y = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]); o = pose['grip']+0.
    g = [((X@Y.T+o, N@Y.T), m) for (X, N), m in g]
    if full:                                                                                   # wrist and arm links
        g.append((tube([o+(0, 0, 2.63), o+(0, 0, 3.22), o+(0, 0, 3.36), o+(0, 0, 3.44), o+(0, 0, 3.48)], [.39, .39, .36, .26, .10]), 2))
        e = o+(-.62, .25, 2.98); B = e+(-2.1, .7, 3.0)
        g.append((tube([o+(0, .1, 3.03), e+(.1, 0, 0)], [.36, .38]), 2))
        u = (B-e)/np.linalg.norm(B-e); g.append((tube([e-.40*u, e-.33*u, e-.2*u, e, e+.5*(B-e), B], [.06, .26, .40, .47, .48, .50]), 2))
    return g

# ---------------------------------------------------------------- z-buffer
def raster(cam, size, meshes):
    """returns id, depth, normal, world position; size = output pixels per side (the camera scales)"""
    k = size/cam['size']; ids = np.zeros((size, size), np.uint8); D = np.full((size, size), 1e9); N = np.zeros((size, size, 3), np.float32)
    f = cam['f']*k; c = (cam['c']+.5)*k-.5
    for (X, M), mat in meshes:
        Y = X@cam['R'].T+cam['T']; Z = Y[..., 2]
        P = c+f*Y[..., :2]/np.maximum(Z, .05)[..., None]
        ctr = -cam['R'].T@cam['T']; nf = np.cross(X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]); v = ctr-X[:, 0]
        nm = M.mean(1); ok = (Z.min(1) > .2) & ((nm*v).sum(1) > -.25*np.linalg.norm(v, axis=1))
        ok &= (P.min(1) < size).all(1) & (P.max(1) > -1).all(1)
        for i in np.nonzero(ok)[0]:
            p = P[i]; x0, y0 = np.maximum(np.ceil(p.min(0)), 0).astype(int); x1, y1 = np.minimum(np.floor(p.max(0)), size-1).astype(int)
            if x1 < x0 or y1 < y0: continue
            (ax, ay), (bx, by), (cx, cy) = p; den = (by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
            if abs(den) < 1e-9: continue
            xs = np.arange(x0, x1+1)[None]; ys = np.arange(y0, y1+1)[:, None]
            w0 = ((by-cy)*(xs-cx)+(cx-bx)*(ys-cy))/den; w1 = ((cy-ay)*(xs-cx)+(ax-cx)*(ys-cy))/den; w2 = 1-w0-w1
            z = 1/np.maximum(w0/Z[i, 0]+w1/Z[i, 1]+w2/Z[i, 2], 1e-9)
            S = (slice(y0, y1+1), slice(x0, x1+1)); q = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (z < D[S])
            if not q.any(): continue
            D[S][q] = z[q]; ids[S][q] = mat
            N[S][q] = (w0[..., None]*M[i, 0]+w1[..., None]*M[i, 1]+w2[..., None]*M[i, 2])[q]
    N /= np.linalg.norm(N, axis=2, keepdims=True)+1e-9
    W = rays(cam, size)*D[..., None]-cam['R'].T@cam['T']
    return ids, D, N, W

def rays(cam, size):
    k = size/cam['size']; u = ((np.arange(size)+.5)/k-.5-cam['c'])/cam['f']
    x, y = np.meshgrid(u, u); return np.dstack([x, y, np.ones_like(x)])@cam['R']

def block_mask(cam, par, pose, ss=2, cover=.2):
    ids = raster(cam, cam['size']*ss, block_mesh(par, pose)+robot_mesh(par, pose))[0] == BLOCK
    n = cam['size']; return ids.reshape(n, ss, n, ss).mean((1, 3)) >= cover

# ---------------------------------------------------------------- light
LIGHTS = [np.array(v, float)/np.linalg.norm(v) for v in ((.0, -.42, 1), (.12, -.36, 1), (-.12, -.36, 1), (0, -.28, 1), (.05, -.52, 1))]
def occluders(par, pose):
    o = pose['grip']; h = pose['gap'][0]; y0 = par['yf']; y1 = y0+par['yd']; b = pose['block'][0]; r = par['flat']/2
    return ([(o+(-.5, -.39, 1.0), o+(.5, .36, 2.2)), (o+(-h-.12, y0, .3), o+(-h, y1, 1.0)), (o+(h, y0, .3), o+(h+.12, y1, 1.0))],
            (b-(r, r, par['height']/2), b+(r, r, par['height']/2)))
def shadow(W, boxes):
    s = np.zeros(W.shape[:-1])
    for l in LIGHTS:
        hit = np.zeros(s.shape, bool)
        for lo, hi in boxes:
            with np.errstate(divide='ignore', invalid='ignore'):
                a = (lo-W)/np.where(l == 0, 1e-9, l); b = (hi-W)/np.where(l == 0, 1e-9, l)
            hit |= np.maximum(np.minimum(a, b).max(-1), .02) < np.maximum(a, b).min(-1)
        s += hit
    return s/len(LIGHTS)

def shade(cam, ids, N, W, par, pose):
    H, blk = occluders(par, pose); out = np.zeros(ids.shape+(3,), np.float32); C = -cam['R'].T@cam['T']; L = np.array([.1, -.55, .83])
    for m, (col, spec, amb) in MAT.items():
        q = ids == m
        if not q.any(): continue
        n, w = N[q].astype(float), W[q]; v = C-w; v /= np.linalg.norm(v, axis=1, keepdims=True); hv = L+v; hv /= np.linalg.norm(hv, axis=1, keepdims=True)
        n = np.where(((n*v).sum(1) < 0)[:, None], -n, n)
        dif = np.clip(n@L, 0, 1); sh = shadow(w+.01*n, H) if m == BLOCK else 0
        c = np.array(col, float)*(amb+(1-amb)*dif*1.1)[:, None]
        if m == BLOCK:
            top = np.clip(n[:, 2], 0, 1)[:, None]**2
            side = np.array([44, 58, 240.])*(.86+.16*np.clip(n@np.array([-.25, -.95, .1]), 0, 1))[:, None]
            c = side*(1-top)+top*(np.array([75, 145, 255.])*(1-sh)[:, None]+np.array([28, 32, 165.])*sh[:, None])
        c += 255*spec*(np.clip((n*hv).sum(1), 0, 1)**(12 if m == 3 else 30))[:, None]
        out[q] = c
    return out

# ---------------------------------------------------------------- background from the first frame, robot and block taken out
class Stage:
    def __init__(self, first, near, cam, par, pose0):
        self.cam, self.par = cam, par; im = first.astype(np.float32); n = cam['size']
        self.back = self.edge(im); ys, xs = np.mgrid[:n, :n]
        W = rays(cam, n); C = -cam['R'].T@cam['T']; self.C = C
        t = (par['table']-C[2])/np.minimum(W[..., 2], -1e-6); table = (W[..., 2] < 0) & (C[1]+t*W[..., 1] < self.back)
        hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV); tape = (hsv[..., 1] > 110) & (hsv[..., 0] > 88) & (hsv[..., 0] < 118) & (hsv[..., 2] > 90)
        tape = cv2.dilate(tape.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        paper = np.zeros((n, n), np.uint8)                                      # the light sheet framed by tape
        cs, _ = cv2.findContours(cv2.morphologyEx(tape.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for q in cs:
            if cv2.contourArea(q) > 40: cv2.drawContours(paper, [q], -1, 1, -1)
        rob = raster(cam, n, robot_mesh(par, pose0))[0] > 0; rob = cv2.dilate(rob.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        blk = cv2.dilate((near > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        paper |= (im.max(2) > 100).astype(np.uint8)
        keep = (tape | (paper > 0) & ~rob) & table & ~blk
        # smooth colour model of each surface, fitted robustly to what is free
        bri = im.max(2); B = np.stack([np.ones((n, n)), xs/n, ys/n, xs*ys/n**2, (xs/n)**2, (ys/n)**2], -1); plate = im.copy()
        for reg, order in ((table, 6), (~table, 6)):
            u = reg & ~rob & ~blk & ~keep & (bri < 90); 
            for it in range(6):
                co = np.linalg.lstsq(B[u][:, :order], im[u], rcond=None)[0]; fit = B[..., :order]@co; u = u & (im.mean(2) < fit.mean(2)+4)
            fit = np.clip(fit, 8, 80)
            if reg is table: bad = reg & ~keep; plate[bad] = fit[bad]
            else:
                bad = reg & (rob | (bri > 100)); hole = bad.astype(np.uint8)
                src = im-fit; roll = np.roll(src, -75, 1); rb = np.roll(bad, -75, 1); roll[rb] = 0
                a = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 2)[..., None]; a[bad] = 1
                p2 = fit+np.clip(roll, -12, 12); plate = np.where(reg[..., None], plate*(1-a)+p2*a, plate)
        rng = np.random.default_rng(0)
        self.plate = np.clip(plate, 0, 255).astype(np.float32); self.noise = rng.normal(0, .6, (n, n, 1))
        self.fitmean = np.array([28, 32, 30.])
    def edge(self, im):
        """y of the back edge of the table (the curtain starts there), from the darkness step in the right half"""
        g = cv2.GaussianBlur(im.mean(2), (0, 0), 2)[:, 120:215].mean(1); r = 90+int(np.argmin(np.diff(g)[90:120])); self.row = r
        C = -self.cam['R'].T@self.cam['T']; d = self.cam['R'].T@np.array([(168-112)/self.cam['f'], (r-112)/self.cam['f'], 1.])
        return C[1]+d[1]*(self.par['table']-C[2])/d[2]
    def background(self, cam, size):
        """table plane + curtain plane, textured with the plate; exact copy of the plate for the recorded camera"""
        C = -cam['R'].T@cam['T']; W = rays(cam, size); z = self.par['table']
        with np.errstate(divide='ignore', invalid='ignore'):
            t1 = np.where(W[..., 2] < -1e-6, (z-C[2])/W[..., 2], 1e9); t2 = np.where(W[..., 1] > 1e-6, (self.back-C[1])/W[..., 1], 1e9)
        tab = t1 < t2; t = np.minimum(np.minimum(t1, t2), 1e3); X = C+W*t[..., None]
        if cam is self.cam: im = cv2.resize(self.plate, (size, size), interpolation=cv2.INTER_CUBIC)
        else:
            Y = X@self.cam['R'].T+self.cam['T']; p = self.cam['c']+self.cam['f']*Y[..., :2]/np.maximum(Y[..., 2:], .1)
            im = cv2.remap(self.plate, p[..., 0].astype(np.float32), p[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            # outside the recorded picture the surfaces continue in their plain colour
            out = np.maximum(np.maximum(-p, p-223).max(-1), 0); a = np.clip(out/30, 0, 1)[..., None]; a = a*a*(3-2*a)
            plain = np.where(tab[..., None], np.median(self.plate[self.row+15:, 150:].reshape(-1, 3), 0), np.median(self.plate[:self.row-15, 100:].reshape(-1, 3), 0))
            im = im*(1-a)+plain*a
        return im, X, tab
    def frame(self, cam, pose, ss=2, bg=None):
        n = cam['size']; S = n*ss; im, X, tab = bg; im = im.copy(); par = self.par; z = par['table']
        rob = robot_mesh(par, pose); blk = block_mesh(par, pose)
        H, b = occluders(par, pose)
        sh = np.zeros((S, S)); s4 = shadow(X[::4, ::4]+(0, 0, .001), H+[b]); sh = cv2.GaussianBlur(cv2.resize(s4, (S, S)), (0, 0), 2*ss)
        im *= (1-.42*sh*tab)[..., None]
        # glossy table: mirrored scene, blurred with distance to the table
        mir = lambda g: [((A*(1, 1, -1)+(0, 0, 2*z), N*(1, 1, -1)), m) for (A, N), m in g]
        for g, k, sg in ((mir(rob), .20, 7), (mir(blk), .33, 1.6)):
            ids, D, N, W = raster(cam, n, g); q = ids > 0
            if not q.any(): continue
            c = shade(cam, ids, N*(1, 1, -1), W*(1, 1, -1)+(0, 0, 2*z), par, pose); h = np.clip(z-W[..., 2], 0, 9)
            fade = np.exp(-h/(.33 if sg < 5 else 1.5)); a = (q*fade).astype(np.float32); 
            c = cv2.GaussianBlur(c*a[..., None], (0, 0), sigmaX=sg*.6, sigmaY=sg)
            im += k*cv2.resize(c, (S, S))*tab[..., None]
        ids, D, N, W = raster(cam, S, rob+blk); q = ids > 0
        im[q] = shade(cam, ids, N, W, par, pose)[q]
        im = np.clip(im, 0, 255).reshape(n, ss, n, ss, 3).mean((1, 3)); im = cv2.GaussianBlur(im, (0, 0), .45)+self.noise
        return np.clip(im, 0, 255).astype(np.uint8)

def novel_camera(cam):
    """from the right-hand side and higher: clearly different from the recorded view"""
    at = np.array([3.7, -1.7, 1.0]); az = np.deg2rad(48); el = np.deg2rad(33); r = 12.5
    C = at+r*np.array([np.sin(az)*np.cos(el), -np.cos(az)*np.cos(el), np.sin(el)]); f = at-C; f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1.]); x /= np.linalg.norm(x); R = np.stack([x, np.cross(f, x), f])
    return dict(f=430., R=R, T=-R@C, c=cam['c'], size=cam['size'])
