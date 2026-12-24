"""python sim.py IN OUT [--render] : towel folding by two YAM arms.  See NOTES.md."""
import os, sys, json, ctypes, time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('OMP_NUM_THREADS','1')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.dont_write_bytecode = True
import numpy as np, cv2
import robot
cv2.setNumThreads(1)
W, H = 640, 480

# camera and arm placement (fitted once on the dev videos; the camera and the arms never move between videos)
CAL = dict(f=405.6492, rvec=[1.8941,-1.9047,.5910], C=[-.0155,-.2751,.5302], c=[334.5807,229.3002], k1=.0831, baseR=[-.0127,-.5762,.0159])
# physical parameters (SI); fitted on the dev videos where marked *
PRM = dict(nx=60, ny=44, nsub=240, g=9.81, rho=.30, rc=.0016, k_stretch=1500., k_shear=250., bend=6e-5, drag=1.2, damp=1.0,
           mu_table=.45, mu_robot=1.0, mu_self=.5, d_self=.0032, k_pad=30000., k_table=4000., sleep=2e-4, iters=1, clear=.0003, press=.0014, fmax=20., cit=8, give=.04, pad_th=.011, wave=.0012,
           open=.052, closed=0., tip_dx=.003, tip_dz=.003, tip_hw=.004)

def engine():
    try: L = ctypes.CDLL(os.path.join(HERE,'engine.so'))
    except OSError:   # other kind of computer: compile again
        import tempfile, subprocess; so = os.path.join(tempfile.mkdtemp(),'engine.so'); subprocess.run(['gcc','-O3','-fPIC','-shared','-fno-math-errno','-o',so,os.path.join(HERE,'engine.c'),'-lm'], check=True); L = ctypes.CDLL(so)
    d = ctypes.POINTER(ctypes.c_double); i = ctypes.POINTER(ctypes.c_int); f = ctypes.POINTER(ctypes.c_float)
    L.cloth_run.argtypes = [ctypes.c_int]*2+[d]*3+[ctypes.c_int]*3+[ctypes.c_double,ctypes.c_int,d,i,ctypes.c_int,i,i,d,d,d,d,d]
    L.raster.argtypes = [ctypes.c_int]*2+[f,ctypes.c_int,i,ctypes.c_int,f,i,f]; L.raster.restype = None; L.resolve.argtypes = [ctypes.c_int]*2+[i,i,f,f,f,f]+[ctypes.c_int]*2+[f,f]; L.resolve.restype = None
    return L
_p = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))
D, I, F = ctypes.c_double, ctypes.c_int, ctypes.c_float

class Camera:
    def __init__(s, cal=None, R=None, C=None, f=None, c=None, k1=0., size=(W,H)):
        if cal is not None: R = cv2.Rodrigues(np.array(cal['rvec'],float))[0]; C = cal['C']; f = cal['f']; c = cal['c']; k1 = cal['k1']
        s.R, s.C, s.f, s.c, s.k1, s.size = np.asarray(R,float), np.asarray(C,float), f, np.asarray(c,float), k1, size
    def project(s, X):
        """pixels and inverse depth (0 behind the camera)"""
        Y = (X-s.C)@s.R.T; z = Y[...,2]; ok = z > .03; iz = np.where(ok, 1/np.where(ok,z,1), 0.); q = Y[...,:2]*iz[...,None]
        r2 = np.minimum((q**2).sum(-1,keepdims=True), 2.5); q = q*(1+s.k1*r2)*s.f + s.c
        return np.concatenate([q, iz[...,None]], -1).astype(np.float32)
    def rays(s, uv):
        p = (np.asarray(uv,float)-s.c)/s.f; q = p.copy()
        for _ in range(8): q = p/(1+s.k1*(q**2).sum(-1,keepdims=True))
        return np.concatenate([q, np.ones(q.shape[:-1]+(1,))], -1)@s.R
    def unproject(s, uv, z):
        d = s.rays(uv); return s.C + d*((z-s.C[2])/d[...,2])[...,None]

def find_corners(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cs, key=cv2.contourArea)[:,0].astype(float)
    h = cv2.convexHull(c.astype(np.float32))
    for e in np.arange(4, 80, 1.):
        r = cv2.approxPolyDP(h, float(e), True)[:,0]
        if len(r) <= 4: break
    if len(r) != 4: r = cv2.boxPoints(cv2.minAreaRect(c.astype(np.float32)))
    r = r.astype(float); ln = []
    for i in range(4):
        a, b = r[i], r[(i+1)%4]; l = np.linalg.norm(b-a); d = (b-a)/l; n = np.array([-d[1],d[0]]); s = (c-a)@d/l
        q = c[(abs((c-a)@n) < 7)&(s > .08)&(s < .92)]
        if len(q) < 10: ln.append((a,d)); continue
        vx, vy, x0, y0 = np.asarray(cv2.fitLine(q.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01)).ravel()[:4]; ln.append((np.array([x0,y0]), np.array([vx,vy])))
    out = []
    for i in range(4):
        (p,d), (q,e) = ln[i-1], ln[i]; t = np.linalg.solve(np.stack([d,-e],1), q-p); out.append(p+t[0]*d)
    out = np.array(out); out = np.roll(out, -int(np.argmin(out.sum(1))), 0)
    if out[1,1]-out[0,1] > out[3,1]-out[0,1]: out = out[[0,3,2,1]]
    return out, c   # TL, TR, BR, BL

def initial_cloth(m, cam, p):
    """flat sheet whose outline is the towel mask of the first frame, on the table plane"""
    k, c = find_corners(m); z = 2*p['rc']; K = cam.unproject(k, z)[:,:2]; Cw = cam.unproject(c, z)[:,:2]
    def side(a, b, n):
        u = np.linspace(0,1,n); l = np.linalg.norm(b-a); d = (b-a)/l; nn = np.array([-d[1],d[0]]); s = (Cw-a)@d/l; o = (Cw-a)@nn
        q = (abs(o) < .014)&(s > .01)&(s < .99)
        dev = np.zeros(n)
        if q.sum() > 20:   # smooth offset of the outline from the straight side
            B = np.stack([np.sin(np.pi*k*s[q]) for k in range(1,7)], 1); cf = np.linalg.solve(B.T@B+.02*q.sum()*np.eye(6), B.T@o[q]); dev = np.clip(np.stack([np.sin(np.pi*k*u) for k in range(1,7)],1)@cf, -.012, .012)
        return a + u[:,None]*(b-a) + dev[:,None]*nn
    nx, ny = p['nx'], p['ny']; T = side(K[0],K[1],nx); Bm = side(K[3],K[2],nx); L = side(K[0],K[3],ny); R = side(K[1],K[2],ny)
    u = np.linspace(0,1,nx)[None,:,None]; v = np.linspace(0,1,ny)[:,None,None]
    X = (1-v)*T[None]+v*Bm[None]+(1-u)*L[:,None]+u*R[:,None]-((1-u)*(1-v)*K[0]+u*(1-v)*K[1]+u*v*K[2]+(1-u)*v*K[3])
    # a real towel is not perfectly flat: waves of about a millimetre (fixed seed)
    rng = np.random.default_rng(int(p.get('seed',5))); z = np.zeros((ny,nx))
    for _ in range(24):
        a = rng.uniform(0,2*np.pi); q = 2*np.pi/rng.uniform(.03,.09); z += np.sin(q*(X[...,0]*np.cos(a)+X[...,1]*np.sin(a))+rng.uniform(0,2*np.pi))
    z = p['wave']*np.clip(z/np.abs(z).max()+.2,0,None)
    return np.concatenate([X, p['rc']+z[...,None]], -1).reshape(-1,3), k

def grid_tris(nx, ny):
    i, j = np.meshgrid(np.arange(nx-1), np.arange(ny-1)); a = (j*nx+i).ravel(); s = ((i+j)%2 == 0).ravel()
    t1 = np.where(s[:,None], np.stack([a,a+1,a+nx+1],1), np.stack([a,a+1,a+nx],1)); t2 = np.where(s[:,None], np.stack([a,a+nx+1,a+nx],1), np.stack([a+1,a+nx+1,a+nx],1))
    return np.concatenate([t1,t2]).astype(np.int32)

def simulate(L, X0, rb, p, sub=10):
    mot = robot.resample(rb, sub); poses = robot.body_poses(CAL, mot, p['open'], p['closed']); n = len(rb['t'])
    S = robot.collision_shapes(p); g = np.zeros((len(S),15)); bi = np.array([s[0] for s in S],np.int32); npv = np.array([len(s[1]) for s in S],np.int32)
    for q, s in enumerate(S): g[q,:2*len(s[1])] = np.array(s[1]).ravel(); g[q,12:] = s[2:]
    N = len(X0); out = np.zeros((n,N,3)); st = np.zeros(4); lift = np.zeros((n,poses.shape[1],4)); force = np.zeros((n,poses.shape[1],2)); X0 = np.ascontiguousarray(X0,float); poses = np.ascontiguousarray(poses,float)
    dt = float(np.median(np.diff(rb['t']))) if n > 1 else .1
    for q in ({}, dict(mu_self=.4,bend=3e-4)):   # the second set is used only after a numerical failure (cloth flies apart or collapses into a heap)
        out[:] = 0
        z = dict(p, **q); prm = np.array([z[k] for k in ('g','rho','rc','k_stretch','k_shear','bend','drag','damp','mu_table','mu_robot','mu_self','d_self','k_pad','k_table','sleep','iters','clear','cit','press','fmax','give')],float)
        r = L.cloth_run(p['nx'],p['ny'],_p(X0,D),_p(X0,D),_p(prm,D),n,z['nsub'],sub,dt,poses.shape[1],_p(poses,D),_p(robot.FING,I),len(S),_p(bi,I),_p(npv,I),_p(g,D),_p(out,D),_p(lift,D),_p(force,D),_p(st,D))
        if r == 0 and np.isfinite(out).all() and abs(out).max() < 3.: break
        print('numerical failure', r, 'with', q, flush=True)
    if r != 0:   # still a failure: the last good state stays
        k = max(1, int((np.abs(out).max((1,2)) > 0).sum())); out[k:] = out[k-1]
    pf = poses[::sub].copy(); pf[...,11] += lift[...,0]; pf[...,9:11] += lift[...,2:]; pf[...,9:] += pf[...,[1,4,7]]*(lift[...,1]*np.where(robot.FING==1,1,-1))[...,None]   # bodies as simulated, with the bending of the pressed fingers
    simulate.force = force   # normal force (N) and number of contact points per body, for checks
    return out, pf, st

def raster(L, pv, tri, id0, zb, ib, bc=None):
    L.raster(zb.shape[1], zb.shape[0], _p(pv,F), len(tri), _p(tri,I), id0, _p(zb,F), _p(ib,I), _p(bc,F) if bc is not None else None)

def prism_mesh(s):
    """triangles of a collision prism (for occlusion)"""
    P = np.array(s[1]); r = s[4]; c = P.mean(0); d = P-c; P = c+d*(1+r/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-6)); n = len(P)
    V = np.array([[a,s[2]-r,b] for a,b in P]+[[a,s[3]+r,b] for a,b in P]); T = []
    for i in range(1,n-1): T += [(0,i,i+1),(n,n+i,n+i+1)]
    for i in range(n): j = (i+1)%n; T += [(i,j,n+j),(i,n+j,n+i)]
    return V, np.array(T,np.int32)

def masks(L, cam, cloth, tri, poses, meshes):
    n = len(cloth); out = np.zeros((n,H,W),bool); nt = len(tri)
    for f in range(n):
        zb = np.zeros((H,W),np.float32); ib = np.full((H,W),-1,np.int32); raster(L, cam.project(cloth[f]), tri, 0, zb, ib)
        for b, V, T in meshes:
            q = poses[f,b]; raster(L, cam.project(V@q[:9].reshape(3,3).T+q[9:]), T, nt, zb, ib)
        out[f] = (ib >= 0)&(ib < nt)
    return out

def load(I_):
    r = np.load(os.path.join(I_,'robot.npz')); rb = {k: np.asarray(r[k],float) for k in r.files}
    m = cv2.imread(os.path.join(I_,'mask_towel.png'),0) > 127; im = cv2.imread(os.path.join(I_,'first.png')); return rb, m, im

def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; IN, OUT = a[0], a[1]; os.makedirs(OUT, exist_ok=True); t0 = time.time(); import render
    rb, m, im = load(IN); L = engine(); cam = Camera(CAL); X0, k = initial_cloth(m, cam, PRM); tri = grid_tris(PRM['nx'],PRM['ny'])
    cloth, poses, st = simulate(L, X0, rb, PRM); n = len(cloth); print('simulated %.1f s, substeps %d, asleep %d' % (time.time()-t0, st[0], st[1]), flush=True)
    S = render.Scene(L, cam, im, m, cloth[0], tri, poses[0]); M = np.stack([S.visible(cloth[f], poses[f]) for f in range(n)])
    np.savez_compressed(os.path.join(OUT,'masks.npz'), towel=M); print('masks %.1f s' % (time.time()-t0), flush=True)
    if '--render' in sys.argv:   # draws the same run; a slow computer gets every 2nd (3rd ...) picture
        S.novel_setup(Camera(**render.NOVEL)); wr = [render.Writer(os.path.join(OUT,q)) for q in ('camera.mp4','novel.mp4')]; step, t1, last = 1, time.time(), None
        for f in range(n):
            if last is None or f-last >= step: S.prepare(cloth[f], poses[f]); V = (S.camera_view(), S.novel_view()); last = f
            for w, v in zip(wr, V): w.add(v)
            if f % 10 == 9: step = max(1, int(np.ceil((time.time()-t1)/(f+1)*step*(n-f-1)/max(1., 480-(time.time()-t0)))))
        for w in wr: w.close()
        print('videos %.1f s' % (time.time()-t0), flush=True)

if __name__ == '__main__': main()
