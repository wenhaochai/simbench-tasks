"""python sim.py IN OUT [--render]  -- peas scooped from a box into a tray, discrete-element simulation. See NOTES.md."""
import sys, os
os.environ.setdefault('OMP_NUM_THREADS','1')
import ctypes, subprocess, tempfile
import numpy as np, cv2
cv2.setNumThreads(1)
from scipy.spatial.transform import Rotation as Ro
from scipy.interpolate import CubicSpline
import scene

PAR = dict(d=.0085, spread=.10, rho=1300., dt=3.57e-4, k=180., mu_pp=.8, mu_w=.4, mu_s=.25, mur=1., murw=.4, zeta=.35, drag=.05, skin=.0035, vs=.003, tw=.1,
           mu_set=0., H=-1., dh=.004, draw=.85, edge=2, close=7, seed=0)

def load_engine():
    flags = open('/proc/cpuinfo').read() if os.path.exists('/proc/cpuinfo') else ''
    names = (['engine_avx2.so'] if ' avx2 ' in flags and ' fma ' in flags else []) + ['engine.so']
    for n in names:
        try: return ctypes.CDLL(os.path.join(scene.HERE, n))
        except OSError: pass
    so = os.path.join(tempfile.mkdtemp(), 'engine.so')
    subprocess.check_call(['gcc','-O3','-ffast-math','-shared','-fPIC',os.path.join(scene.HERE,'engine.c'),'-o',so,'-lm'])
    return ctypes.CDLL(so)
E = load_engine(); E.dem_new.restype = ctypes.c_void_p; E.dem_awake.restype = E.dem_rebuilds.restype = ctypes.c_long
_d = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
_i = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
_f = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
A = lambda a: np.ascontiguousarray(a, dtype=np.float64)

class Dem:
    def __init__(s, x, r, tris, surf, mov, p):
        x, r, tris = A(x), A(r), A(tris); surf = np.array(surf,np.int32); mov = np.array(mov,np.int32)
        par = A([p[k] for k in ('dt','k','mu_pp','mu_w','mu_s','mur','murw','zeta','drag','skin','vs','tw')])
        s.n = len(r); s.dt = p['dt']
        s.h = ctypes.c_void_p(E.dem_new(s.n,_d(x),_d(r),ctypes.c_double(p['rho']),len(tris),_d(tris),_i(surf),_i(mov),_d(par)))
    def step(s, T, pos, quat, vel, om):
        """advance by T seconds; the scoop starts at pose (pos, quat wxyz) and moves with vel, om"""
        n = max(1, round(T/s.dt)); E.dem_step(s.h, n, _d(A(pos)), _d(A(quat)), _d(A(vel)), _d(A(om)))
    def get(s):
        x = np.zeros((s.n,3)); v = np.zeros((s.n,3)); E.dem_get(s.h,_d(x),_d(v)); return x, v
    def free(s): E.dem_free(s.h)

def raster(cam, W, H, tris, X, r):
    z = np.zeros((H,W),np.float32); i = np.zeros((H,W),np.int32); n = np.zeros((H,W,3),np.float32)
    E.raster(W,H,_d(A(cam)),len(tris),_d(A(tris)),len(X),_d(A(X)),_d(A(r)),_f(z),_i(i),_f(n)); return z, i, n

wxyz = lambda R: Ro.from_matrix(R).as_quat()[[3,0,1,2]]

def simulate(t, joints, pose, H, p):
    """Peas are dropped into the box, levelled at the height seen in the first frame, then the recorded motion moves the scoop. Returns x (frames,n,3), r, mass."""
    hx, hR, _ = scene.fk(joints)
    bt, bs = scene.box_tris(); tt, ts = scene.tray_tris(pose); gt, gs = scene.table_tris(); st = scene.scoop_tris()
    tris = np.concatenate([st,bt,tt,gt]); surf = [1000,1001,1002,1003]+bs+ts+gs; mov = [1]*4+[0]*(len(tris)-4)
    b = scene.BOX; rng = np.random.default_rng(p['seed']); d = p['d']; c,s = np.cos(b['yaw']),np.sin(b['yaw'])
    a = d*1.12; L = []                                   # loose jittered lattice, a bit higher than the final level
    for iz in range(int(1.9*(.045+max(H,0)+p['dh']-b['zf'])/a)):
        z = b['zf']+a*(iz+.6); f = (z-b['zf'])/(b['zr']-b['zf']); l = b['fl']+(b['l']-b['fl'])*f-1.1*d; w = b['fw']+(b['w']-b['fw'])*f-1.1*d
        g = np.stack(np.meshgrid(np.linspace(-l/2,l/2,int(l/a)+1),np.linspace(-w/2,w/2,int(w/a)+1),indexing='ij'),-1).reshape(-1,2)
        L.append(np.c_[g,np.full(len(g),z)])
    X = np.concatenate(L); X = X+rng.uniform(-.05,.05,X.shape)*d
    X = np.c_[b['cx']+c*X[:,0]-s*X[:,1], b['cy']+s*X[:,0]+c*X[:,1], X[:,2]]
    r = d/2*(1+p['spread']*rng.uniform(-1,1,len(X)))
    q0 = wxyz(hR[0]); zero = np.zeros(3); up = hx[0]+[0,0,.0]
    ps = dict(p, mu_pp=p['mu_set'], mu_w=p['mu_set'], mur=0., murw=0.)   # settle with little friction = a dense bed, as after shaking
    f = 3.; bb = dict(b, zr=b['zf']+f*(b['zr']-b['zf']), l=b['fl']+f*(b['l']-b['fl']), w=b['fw']+f*(b['w']-b['fw'])); t0,s0 = scene.box_tris(bb)   # taller walls while filling
    D = Dem(X,r,t0,s0,[0]*len(t0),ps); D.step(.8,up,q0,zero,zero); x,_ = D.get(); D.free()
    keep = x[:,2]+r < scene.level(x[:,0],x[:,1],H)+p['dh']; x, r = x[keep], r[keep]
    D = Dem(x,r,tris,surf,mov,p); D.step(.3,up,q0,zero,zero)
    out = np.zeros((len(t),len(r),3),np.float32); out[0] = D.get()[0]
    # the recorded joints (10 Hz) are joined by a smooth curve and followed in steps of 10 ms
    m = 10; f = np.arange((len(t)-1)*m+1)/m; hx, hR, _ = scene.fk(CubicSpline(np.arange(len(t)),joints)(f))
    for i in range(1,len(t)):
        n = max(1,round((t[i]-t[i-1])/m/p['dt'])); Tn = n*p['dt']
        for j in range((i-1)*m,i*m):
            om = Ro.from_matrix(hR[j+1]@hR[j].T).as_rotvec()/Tn
            D.step(Tn,hx[j],wxyz(hR[j]),(hx[j+1]-hx[j])/Tn,om)
        out[i] = D.get()[0]
    D.free()
    return out, r, p['rho']*4/3*np.pi*r**3

def tray_mass(x, m, pose):
    c,s = np.cos(pose[2]),np.sin(pose[2]); q = (x[...,:2]-pose[:2])@np.array([[c,-s],[s,c]]); T = scene.TRAY
    # in the tray: inside its outline, below the rim (peas in the scoop above it do not press on the scale)
    return (((np.abs(q[...,0])<T['l']/2)&(np.abs(q[...,1])<T['w']/2)&(x[...,2]<T['zr'])&(x[...,2]>T['zf']))*m).sum(-1)*1e3

def masks(out, r, joints, pose, region, p):
    hx, hR, _ = scene.fk(joints); st = scene.scoop_tris(); cam = scene.cam_vec()
    stat = np.concatenate([scene.box_tris()[0],scene.tray_tris(pose)[0]]); M = np.zeros((len(out),480,640),bool)
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(p['close']),)*2); O = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    for i in range(len(out)):
        _,idm,_ = raster(cam,640,480,np.concatenate([hx[i]+st@hR[i].T,stat]),out[i],r*p['draw'])
        m = (idm<=-2).astype(np.uint8)
        if p['edge']: m[cv2.dilate(((idm>=0)&(idm<4)).astype(np.uint8),np.ones((2*int(p['edge'])+1,)*2,np.uint8))>0] = 0   # blurred rim of the scoop
        m = cv2.morphologyEx(cv2.morphologyEx(m,cv2.MORPH_CLOSE,K),cv2.MORPH_OPEN,O)
        M[i] = (m>0)&region
    return M

def run(IN, p=PAR):
    rb = np.load(os.path.join(IN,'robot.npz')); t, q = rb['t'], rb['joints']
    region = cv2.imread(os.path.join(IN,'region.png'),0)>0; pose = scene.tray_pose(region)
    H = p['H'] if p['H'] >= 0 else scene.fit_level(cv2.imread(os.path.join(IN,'first.png')),cv2.imread(os.path.join(IN,'mask_peas.png'),0)>0,q[0])[0]
    if p['H'] < 0: H = .5*H+.5*.018                        # shrunk towards the mean of the dev videos: the shadow fit is noisy
    out, r, m = simulate(t,q,pose,H,p)
    return dict(t=t,q=q,region=region,pose=pose,x=out,r=r,m=m,g=tray_mass(out,m,pose))

if __name__ == '__main__':
    IN, OUT = sys.argv[1:3]; os.makedirs(OUT,exist_ok=True)
    S = run(IN); M = masks(S['x'],S['r'],S['q'],S['pose'],S['region'],PAR)
    np.savez_compressed(os.path.join(OUT,'masks.npz'),peas=M); np.savez(os.path.join(OUT,'scale.npz'),grams=S['g'])
    if '--render' in sys.argv:
        import render; render.render(IN,OUT,S)
