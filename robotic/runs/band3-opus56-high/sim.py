"""python sim.py IN OUT [--render]   Simulates the elastic band pulled by the SO-101 arm (see NOTES.md)."""
import sys,os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);sys.dont_write_bytecode=True
import ctypes,json,numpy as np,cv2
import scene,start,robot_shape
cv2.setNumThreads(1)

def load_lib():
    """the C engine (band.c, raster.c): prebuilt for AVX2, prebuilt for any x86-64, else compiled now"""
    import shutil,subprocess,tempfile
    try: avx='avx2' in open('/proc/cpuinfo').read()
    except OSError: avx=False
    for so in (['libband.so'] if avx else [])+['libband_generic.so']:
        so=os.path.join(HERE,so)
        try: return ctypes.CDLL(so)
        except OSError: pass
        try: return ctypes.CDLL(shutil.copy(so,tempfile.mkdtemp()))   # e.g. folder mounted noexec
        except OSError: pass
    t=os.path.join(tempfile.mkdtemp(),'libband.so')
    subprocess.check_call(['gcc','-O3','-ffast-math','-fno-finite-math-only','-fPIC','-shared','-Wno-psabi','-o',t,os.path.join(HERE,'band.c'),os.path.join(HERE,'raster.c'),'-lm']);return ctypes.CDLL(t)
LIB=load_lib()
def _p(a,t=ctypes.c_double): return a.ctypes.data_as(ctypes.POINTER(t))

PAR={"N": 80, "R": 5, "width": 0.0165, "length": 0.375, "thick": 0.0007, "h": 0.0002, "g": 9.81, "drag": 1.5, "mass": 0.002447, "EA": 1.914, "Ewidth": 300.0, "Eshear": 344.3, "bend": 8.89e-05, "visc": 2.231, "self": 0.0, "bdamp": 3.08e-05, "rest": 0.1717, "bw": 2.042, "bt": 6.902, "mx": 0.2981, "tau": 47.67, "ky": 15.69, "mu_jaw": 1.685, "mu_body": 0.1754, "mu_pillar": 0.4407, "mu_table": 0.2, "mu_wall": 0.4}

def smooth_motion(rob,C,dtp,tend):
    """recorded joints (10 Hz) -> fine time grid, monotone cubic; the recording runs C.dt after the picture"""
    from scipy.interpolate import PchipInterpolator
    t=rob['t'].astype(float);q=np.c_[rob['joints'],rob['gripper']].astype(float);tt=np.arange(0,tend+dtp*2,dtp)
    if len(t)<2: return tt,np.repeat(q[:1],len(tt),0)
    return tt,PchipInterpolator(t,q,axis=0)(np.clip(tt+C.dt,t[0],t[-1]))

def colliders(C,P):
    """list of (type, link or None, 4x4 collider->link, mu, levels)"""
    L=[];mm=1e-3
    def lv(rows):
        a=np.zeros((12,5))
        for i,r in enumerate(rows): a[i,:len(r)]=r
        return a
    L.append((0,None,None,P['mu_table'],1,lv([(0,0,1,C.zt)])));L.append((0,None,None,P['mu_wall'],1,lv([(-1,0,0,-C.xw)])))
    for y,z in C.pil: L.append((1,None,None,P['mu_pillar'],2,lv([(C.xw-C.plen,y,z),(C.rs,C.rc,C.capt)])))
    G,J=4,5;I=np.eye(4);JR=robot_shape.jaw_ref_frame()
    fing=lambda V:lv([np.array(r)*mm for r in V]);bx=lambda x0,x1,y0,y1,z0,z1:lv([np.array([x0,x1,y0,y1,z0])*mm,(z1*mm,)])
    L.append((3,G,I,P['mu_jaw'],len(robot_shape.FIX_LEVELS),fing(robot_shape.FIX_LEVELS)))
    L.append((3,J,JR,P['mu_jaw'],len(robot_shape.MOV_LEVELS),fing(robot_shape.MOV_LEVELS)))
    for b in robot_shape.BODY_BOXES: L.append((2,G,I,P['mu_body'],2,bx(*b)))
    for b in robot_shape.TRAY_BOXES: L.append((2,G,robot_shape.tray_frame(),P['mu_body'],2,bx(*b)))
    for b in robot_shape.JAW_BOXES: L.append((2,J,JR,P['mu_body'],2,bx(*b)))
    return L

def simulate(C,rob,X0,P,tf=None,dtp=2e-3):
    """X0 (N*R,3) board coordinates. Returns node positions per frame."""
    t=rob['t'].astype(float);tf=t if tf is None else tf;tt,q=smooth_motion(rob,C,dtp,t[-1]);A=C.fk(q[:,:5],q[:,5]);B=np.eye(4);B[:3,:3]=C.Rb.T
    L=colliders(C,P);n=len(L);poses=np.zeros((n,len(tt),12))
    for i,(ty,link,T,mu,nl,lv) in enumerate(L):
        if link is not None: poses[i]=(B@A[:,link]@T)[:,:3].reshape(-1,12)
    ct=np.array([l[0] for l in L],np.int32);cn=np.array([l[4] for l in L],np.int32);cl=np.stack([l[5] for l in L]).astype(float).ravel();cm=np.array([l[3] for l in L],float)
    N,R=P['N'],P['R'];l0=P['length']/N;w0=P['width']/(R-1);nn=N*R
    par=np.array([P['h'],P['g'],P['drag'],P['mass']/nn,P['EA']/(R-1)/l0,P['Ewidth'],P['Eshear'],P['bend'],P['thick'],P['visc'],P['self'],P['bdamp'],P['rest'],P['bw'],P['bt'],P['mx'],P['tau'],P['ky']],float)
    out=np.zeros((len(tf),nn,3));st=np.zeros(4);X0=np.ascontiguousarray(X0,float);Xr=np.ascontiguousarray(P.get('xrest',X0),float)
    LIB.band_sim.argtypes=None
    k=LIB.band_sim(N,R,_p(X0),_p(Xr),_p(par),n,_p(ct,ctypes.c_int32),_p(cn,ctypes.c_int32),_p(cl),_p(cm),len(tt),ctypes.c_double(dtp),_p(poses),len(tf),_p(np.ascontiguousarray(tf,float)),ctypes.c_double(float(P.get('t0',t[0]))),_p(out),_p(st))
    if k<len(tf): print('simulation stopped early',k)
    return out

def raster(V,T,W,H):
    zb=np.full((H,W),1e9,np.float32);ib=np.full((H,W),-1,np.int32);bb=np.zeros((H,W,3),np.float32);V=np.ascontiguousarray(V,float);T=np.ascontiguousarray(T,np.int32)
    LIB.raster(len(T),_p(V),_p(T,ctypes.c_int32),W,H,_p(zb,ctypes.c_float),_p(ib,ctypes.c_int32),_p(bb,ctypes.c_float));return zb,ib,bb

class Geometry:
    """triangles of robot (posed), pillars, band"""
    def __init__(s,C,P):
        s.C=C;s.P=P;s.parts=robot_shape.parts();s.rV=[np.asarray(p[2])*1e-3 for p in s.parts];o=0;T=[];pid=[]
        for i,p in enumerate(s.parts): T.append(p[3]+o);o+=len(p[2]);pid+=[i]*len(p[3])
        s.rT=np.vstack(T);s.rid=np.array(pid)
        PV,PT,o=[],[],0
        for y,z in C.pil:
            for (v,t) in robot_shape.pillar(C.xw-C.plen,C.xw,C.capt,C.rs,C.rc,y,z): PV.append(v);PT.append(t+o);o+=len(v)
        s.pV=C.board(np.vstack(PV));s.pT=np.vstack(PT)
        N,R=P['N'],P['R'];i=np.arange(N)[:,None];r=np.arange(R-1)[None];a=i*R+r;b=((i+1)%N)*R+r;s.bT=np.stack([np.stack([a,b,b+1],-1),np.stack([a,b+1,a+1],-1)],2).reshape(-1,3)
    def robot(s,A):
        """A (6,4,4) link poses -> world vertices (link -1 = base)"""
        return np.vstack([v if p[0]<0 else v@A[p[0]][:3,:3].T+A[p[0]][:3,3] for v,p in zip(s.rV,s.parts)])
    def band_solid(s,X):
        """strip with its thickness: outer and inner sheet plus rims (board coordinates in, world out)"""
        N,R=s.P['N'],s.P['R'];G=X.reshape(N,R,3);t=np.roll(G,-1,0)-np.roll(G,1,0);w=np.empty_like(G);w[:,1:-1]=G[:,2:]-G[:,:-2];w[:,0]=G[:,1]-G[:,0];w[:,-1]=G[:,-1]-G[:,-2]
        n=np.cross(t,w);n/=np.linalg.norm(n,axis=2,keepdims=True)+1e-12;h=s.P['thick']
        V=np.concatenate([(G+n*h).reshape(-1,3),(G-n*h).reshape(-1,3)]);nn=N*R;T=[s.bT,s.bT[:,::-1]+nn]
        i=np.arange(N);j=(i+1)%N
        for r in (0,R-1):
            a,b=i*R+r,j*R+r;T+=[np.stack([a,b,b+nn],1),np.stack([a,b+nn,a+nn],1)]
        return s.C.board(V),np.vstack(T),n.reshape(-1,3)

def masks(C,G,X,A,W=640,H=480,ss=2):
    """visible part of the band in every frame"""
    out=np.zeros((len(X),H,W),bool);PV=C.project(G.pV)
    for f in range(len(X)):
        bV,bT,_=G.band_solid(X[f]);V=np.vstack([C.project(bV),PV,C.project(G.robot(A[f]))]);T=np.vstack([bT,G.pT+len(bV),G.rT+len(bV)+len(PV)])
        V[:,:2]=V[:,:2]*ss+(ss-1)/2;zb,ib,_=raster(V,T,W*ss,H*ss);m=((ib>=0)&(ib<len(bT))).astype(np.float32)
        out[f]=m.reshape(H,ss,W,ss).mean((1,3))>=.5
    return out

def robot_pixels(C,G,A,W=640,H=480):
    _,ib,_=raster(C.project(G.robot(A)),G.rT,W,H);return ib>=0

def run(IN,P=PAR,C=None,verbose=False):
    C=C or scene.load();rob=np.load(os.path.join(IN,'robot.npz'));rob={k:rob[k] for k in ('t','joints','gripper')}
    first=cv2.imread(os.path.join(IN,'first.png'));mask=cv2.imread(os.path.join(IN,'mask_band.png'),0)>127
    G=Geometry(C,P);t=rob['t'].astype(float);q=smooth_motion(rob,C,2e-3,t[-1]);qf=np.stack([np.interp(t,q[0],q[1][:,j]) for j in range(6)],1);A=C.fk(qf[:,:5],qf[:,5])
    occ=robot_pixels(C,G,A[0]);hsv=cv2.cvtColor(first,cv2.COLOR_BGR2HSV);occ|=(hsv[...,0]>110)&(hsv[...,0]<140)&(hsv[...,1]>90)
    X0,inf=start.fit(C,mask,occ,P['N'],P['R'],P['width'],P['length'],P['thick'],verbose=verbose)
    X=simulate(C,rob,X0,P);return dict(C=C,G=G,X=X,A=A,first=first,mask=mask,rob=rob,t=t)

if __name__=='__main__':
    a=[x for x in sys.argv[1:] if not x.startswith('--')];IN,OUT=a[0],a[1];os.makedirs(OUT,exist_ok=True)
    S=run(IN);M=masks(S['C'],S['G'],S['X'],S['A']);np.savez_compressed(os.path.join(OUT,'masks.npz'),band=M)
    if '--render' in sys.argv:
        import render;render.videos(S,OUT,raster)
