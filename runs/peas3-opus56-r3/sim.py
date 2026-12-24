"""python sim.py IN OUT [--render]   see NOTES.md"""
import os
for k in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,ctypes,time
import numpy as np, cv2
sys.dont_write_bytecode=True
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from scipy.interpolate import PchipInterpolator
import scene as S
cv2.setNumThreads(1)
FP=ctypes.POINTER(ctypes.c_float);IP=ctypes.POINTER(ctypes.c_int)
fp=lambda a:a.ctypes.data_as(FP);ip=lambda a:a.ctypes.data_as(IP)
P=dict(R=0.0037,spread=0.08,mass=3.95e-4,kn=215.,kt=132.,cn=330.,ct=180.,dt=4e-4,
       mu=1.225,mur=0.37,mu_s=0.061,mur_s=0.045,mu_w=0.4,mur_w=0.12,
       h0=0.0059,hc=0.0275,h1=0.0273,hx=0.0006,hb=0.0092,bx=-0.03,by=0.03,bs=0.045,seed=1,mu0=0.15,coh=0.41)
class Dem:
    def __init__(s,x,R,P,nt):
        s.L=S.lib('dem');s.L.dem_new.restype=ctypes.c_void_p;s.n=len(x);s.dt=P['dt']
        x=np.ascontiguousarray(x,np.float32);R=np.ascontiguousarray(R,np.float32)
        par=np.array([P['kn'],P['kt'],P['cn'],P['ct'],P['mass'],9.81,P['dt'],P['mu'],P['mur'],P['mu_s'],P['mur_s'],P['mu_w'],P['mur_w'],P['coh']*P['mass']*9.81],np.float32)
        bx=np.array(S.BIN+S.TRAY,np.float32);tri=S.SCOOP_TRI
        s.h=ctypes.c_void_p(s.L.dem_new(s.n,fp(x),fp(R),fp(par),fp(bx),ctypes.c_float(S.BOARD),nt,ip(tri)))
        s.x=np.empty((s.n,3),np.float32);s.v=s.x.copy()
    def run(s,T,A=None,B=None):
        ns=max(1,int(round(T/s.dt)))
        if A is None: s.L.dem_run(s.h,ns,0,None,None)
        else:
            A=np.ascontiguousarray(A,np.float32);B=np.ascontiguousarray(B,np.float32);s.L.dem_run(s.h,ns,len(A),fp(A),fp(B))
    def get(s): s.L.dem_get(s.h,fp(s.x),fp(s.v));return s.x.copy()
    def free(s): s.L.dem_free(s.h)
def bin_coords(x):
    c=S.BIN;d=x[:,:2]-c[:2];return np.stack([d[:,0]*c[2]+d[:,1]*c[3],-d[:,0]*c[3]+d[:,1]*c[2]],1)
def fill(P):
    """Start state: peas settled in the box under gravity, cut at the surface seen in the first frame."""
    rng=np.random.default_rng(P['seed']);g=2*P['R']*1.09;c=S.BIN
    X,Y,Z=np.meshgrid(np.arange(-c[4]+g/2+.001,c[4]-g/2,g),np.arange(-c[5]+g/2+.001,c[5]-g/2,g),np.arange(c[9]+g/2,c[9]+.105,g*.95),indexing='ij')
    l=np.stack([X.ravel(),Y.ravel(),Z.ravel()],1)+rng.uniform(-.0004,.0004,(X.size,3))
    x=np.c_[c[0]+l[:,0]*c[2]-l[:,1]*c[3],c[1]+l[:,0]*c[3]+l[:,1]*c[2],l[:,2]]
    R=P['R']*(1+P['spread']*rng.uniform(-1,1,len(x)));Q=dict(P,mu=P['mu0'],mur=0.0,mu_w=.0,mur_w=.0,coh=0.0)
    v=rng.normal(0,.2,x.shape)
    def srf(x):
        l=bin_coords(x);u=l[:,1]/c[5]
        return P['h0']+(P['hc']-P['h0'])*np.clip(u+1,0,1)**.8+(P['h1']-P['hc'])*np.clip(u,0,1)+P['hx']*l[:,0]/c[4]\
            +P['hb']*np.exp(-((l[:,0]-P['bx'])**2+(l[:,1]-P['by'])**2)/2/P['bs']**2)
    d=Dem(x+v*.002,R,Q,0);d.run(.35);x=d.get();d.free()
    k=x[:,2]<srf(x)-.5*P['R'];x,R=x[k],R[k]
    d=Dem(x,R,P,0);d.run(.15);x=d.get();d.free();return x,R
def simulate(t,joints,P=P,log=None):
    x,R=fill(P);d=Dem(x,R,P,len(S.SCOOP_TRI))
    q=PchipInterpolator(t,joints,axis=0);out=[d.get()];V=[S.scoop(joints[0])];sub=4;prev=V[0]
    for i in range(1,len(t)):
        for k in range(1,sub+1):
            now=S.scoop(q(t[i-1]+(t[i]-t[i-1])*k/sub));d.run((t[i]-t[i-1])/sub,prev,now);prev=now
        out.append(d.get());V.append(prev)
    d.free();return np.array(out),R,np.array(V)
def in_tray(x):
    c=S.TRAY;d=x[...,:2]-c[:2];a=np.abs(d[...,0]*c[2]+d[...,1]*c[3]);b=np.abs(-d[...,0]*c[3]+d[...,1]*c[2])
    return (a<c[6])&(b<c[7])&(x[...,2]>c[9]-.004)&(x[...,2]<c[10])
def on_scale(x,V):
    """in the tray and not carried by the scoop (the scale does not feel those)"""
    m=in_tray(x);b=V[3];M=[np.linalg.inv(np.stack([V[a]-b,V[0]-b,V[4]-b],1)) for a in(1,2)]
    for A in M: m&=~((((x-b)@A.T)>-.02).all(1)&(((x-b)@A.T).sum(1)<1.5))
    return m
RL=S.lib('raster');CAMP=np.array([S.CAM[6],*S.CXY,S.CAM[7]],np.float32)
def buffers(W=640,H=480): return np.full((H,W),1e9,np.float32),np.full((H,W),-1,np.int32),np.zeros((H,W,3),np.float32)
def draw(buf,cp,R0,pos,x=None,R=None,tri=None):
    z,i,n=buf;H,W=z.shape
    if tri is not None: T=((tri-pos)@R0.T).astype(np.float32).reshape(-1,9).copy();RL.r_tris(W,H,fp(cp),len(T),fp(T),fp(z),ip(i),fp(n))
    if x is not None: c=((x-pos)@R0.T).astype(np.float32).copy();r=np.ascontiguousarray(R,np.float32);RL.r_spheres(W,H,fp(cp),len(c),fp(c),fp(r),fp(z),ip(i),fp(n))
K3=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3));KCLOSE=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5));KOPEN=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
def silhouette(x,R,V,region,first):
    b=buffers();draw(b,CAMP,S.CAMR,S.CAM[:3],x,R*1.05,np.concatenate([V[S.SCOOP_TRI],S.WALLS]))
    sc=cv2.dilate(((b[1]<=-2)&(b[1]>-2-len(S.SCOOP_TRI))).astype(np.uint8),K3)>0
    m=(b[1]>=0).astype(np.uint8);m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,KCLOSE)
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,KOPEN);m[sc&(b[1]<0)]=0
    return (m>0)&region
def locate_tray(first):
    """position and angle of the red tray from the first frame (silhouette fit); keeps the default if it fails"""
    from scipy.optimize import minimize
    b,g,r=[first[...,k].astype(int) for k in range(3)];m=((r>70)&(r>2*g)&(r>2*b)).astype(np.uint8);m[:,:210]=0;m[:,420:]=0;m[290:]=0
    m=cv2.morphologyEx(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5))),cv2.MORPH_OPEN,np.ones((1,75)))
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((9,9)))>0
    def cost(p):
        S.set_tray(p[0]*.01,p[1]*.01,p[2]*.03);b=buffers();M=S.MTRAY;draw(b,CAMP,S.CAMR,S.CAM[:3],tri=np.concatenate([M[k] for k in('inner','floor','outer','rim')]))
        q=b[1]!=-1;return (q^m).sum()/max(1,(q|m).sum())
    r=minimize(cost,[0,0,0],method='Nelder-Mead',options=dict(maxfev=90,initial_simplex=[[0,0,0],[.6,0,0],[0,.6,0],[0,0,1]]))
    if r.fun>.25 or abs(r.x).max()>8: S.set_tray(0,0,0)
    else: cost(r.x)
    return r.x,r.fun
def main():
    IN,OUT=sys.argv[1],sys.argv[2];os.makedirs(OUT,exist_ok=True);T0=time.time()
    r=np.load(f'{IN}/robot.npz');t=np.asarray(r['t'],float);region=cv2.imread(f'{IN}/region.png',0)>0
    first=cv2.imread(f'{IN}/first.png')
    print('tray',locate_tray(first))
    X,R,V=simulate(t,np.asarray(r['joints'],float));print('sim',round(time.time()-T0,1),'s',len(R),'peas')
    M=np.array([silhouette(X[i],R,V[i],region,first) for i in range(len(t))])
    np.savez_compressed(f'{OUT}/masks.npz',peas=M)
    np.savez(f'{OUT}/scale.npz',grams=np.array([on_scale(X[i],V[i]).sum()*P['mass']*1000 for i in range(len(t))]))
    print('masks',round(time.time()-T0,1),'s')
    if '--render' in sys.argv[3:]:
        import render;render.render(OUT,first,X,R,V,np.asarray(r['joints'],float));print('render',round(time.time()-T0,1),'s')
if __name__=='__main__': main()
