"""python sim.py IN OUT [--render]"""
import os,sys,time,ctypes as ct
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np,cv2
cv2.setNumThreads(1)
from scene import *
HERE=os.path.dirname(os.path.abspath(__file__))
dem=ct.CDLL(os.path.join(HERE,'libdem.so'));ras=ct.CDLL(os.path.join(HERE,'libras.so'))

PAR=dict(zt=0.0,       # table height in the arm's base frame (m); the box and tray are rescaled about the camera to match
         d=0.0085,      # particle diameter (m)
         mu=1.0,mus=1.3,   # pea-pea friction: kinetic, static
         muw=0.2,           # pea-container/table
         mub=0.6,mubs=0.9,  # pea-scoop: kinetic, static
         damp=1.0,          # velocity damping (1/s)
         dt=0.0015,iters=1,
         th=0.002,          # half thickness of the scoop walls (m)
         surf=0.062,        # pea surface height above the table, for a table at 0 (m)
         floor_box=0.006,floor_tray=0.006,   # inner floor above the table (m)
         phi=0.60,          # packing fraction used to choose the number of particles
         gpp=0.55,          # grams per particle (fitted to the scale)
         draw=1.15)         # drawn radius / physical radius

_BOX0,_TRAY0=dict(BOX),dict(TRAY)
def place(par):
    """Put box and tray on a table at height zt: scaling about the camera centre leaves their image unchanged.
    Afterwards BOX/TRAY hold 'h' = absolute rim height, 'z0' = table height, 'floor' = absolute inner floor."""
    s=(CAM_POS[2]-par['zt'])/CAM_POS[2]
    for D,D0,fl in ((BOX,_BOX0,par['floor_box']),(TRAY,_TRAY0,par['floor_tray'])):
        D['cx']=CAM_POS[0]+s*(D0['cx']-CAM_POS[0]);D['cy']=CAM_POS[1]+s*(D0['cy']-CAM_POS[1])
        for k in ('L','W','inset'): D[k]=D0[k]*s
        D['z0']=par['zt'];D['h']=par['zt']+D0['h']*s;D['floor']=par['zt']+fl;D['s']=s
    return s

class Box(ct.Structure): _fields_=[(k,ct.c_float) for k in 'cx cy c s hx0 hy0 hx1 hy1 floor h rad thick'.split()]
class Par(ct.Structure): _fields_=[(k,ct.c_float) for k in 'r mu mus muw mub damp mubs dt th zt'.split()]+[('iters',ct.c_int)]
fp=lambda a:a.ctypes.data_as(ct.c_void_p)

def cbox(B):
    hx,hy=B['L']/2,B['W']/2
    return Box(B['cx'],B['cy'],np.cos(B['yaw']),np.sin(B['yaw']),hx-B['inset']-0.002,hy-B['inset']-0.002,hx-0.003,hy-0.003,B['floor'],B['h'],0.018*B['s'],0.004)
def to_world(B,xy):
    c,s=np.cos(B['yaw']),np.sin(B['yaw'])
    return xy@np.array([[c,s],[-s,c]])+[B['cx'],B['cy']]
def to_local(B,xy):
    c,s=np.cos(B['yaw']),np.sin(B['yaw'])
    return (xy-[B['cx'],B['cy']])@np.array([[c,-s],[s,c]])

def run(x,v,verts,par,recstep):
    boxes=(Box*2)(cbox(BOX),cbox(TRAY))
    P=Par(par['d']/2,par['mu'],par['mus'],par['muw'],par['mub'],par['damp'],par.get('mubs',par['mub']),par['dt'],par['th'],par['zt'],int(par['iters']))
    x=np.ascontiguousarray(x,np.float32);v=np.ascontiguousarray(v,np.float32);verts=np.ascontiguousarray(verts,np.float32)
    rs=np.ascontiguousarray(recstep,np.int32);out=np.zeros((len(rs),len(x),3),np.float32)
    dem.run(len(x),fp(x),fp(v),len(verts),fp(verts),boxes,2,ct.byref(P),len(rs),fp(rs),fp(out))
    return x,v,out

def cam_rays(uv):
    Rc=R.from_rotvec(CAM_ROT).as_matrix()
    d=np.c_[(uv-[320,240])/FOCAL,np.ones(len(uv))]@Rc
    return CAM_POS,d

def initial(par,mask):
    """Flat bed of peas in the box, settled under gravity; peas seen in the tray in the first frame are added there."""
    rng=np.random.default_rng(1);d=par['d'];vol=np.pi*d**3/6
    place(par);B=BOX;L=B['L']-2*B['inset']*0.5-0.008;W=B['W']-B['inset']-0.008
    surf=par['zt']+par['surf']*B['s'];depth=surf-B['floor']
    n=int(L*W*depth*par['phi']/vol)
    nx=int(L/(1.02*d));ny=int(W/(1.02*d))
    i=np.arange(n);layer=i//(nx*ny);k=i%(nx*ny)
    xy=np.c_[(k%nx+0.5)/nx-0.5,(k//nx+0.5)/ny-0.5]*[L,W]+rng.uniform(-.15,.15,(n,2))*d
    x=np.c_[to_world(B,xy),B['floor']+d/2+layer*0.9*d]
    # tray content at the start (normally none)
    ys,xs=np.nonzero(mask)
    if len(xs):
        o,dr=cam_rays(np.c_[xs,ys].astype(float));z=TRAY['floor']+d
        p=o+dr*((z-o[2])/dr[:,2])[:,None]
        l=to_local(TRAY,p[:,:2]);q=p[(np.abs(l[:,0])<TRAY['L']/2-0.01)&(np.abs(l[:,1])<TRAY['W']/2-0.01)]
        if len(q)>30:
            cells=np.unique(np.round(q[:,:2]/d).astype(int),axis=0)*d
            x=np.vstack([x]+[np.c_[cells,np.full(len(cells),TRAY['floor']+d/2+j*d)] for j in range(2)])
    away=np.full((500,5,3),10.0)   # scoop far away while settling
    x,v,_=run(x,np.zeros_like(x),away,dict(par,damp=8.0),[])
    return x,np.zeros_like(x)

def simulate(t,joints,mask,par=PAR):
    x0,v0=initial(par,mask)
    ts=np.arange(int(np.ceil((t[-1]-t[0])/par['dt']))+1)*par['dt']+t[0]
    q=np.stack([np.interp(ts,t,joints[:,k]) for k in range(6)],1)
    verts=np.empty((len(q),5,3),np.float32)
    for a in range(0,len(q),20000):
        pts,Rm=fk(q[a:a+20000]);verts[a:a+20000]=pts[:,-1,None,:]+np.einsum('nij,kj->nki',Rm,SCOOP)
    rec=np.minimum(np.round((t-t[0])/par['dt']).astype(int),len(ts))
    _,_,out=run(x0,v0,verts,par,rec)
    return out

# ---------------- cameras, meshes, masks -----------------
class Camera:
    def __init__(s,pos,rot,f): s.pos=np.asarray(pos);s.R=rot;s.f=f
    def tf(s,p): return ((p-s.pos)@s.R.T).astype(np.float32)
REAL=Camera(CAM_POS,R.from_rotvec(CAM_ROT).as_matrix(),FOCAL)

def tris(cam,T,col,ids,z,rgb,idb):
    T=cam.tf(np.asarray(T,float));col=np.ascontiguousarray(col,np.float32);ids=np.ascontiguousarray(ids,np.int32)
    ras.tris(len(T),fp(T),fp(col),fp(ids),ct.c_float(cam.f),640,480,fp(z),fp(rgb),fp(idb))
def balls(cam,x,col,r,z,rgb,idb,ident=1):
    X=cam.tf(x);col=np.ascontiguousarray(col,np.float32);light=np.array([-.4,-.6,.7],np.float32)
    ras.spheres(len(X),fp(X),fp(col),ct.c_float(r),ident,fp(light),ct.c_float(cam.f),640,480,fp(z),fp(rgb),fp(idb))
def buffers(bg=None):
    rgb=np.zeros((480,640,3),np.uint8) if bg is None else bg.copy()
    return np.full((480,640),1e9,np.float32),rgb,np.zeros((480,640),np.int32)

def ring(B,hx,hy,z,rad=0.018,n=5):
    pts=[]
    for k,(sx,sy) in enumerate([(1,1),(-1,1),(-1,-1),(1,-1)]):
        a=np.linspace(k*np.pi/2,(k+1)*np.pi/2,n)
        pts+=list(np.c_[sx*(hx-rad)+rad*np.cos(a),sy*(hy-rad)+rad*np.sin(a)])
    pts=np.array(pts);return np.c_[to_world(B,pts),np.full(len(pts),z)]
def strip(a,b):
    n=len(a);T=[]
    for i in range(n):
        j=(i+1)%n;T+=[[a[i],a[j],b[j]],[a[i],b[j],b[i]]]
    return T
def container_mesh(B):
    floor=B['floor']
    hx,hy=B['L']/2,B['W']/2;i=B['inset']
    ot=ring(B,hx+0.001,hy+0.001,B['h']);it=ring(B,hx-0.003,hy-0.003,B['h'])
    ob=ring(B,hx-i,hy-i,B['z0']+0.001);ib=ring(B,hx-i-0.003,hy-i-0.003,floor)
    c=np.r_[to_world(B,np.zeros((1,2)))[0],floor]
    base=[[c,ib[k],ib[(k+1)%len(ib)]] for k in range(len(ib))]
    return np.array(strip(it,ib)),np.array(base),np.array(strip(ot,ob)),np.array(strip(ot,it))

MESH={'box':None,'tray':None}
def occluders(cam,z,rgb,idb,par,colors=None):
    for name,B in (('box',BOX),('tray',TRAY)):
        parts=container_mesh(B)
        for k,T in enumerate(parts):
            n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);n/=np.linalg.norm(n,axis=1)[:,None]+1e-12
            sh=0.62+0.38*np.abs(n@np.array([0.5,-0.35,0.8]))
            base=np.array({'box':[176,180,182],'tray':[30,34,188]}[name],float) if colors is None else colors
            tris(cam,T,sh[:,None]*base,np.full(len(T),2),z,rgb,idb)

def scoop_tris(V):
    return np.array([[V[4],V[i],V[(i+1)%4]] for i in range(4)])

def mask_frame(x,V,region,par):
    z,rgb,idb=buffers()
    occluders(REAL,z,rgb,idb,par)
    T=scoop_tris(V);tris(REAL,T,np.zeros((4,3)),np.full(4,3),z,rgb,idb)
    balls(REAL,x,np.zeros((len(x),3)),par['d']/2*par['draw'],z,rgb,idb)
    m=(idb==1).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    return (m>0)&region

def hand_verts(joints):
    pts,Rm=fk(joints)
    return pts,pts[:,-1,None,:]+np.einsum('nij,kj->nki',Rm,SCOOP)

def in_tray(x):
    l=to_local(TRAY,x[:,:2])
    return int(((np.abs(l[:,0])<TRAY['L']/2)&(np.abs(l[:,1])<TRAY['W']/2)&(x[:,2]<TRAY['h']+0.01)).sum())

def main():
    t0=time.time()
    inp,out=sys.argv[1],sys.argv[2];os.makedirs(out,exist_ok=True)
    rob=np.load(os.path.join(inp,'robot.npz'));t,J=rob['t'].astype(float),rob['joints'].astype(float)
    first=cv2.imread(os.path.join(inp,'first.png'))
    mask=cv2.imread(os.path.join(inp,'mask_peas.png'),0)>0
    region=cv2.imread(os.path.join(inp,'region.png'),0)>0
    X=simulate(t,J,mask)
    pts,V=hand_verts(J)
    peas=np.stack([mask_frame(X[i],V[i],region,PAR) for i in range(len(t))])
    np.savez_compressed(os.path.join(out,'masks.npz'),peas=peas)
    np.savez(os.path.join(out,'scale.npz'),grams=np.array([in_tray(x)*PAR['gpp'] for x in X],float))
    print('simulated and masked in %.1f s, %d particles'%(time.time()-t0,X.shape[1]))
    if '--render' in sys.argv:
        import render
        render.videos(out,first,X,pts,V,PAR)
        print('rendered; total %.1f s'%(time.time()-t0))

if __name__=='__main__': main()
