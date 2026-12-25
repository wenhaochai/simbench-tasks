"""Bead-sweeping simulator.  python sim.py IN OUT [--render]"""
import sys, os, time, ctypes, json
import numpy as np, cv2
from scipy.interpolate import CubicSpline
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import scene
from scene import PAR

# ---------------------------------------------------------------- physics engine (C, with fallback compile)
class Params(ctypes.Structure):
    _fields_=[(n,ctypes.c_double) for n in ['r','zc','kn','gn','mu_bb','gt','mu_t_g','kb','gb','mu_b','vmax','fbmax']]
def load_engine():
    src=os.path.join(HERE,'beads.c')
    cands=[os.path.join(HERE,'beads.so')]
    for c in cands:
        try: return ctypes.CDLL(c)
        except OSError: pass
    import tempfile, subprocess
    d=tempfile.mkdtemp(); so=os.path.join(d,'beads.so')
    subprocess.check_call(['gcc','-O3','-shared','-fPIC','-o',so,src,'-lm'])
    return ctypes.CDLL(so)
class P3(ctypes.Structure):
    _fields_=[(n,ctypes.c_double) for n in ['r','z0','kn','gn','mu_bb','gt','kt','gtab','mu_t','kb','gb','mu_b','g','vmax']]
LIB=load_engine()
dp=ctypes.POINTER(ctypes.c_double)
LIB.simulate.restype=ctypes.c_int
LIB.simulate.argtypes=[ctypes.c_int,dp,dp,dp,dp,ctypes.c_int,ctypes.c_double,ctypes.c_int,dp,dp,ctypes.POINTER(Params),dp]
LIB.simulate3d.restype=ctypes.c_int
LIB.simulate3d.argtypes=[ctypes.c_int]+[dp]*6+[ctypes.c_int,ctypes.c_double,ctypes.c_int,dp,dp,ctypes.POINTER(P3)]
def ptr(a): return a.ctypes.data_as(dp)

# ---------------------------------------------------------------- robot motion
ARMS=('left','right')
def arm_frames_at(robot,times):
    """world link frames (list of 6 arrays (n,4,4)) for each arm at given times (cubic interpolation of joints)."""
    t=robot['t']; out={}
    for arm in ARMS:
        q=robot['joints_'+arm]
        tq=np.clip(times+PAR.get('lag',0.0),t[0],t[-1])
        Q=CubicSpline(t,q,axis=0)(tq) if len(t)>3 else np.array([np.interp(np.clip(times+PAR.get('lag',0.0),t[0],t[-1]),t,q[:,j]) for j in range(6)]).T
        Tb=scene.base_T(arm)
        out[arm]=[Tb@F for F in scene.fk_batch(Q)]
    return out
def frames_list(AF,i):
    return [[F[i] for F in AF[arm]] for arm in ARMS]
def brush_boxes(AF):
    """(n, 2, 12) brush head boxes: R row-major then centre"""
    n=len(AF['left'][0]); B=np.zeros((n,2,12))
    for k,arm in enumerate(ARMS):
        T6=AF[arm][5]
        bp=lambda n: scene.bp(arm,n)
        Rb=T6[:,:3,:3]@scene.Rz(bp('bth'))@scene.Rz(bp('cth'))@scene.Rx(bp('ctl'))
        c=np.einsum('nij,j->ni',T6,np.r_[bp('bdx'),bp('bdy'),bp('bz'),1])[:,:3]
        c=c+Rb[:,:,2]*bp('tipx')/2+Rb[:,:,1]*bp('coff')+Rb[:,:,0]*bp('cxoff')
        # bristle tip may extend a little beyond the silhouette box
        B[:,k,:9]=Rb.reshape(n,9); B[:,k,9:]=c
    return B
def contact_halfs():
    return np.array([[PAR['bw']*scene.bp(arm,'cw'),PAR['bt']*scene.bp(arm,'ct'),PAR['bl']+scene.bp(arm,'tipx')/2] for arm in ARMS])

# ---------------------------------------------------------------- beads
def init_beads(mask,cam,AF0,rng):
    r=PAR['bead_r']; z0=PAR['z0']
    rob=scene.robot_mask(cam,AF0)
    rob=cv2.dilate(rob,np.ones((5,5),np.uint8))>0
    n,lab,st,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    keep=np.zeros_like(mask,bool)
    for k in range(1,n):
        comp=lab==k
        if (comp&rob).sum()>0.3*comp.sum(): continue
        keep|=comp
    ys,xs=np.nonzero(keep)
    P=cam.to_plane(np.c_[xs,ys].astype(float),z0+2*r)
    lo=P[:,:2].min(0)-0.02; hi=P[:,:2].max(0)+0.02
    a=2*r/np.sqrt(PAR['phi']/0.9069)
    gx=np.arange(lo[0],hi[0],a); gy=np.arange(lo[1],hi[1],a*np.sqrt(3)/2)
    X,Y=np.meshgrid(gx,gy); X=X+(np.arange(len(gy))%2)[:,None]*a/2
    pts=np.c_[X.ravel(),Y.ravel()]
    pts=pts+rng.uniform(-1,1,pts.shape)*a*0.15
    uv=cam.project(np.c_[pts,np.full(len(pts),z0+2*r)])
    ui=np.round(uv).astype(int); ok=(ui[:,0]>=0)&(ui[:,0]<224)&(ui[:,1]>=0)&(ui[:,1]<224)
    ok[ok]=keep[ui[ok,1],ui[ok,0]]
    return pts[ok].copy()

_DISC={}
def _disc(rr):
    if rr not in _DISC: _DISC[rr]=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*rr+1,2*rr+1))
    return _DISC[rr]
def bead_mask(cam,pos,rob=None):
    """what the camera's bead segmentation would see: projected bead discs, smoothed, minus robot occlusion"""
    r=PAR['bead_r']
    X=pos if pos.shape[1]==3 else np.c_[pos,np.full(len(pos),PAR['z0']+r)]
    Xc=cam.tocam(X); uv=cam.proj_c(Xc); rp=cam.f*r/Xc[:,2]*PAR['rs']
    S=4; m=np.zeros((224*S,224*S),np.uint8)
    ui=np.round(uv*S).astype(int); ri=np.maximum(1,np.round(rp*S)).astype(int)
    ok=(ui[:,0]>=0)&(ui[:,0]<224*S)&(ui[:,1]>=0)&(ui[:,1]<224*S)
    for rr in np.unique(ri[ok]):
        sel=ok&(ri==rr); g=np.zeros_like(m); g[ui[sel,1],ui[sel,0]]=1
        m|=cv2.dilate(g,_disc(int(rr)))
    m=cv2.resize(m.astype(np.float32),(224,224),interpolation=cv2.INTER_AREA)
    m=cv2.GaussianBlur(m,(0,0),PAR['mblur'])>PAR['mthr']
    kc=int(PAR.get('mclose',0))
    if kc>1:
        m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(kc,kc)))>0
    if PAR['minarea']>0:
        n,lab,st,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8)
        small=np.flatnonzero(st[:,4]<PAR['minarea']); small=small[small>0]
        if len(small): m[np.isin(lab,small)]=False
    if rob is not None: m&=~rob
    return m

# ---------------------------------------------------------------- dynamics
def simulate_2d(pos,B,H,fidx,nsub,dt,T):
    """beads move in the table plane"""
    N=len(pos); r=PAR['bead_r']
    x=np.ascontiguousarray(pos[:,0]); y=np.ascontiguousarray(pos[:,1]); vx=np.zeros(N); vy=np.zeros(N)
    r=PAR['bead_r']
    prm=Params(r=r,zc=PAR['z0']+r,kn=PAR['kn'],gn=PAR['gn'],mu_bb=PAR['mu_bb'],gt=PAR['gt'],mu_t_g=PAR['mu_t']*9.81,
               kb=PAR['kb'],gb=PAR['gb'],mu_b=PAR['mu_b'],vmax=2.0,fbmax=PAR.get('fbmax',1e9))
    # settle the initial packing (no brush contact: boxes far away)
    far=np.zeros((2,2,12)); far[:,:,0]=far[:,:,4]=far[:,:,8]=1; far[:,:,11]=10
    # settle the jittered packing with a sticky table so that the start state stays inside the mask
    prm0=Params(**{n:getattr(prm,n) for n,_ in Params._fields_}); prm0.mu_t_g=PAR.get('mu_settle',1.0)*9.81
    LIB.simulate(N,ptr(x),ptr(y),ptr(vx),ptr(vy),200,dt,0,ptr(far),ptr(H),ctypes.byref(prm0),None)
    vx[:]=0; vy[:]=0
    traj=np.zeros((T,N,2)); traj[0,:,0]=x; traj[0,:,1]=y
    # lowest point of each brush box per substep (to skip idle intervals)
    Rm=B[:,:,:9].reshape(-1,2,3,3)
    low=B[:,:,11]-(np.abs(Rm[:,:,2,:])*H[None]).sum(-1)
    near=low<PAR['z0']+2*r+0.003
    moving=0
    for k in range(T-1):
        s0,s1=fidx[k],fidx[k]+nsub
        if moving or near[s0:s1+1].any():
            Bk=np.ascontiguousarray(B[s0:s1+1])
            moving=LIB.simulate(N,ptr(x),ptr(y),ptr(vx),ptr(vy),nsub,dt,2,ptr(Bk),ptr(H),ctypes.byref(prm),None)
        traj[k+1,:,0]=x; traj[k+1,:,1]=y
    return traj

def simulate_3d(pos,B,H,fidx,nsub,dt,T):
    """beads are spheres under gravity on the table plane; they can pile up and be pressed by the bristles"""
    N=len(pos); r=PAR['bead_r']
    x=np.ascontiguousarray(pos[:,0]); y=np.ascontiguousarray(pos[:,1]); z=np.full(N,PAR['z0']+r)
    vx=np.zeros(N); vy=np.zeros(N); vz=np.zeros(N)
    prm=P3(r=r,z0=PAR['z0'],kn=PAR['kn'],gn=PAR['gn'],mu_bb=PAR['mu_bb'],gt=PAR['gt'],kt=PAR.get('kt',2e5),gtab=PAR.get('gtab',200.0),
           mu_t=PAR['mu_t'],kb=PAR['kb'],gb=PAR['gb'],mu_b=PAR['mu_b'],g=9.81,vmax=2.0)
    far=np.zeros((2,2,12))
    # settle the jittered start packing on a sticky table
    mt=prm.mu_t; prm.mu_t=PAR.get('mu_settle',1.0)
    LIB.simulate3d(N,ptr(x),ptr(y),ptr(z),ptr(vx),ptr(vy),ptr(vz),200,dt,0,ptr(far),ptr(H),ctypes.byref(prm))
    prm.mu_t=mt; vx[:]=0; vy[:]=0; vz[:]=0
    traj=np.zeros((T,N,3)); traj[0]=np.c_[x,y,z]
    Rm=B[:,:,:9].reshape(-1,2,3,3)
    low=B[:,:,11]-(np.abs(Rm[:,:,2,:])*H[None]).sum(-1)
    near=low<PAR['z0']+4*r+0.003
    moving=0
    for k in range(T-1):
        s0=fidx[k]
        if moving or near[s0:s0+nsub+1].any():
            Bk=np.ascontiguousarray(B[s0:s0+nsub+1])
            moving=LIB.simulate3d(N,ptr(x),ptr(y),ptr(z),ptr(vx),ptr(vy),ptr(vz),nsub,dt,2,ptr(Bk),ptr(H),ctypes.byref(prm))
        traj[k+1]=np.c_[x,y,z]
    return traj

# ---------------------------------------------------------------- main simulation
_OCC_CACHE={}
def run(IN,OUT,render=False,verbose=True,cache_key=None,return_masks=False,return_traj=False):
    t0=time.time()
    robot=dict(np.load(os.path.join(IN,'robot.npz')))
    t=robot['t']; T=len(t)
    mask=cv2.imread(os.path.join(IN,'mask_beads.png'),0)>127
    cam=scene.Camera.from_params()
    rng=np.random.default_rng(int(PAR.get('seed',0)))
    dt=PAR['dt']; nsub=max(1,int(round(0.1/dt)))
    # times of all sub-steps
    tt=np.concatenate([np.linspace(t[k],t[k+1],nsub,endpoint=False) for k in range(T-1)]+[t[-1:]])
    AF=arm_frames_at(robot,tt)
    B=brush_boxes(AF); H=contact_halfs()
    fidx=np.arange(T)*nsub  # substep index of each frame
    pos=init_beads(mask,cam,frames_list(AF,0),rng)
    N=len(pos)
    r=PAR['bead_r']
    if PAR.get('engine','2d')=='3d':
        traj=simulate_3d(pos,B,H,fidx,nsub,dt,T)
    else:
        traj=simulate_2d(pos,B,H,fidx,nsub,dt,T)
    tsim=time.time()-t0
    if return_traj: return traj,cam,AF,fidx
    masks=np.zeros((T,224,224),bool)
    if cache_key is not None and cache_key in _OCC_CACHE: ROB=_OCC_CACHE[cache_key]
    else:
        ROB=[]
        for k in range(T):
            rob=scene.robot_mask(cam,frames_list(AF,fidx[k]))>0
            if PAR['occ_dil']>0: rob=cv2.dilate(rob.astype(np.uint8),np.ones((2*int(PAR['occ_dil'])+1,)*2,np.uint8))>0
            ROB.append(rob)
        if cache_key is not None: _OCC_CACHE[cache_key]=ROB
    for k in range(T):
        masks[k]=bead_mask(cam,traj[k],ROB[k])
    if return_masks: return masks
    os.makedirs(OUT,exist_ok=True)
    np.savez_compressed(os.path.join(OUT,'masks.npz'),beads=masks)
    if verbose: print(f'N={N} sim {tsim:.1f}s total {time.time()-t0:.1f}s')
    if render:
        import render as R
        R.render_all(IN,OUT,cam,AF,fidx,traj,robot)
    return traj

if __name__=='__main__':
    a=[s for s in sys.argv[1:] if not s.startswith('--')]
    run(a[0],a[1],render='--render' in sys.argv)
