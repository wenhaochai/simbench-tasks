"""Simulator of two robot arms that sweep a layer of red beads with flat brushes.
python sim.py IN OUT [--render]      (see NOTES.md)

Beads and bristles are simulated in sim.c (3-D discrete elements). robot.npz only moves the brushes
(and the drawn arms); beads move only through contact, friction and gravity."""
import os, sys, json, ctypes, tempfile, subprocess, shutil
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(_k,'1')
import numpy as np, cv2
cv2.setNumThreads(1)
HERE=os.path.dirname(os.path.abspath(__file__))
CAL={k:(np.array(v) if isinstance(v,list) else v) for k,v in json.load(open(f'{HERE}/calib.json')).items()}
ZT=CAL['table_z']; SIDES=('right','left')

# ---------------------------------------------------------------- parameters (fitted on the three dev videos)
P=dict(r=.0036,          # bead radius (m)
       spread=.10,       # +- relative scatter of the radius
       gap=.04,          # free gap of the start lattice, relative to the bead diameter
       top=0.,           # beads of the second layer per bead of the first layer
       jitter=.12,       # random shift of the start lattice, relative to the diameter
       margin=.9,        # px: a start bead lies at least this deep inside the first mask
       rho=1000.,        # kg/m3
       kn=100.,zeta=.5,v_hc=.15,  # contact stiffness (N/m), damping ratio
       mu_bb=.25,mu_bt=.4,mu_ti=.3,   # friction bead-bead, bead-table, bead-bristle
       ktb=30.,          # stiffness of a bead-bristle contact (N/m)
       k_tine=1.,k_pack=0.,k_rad=1.,kappa=.95,layer=.0025,c_tine=.005,mu_tip=.3, # bending stiffness (N/m) and damping of a tine, friction tip-table
       r_tine=.002,r_fer=.004,thick=.012,thick_tip=.012,rows=3,cols=28,
       dt=5e-4,vsleep=1e-3,len_R=1.,len_L=1.,dz_R=0.,dz_L=0.,dn_R=0.,dn_L=0.,du_R=0.,du_L=0.,wid_R=1.,wid_L=1.,skew_R=0.,skew_L=0.,twid_R=1.,twid_L=1.,tdu_R=0.,tdu_L=0.,
       r_vis=1.2,         # drawn bead size relative to r (video blur)
       cover=.004,        # m: thickness of the bristles that lie on top at the tips
       seed=0)

P.update(json.load(open(f'{HERE}/params.json')))      # fitted values replace the defaults above

# ---------------------------------------------------------------- C library
def load_lib():
    """compiled sim.c: AVX2 build if the CPU has it, else the generic build; compiled on the spot as a last resort"""
    try: flags=open('/proc/cpuinfo').read().split('flags',1)[1].split('\n',1)[0].split()
    except (OSError,IndexError): flags=[]
    def ok(p):
        try: return ctypes.CDLL(p)
        except OSError: return None
    for name in (['libsim_avx2.so'] if 'avx2' in flags and 'fma' in flags and 'bmi2' in flags else [])+['libsim.so']:
        f=f'{HERE}/{name}'
        if not os.path.exists(f): continue
        L=ok(f)
        if L is not None: return L
        try:    # folder mounted without execute permission: load from memory
            fd=os.memfd_create('sim'); os.write(fd,open(f,'rb').read()); L=ok(f'/proc/self/fd/{fd}')
            if L is not None: return L
        except (OSError,AttributeError): pass
    d=tempfile.mkdtemp()
    for cc in ('gcc','cc','clang'):
        if shutil.which(cc) and subprocess.run([cc,'-O3','-ffast-math','-fno-finite-math-only','-shared','-fPIC','-o',f'{d}/s.so',f'{HERE}/sim.c','-lm']).returncode==0:
            L=ok(f'{d}/s.so')
            if L is not None: return L
    sys.exit('sim.c could not be loaded or compiled')
LIB=load_lib()
sys.modules.setdefault('sim',sys.modules[__name__])   # scene.py imports this file by name
def _p(a): return a.ctypes.data_as(ctypes.c_void_p)

# ---------------------------------------------------------------- camera
def project(X,R=None,t=None,K=None):
    """world points (...,3) -> px (...,2), depth"""
    R=CAL['cam_R'] if R is None else R; t=CAL['cam_t'] if t is None else t; K=CAL['K'] if K is None else K
    Y=X@R.T+t; z=Y[...,2]; q=np.maximum(z,.03); x=np.clip(Y[...,0]/q,-2.,2.); y=np.clip(Y[...,1]/q,-2.,2.); s=np.minimum(x*x+y*y,1.6); g=1+K[4]*s+K[5]*s*s
    return np.stack([K[0]*x*g+K[2],K[1]*y*g+K[3]],-1),z
def unproject(uv,z):
    K,R,t=CAL['K'],CAL['cam_R'],CAL['cam_t']; q0=(np.asarray(uv,float)-K[2:4])/K[:2]; q=q0.copy()
    for _ in range(15): s=(q*q).sum(-1,keepdims=True); q=q0/(1+K[4]*s+K[5]*s*s)
    w=np.concatenate([q,np.ones(q.shape[:-1]+(1,))],-1)@R; C=-R.T@t; return C+w*((z-C[2])/w[...,2])[...,None]

# ---------------------------------------------------------------- robot motion -> brush
# forward kinematics of the arm (AgileX Piper, modified DH); reproduces the recorded hand pose within 0.5 mm
PI=np.pi; DH_A=[0,0,.28503,-.02198,0,0]; DH_AL=[0,-PI/2,0,PI/2,-PI/2,PI/2]; DH_D=[.123,0,0,.25075,0,.091]; DH_T=[0,-PI*172.22/180,-102.78/180*PI,0,0,0]
def fk(q):
    q=np.asarray(q,float); n=len(q); T=np.tile(np.eye(4),(n,1,1)); out=[]
    for i in range(6):
        t=q[:,i]+DH_T[i]; ct,st,ca,sa=np.cos(t),np.sin(t),np.cos(DH_AL[i]),np.sin(DH_AL[i]); o=np.zeros(n); e=np.ones(n)
        M=np.stack([np.stack([ct,-st,o,e*DH_A[i]],1),np.stack([st*ca,ct*ca,-sa*e,-sa*DH_D[i]*e],1),np.stack([st*sa,ct*sa,ca*e,ca*DH_D[i]*e],1),np.stack([o,o,o,e],1)],1); T=T@M; out.append(T)
    return np.stack(out,1)
def joint_track(rob,side):
    q=np.asarray(rob['joints_'+side],float); n=len(q); f=np.clip(np.arange(n)+CAL['frame_shift'],0,n-1); return np.stack([np.interp(f,np.arange(n),q[:,k]) for k in range(6)],1)
def slerp(R,f):
    from scipy.spatial.transform import Rotation as Ro, Slerp
    return Slerp(np.arange(len(R)),Ro.from_matrix(R))(f).as_matrix()
def hand_poses(rob,side):
    """hand pose in the world (= base of the right arm) at each video frame; the camera lags the log by frame_shift"""
    h=np.asarray(rob['hand_'+side],float); n=len(h); f=np.clip(np.arange(n)+CAL['frame_shift'],0,n-1)
    R=slerp(rob['hand_rot_'+side],f) if n>1 else np.asarray(rob['hand_rot_'+side],float); g=np.arange(n)
    p=np.stack([np.interp(f,g,h[:,k]) for k in range(3)],1)
    q=joint_track(rob,side); A,B=fk(q)[:,5],fk(q+np.r_[0,CAL['joint_zero_'+side],0])[:,5]     # small correction for the joint zeros
    R=B[:,:3,:3]@np.swapaxes(A[:,:3,:3],1,2)@R; p=p+B[:,:3,3]-A[:,:3,3]
    if side=='left': A,b=CAL['left_base_R'],CAL['left_base_t']; R=A@R; p=p@A.T+b
    return R,p
def tines(side,p):
    """rest geometry in the hand frame: ferrule top, root, tip of each tine (rows x cols, 3)"""
    H1,H2,B1,B2,T1,T2=CAL['brush_'+side]; s=side[0].upper(); u=.5+p['wid_'+s]*(np.linspace(0,1,p['cols'])[:,None]-.5)
    n=np.cross(H2-H1,(T1+T2-B1-B2)/2); n/=np.linalg.norm(n); n=n*CAL_N[side]
    mid=lambda a,b:a+u*(b-a); H,B=mid(H1,H2),mid(B1,B2); T=T1+(.5+p['twid_'+s]*(u-.5)+p['tdu_'+s]/np.linalg.norm(T2-T1))*(T2-T1); w=(B2-B1)/np.linalg.norm(B2-B1)*p['du_'+s]; H,B,T=H+w,B+w,T+w; T=B+(T-B)*p['len_'+s]
    k=n*p['skew_'+s]*(u-.5); B,T=B+.4*k,T+k
    q=np.linspace(0,1,p['rows']); c=.5*(p['thick']-p['thick_tip'])
    off=lambda th,o:np.concatenate([np.zeros_like(B)+n*(o+k*th+p['dn_'+s]) for k in q])
    rep=lambda a:np.tile(a,(p['rows'],1))
    return rep(H)+off(p['thick'],0),rep(B)+off(p['thick'],0),rep(T)+off(p['thick_tip'],c)
# the labelled brush outline is the face seen by the camera; the bristle pack lies behind it
CAL_N=dict(right=1.,left=1.)
def _signs():
    # reference grasp orientation: normal pointing away from the camera
    for s in SIDES:
        R,h=CAL['ref_'+s][:3],CAL['ref_'+s][3]
        H1,H2,B1,B2,T1,T2=CAL['brush_'+s]; n=np.cross(H2-H1,(T1+T2-B1-B2)/2); n/=np.linalg.norm(n)
        C=-CAL['cam_R'].T@CAL['cam_t']; CAL_N[s]=1. if ((R@n)@((R@((B1+B2)/2)+h)-C))>0 else -1.
_signs()

# ---------------------------------------------------------------- start state
def start_beads(mask,p):
    """beads that fill the first mask: a jittered lattice, relaxed until nothing overlaps"""
    from scipy.spatial import cKDTree
    rng=np.random.default_rng(p['seed']); a=2*p['r']*(1+p['gap']); ys,xs=np.nonzero(mask); S=4; z=ZT+p['r']
    W=unproject(np.stack([xs+.5,ys+.5],1).astype(float),z); lo,hi=W[:,:2].min(0)-.02,W[:,:2].max(0)+.02
    big=cv2.resize(mask.astype(np.uint8),None,fx=S,fy=S,interpolation=cv2.INTER_NEAREST)
    d=cv2.GaussianBlur((cv2.distanceTransform(big,cv2.DIST_L2,5)-cv2.distanceTransform(1-big,cv2.DIST_L2,5))/S,(0,0),2.); gy,gx=np.gradient(d,1/S)
    def look(X):
        uv,_=project(np.c_[X,np.full(len(X),z)]); q=np.clip((uv*S).astype(int),0,np.array(big.shape)[::-1]-1); return uv,d[q[:,1],q[:,0]],np.stack([gx[q[:,1],q[:,0]],gy[q[:,1],q[:,0]]],1)
    ny=int((hi[1]-lo[1])/(a*np.sqrt(3)/2)); nx=int((hi[0]-lo[0])/a); j,i=np.mgrid[:ny,:nx]
    X=np.stack([lo[0]+(i+.5*(j%2))*a,lo[1]+j*a*np.sqrt(3)/2],-1).reshape(-1,2); X=X+rng.normal(0,1,X.shape)*p['jitter']*p['r']
    X=X[look(X)[1]>=p['margin']]; rad=p['r']*(1+p['spread']*rng.uniform(-1,1,len(X)))
    for it in range(80):
        ij=cKDTree(X).query_pairs(2.4*p['r'],output_type='ndarray'); D=X[ij[:,0]]-X[ij[:,1]]; l=np.linalg.norm(D,axis=1)+1e-12; o=np.maximum(rad[ij].sum(1)*1.002-l,0)
        M=np.zeros_like(X); s=(o/l*.5)[:,None]*D; np.add.at(M,ij[:,0],s); np.add.at(M,ij[:,1],-s); X=X+M*.8
        uv,e,g=look(X); k=np.flatnonzero(e<p['margin'])
        if len(k):  # back inside the mask outline
            n=g[k]/(np.linalg.norm(g[k],axis=1,keepdims=True)+1e-9); X[k]=unproject(uv[k]+n*np.minimum(p['margin']-e[k],1.)[:,None],z)[:,:2]
        if it>20 and o.max()<.02*p['r']: break
    ij=cKDTree(X).query_pairs(2.4*p['r'],output_type='ndarray'); o=rad[ij].sum(1)-np.linalg.norm(X[ij[:,0]]-X[ij[:,1]],axis=1); keep=np.ones(len(X),bool)
    for k in np.argsort(-o):      # no room: leave out one bead of each pair that still overlaps
        if o[k]<.02*p['r']: break
        if keep[ij[k]].all(): keep[ij[k,1]]=False
    X,rad=X[keep],rad[keep]; return second_layer(np.c_[X,ZT+rad],rad,p,rng)
def second_layer(X,rad,p,rng):
    """p['top']*len(X) more beads that rest in random hollows between three beads of the first layer"""
    from scipy.spatial import Delaunay
    n2=int(round(p['top']*len(X))); q=p['r']*(1+p['spread']*rng.uniform(-1,1,n2)); tri=Delaunay(X[:,:2]).simplices; tri=tri[rng.permutation(len(tri))]; Y=np.zeros((n2,3)); k=0
    for t in tri:
        if k==n2: break
        a,b,c=X[t]; ra,rb,rc=rad[t]+q[k]; ex=b-a; d=np.linalg.norm(ex); ex=ex/d; i=ex@(c-a); ey=c-a-i*ex; j=np.linalg.norm(ey); ey=ey/(j+1e-12)     # centre that touches all three spheres
        if max(d,np.hypot(i,j),np.linalg.norm(c-b))>2.7*p['r'] or j<.8*p['r']: continue
        x=(ra*ra-rb*rb+d*d)/(2*d); y=(ra*ra-rc*rc+i*i+j*j)/(2*j)-i/j*x; h=ra*ra-x*x-y*y
        if h<=0: continue
        ez=np.cross(ex,ey); ez=ez*np.sign(ez[2]); P=a+x*ex+y*ey+np.sqrt(h)*ez
        if k and (np.linalg.norm(Y[:k]-P,axis=1)<q[:k]+q[k]).any(): continue
        if (np.linalg.norm(X-P,axis=1)<rad+q[k]-.02*p['r']).any(): continue
        Y[k]=P; k+=1
    return np.vstack([X,Y[:k]]),np.r_[rad,q[:k]]

# ---------------------------------------------------------------- physics
def simulate(rob,X,rad,p,lib=None):
    nf=len(rob['t']); tf=float(np.median(np.diff(rob['t']))) if nf>1 else .1; top,root,tip=[],[],[]
    for s in SIDES:
        R,h=hand_poses(rob,s); dz=np.array([0,0,p['dz_'+s[0].upper()]]); g=[np.einsum('fij,kj->fki',R,Q)+h[:,None]+dz for Q in tines(s,p)]; top.append(g[0]); root.append(g[1]); tip.append(g[2])
    top,root,tip=[np.ascontiguousarray(np.stack(a,1)) for a in (top,root,tip)]; nt=p['rows']*p['cols']
    m=p['rho']*4/3*np.pi*p['r']**3
    prm=np.array([ZT,9.81,m,p['kn'],p['zeta'],p['mu_bb'],p['mu_bt'],p['mu_ti'],p['ktb'],p['k_tine'],p['c_tine'],p['mu_tip'],p['r_tine'],p['r_fer'],p['dt'],p['vsleep'],p['v_hc'],p['k_pack'],p['k_rad'],p['kappa'],p['layer']])
    X=np.ascontiguousarray(X,float); rad=np.ascontiguousarray(rad,float); out=np.zeros((nf,len(X),3)); ot=np.zeros((nf,2,nt,3)); st=np.zeros(4)
    (lib or LIB).simulate(_p(prm),nf,ctypes.c_double(tf),len(X),_p(X),_p(rad),2,p['cols'],p['rows'],_p(top),_p(root),_p(tip),_p(out),_p(ot),_p(st))
    return dict(x=out,rad=rad,top=top,root=root,rest=tip,tip=ot,stats=st)

def settle(rob,X,rad,p,sec=8.):
    """let the start pile come to rest under gravity before the first frame, with the brushes far above it"""
    n=int(sec*10); q={k:np.repeat(np.asarray(rob[k])[:1],n,0) for k in rob if k!='t'}; q['t']=np.arange(n)*.1
    for s in SIDES: q['hand_'+s]=q['hand_'+s]+np.array([0,0,1.])
    return simulate(q,X,rad,p)['x'][-1]

# ---------------------------------------------------------------- program
def main(inp,out,render):
    import scene
    os.makedirs(out,exist_ok=True); rob=dict(np.load(f'{inp}/robot.npz')); p=dict(P); first=cv2.imread(f'{inp}/first.png'); mask=cv2.imread(f'{inp}/mask_beads.png',0)>127
    X,rad=start_beads(scene.clean_mask(rob,mask,p),p); X=settle(rob,X,rad,p); r=simulate(rob,X,rad,p)
    M=scene.visible_beads(rob,r,p); np.savez_compressed(f'{out}/masks.npz',beads=M.astype(bool)); print('masks',M.shape,'beads',len(X),flush=True)
    if render:
        fps=10; scene.render_camera(rob,r,p,first,mask,f'{out}/camera.mp4',fps); scene.render_novel(rob,r,p,first,mask,f'{out}/novel.mp4',fps); print('videos written',flush=True)
if __name__=='__main__':
    a=[v for v in sys.argv[1:] if not v.startswith('--')]
    if len(a)!=2: sys.exit(__doc__)
    main(a[0],a[1],'--render' in sys.argv[1:])
