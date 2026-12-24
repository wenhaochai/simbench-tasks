#!/usr/bin/env python
"""python sim.py IN OUT [--render]   -- see NOTES.md"""
import os,sys
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import ctypes,subprocess,tempfile,numpy as np,cv2
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);sys.dont_write_bytecode=True
import scene as sc
cv2.setNumThreads(1)
def lib(name):
    try: return ctypes.CDLL(f'{HERE}/{name}.so')
    except OSError:
        o=tempfile.mkdtemp()+f'/{name}.so';subprocess.check_call(['gcc','-O3','-ffast-math','-shared','-fPIC',f'{HERE}/{name}.c','-o',o,'-lm']);return ctypes.CDLL(o)
DEM,RAS=lib('dem'),lib('raster')
P0=dict(r=0.003318,kn=1e5,cn=180.,kt=4e4,mut=0.1025,mub=0.274,mubr=1.96,mutt=0.7545,kb=198.2,cb=13.94,ka=6.166e+04,mt=2,rb=0.004739,kc=2.69e+04,
        fill=1.299,edge=-0.6581,thick=0.009519,rs=1.161,thr=.4,dlag=-0.3424,tipl=-0.003155,tipr=-0.0004765,ztab=0.00351,seed=0)
NW,NL,SUB,SPF=24,3,10,14;DT=.1/SUB/SPF
def ptr(a): return a.ctypes.data_as(ctypes.c_void_p)
def tufts(side,P):
    """bristle tufts in the hand frame: roots on the ferrule edge, rest direction to the bristle tip line"""
    A=sc.BRUSH[side];_,_,_,w,n=sc.brush_frame(side);s=(np.arange(NW)+.5)/NW;R=[];D=[];n0=n*P['tipl' if side=='left' else 'tipr']
    for l in np.linspace(-1,1,NL):
        b=A[2]+s[:,None]*(A[3]-A[2])+n*l*P['thick'];a=A[0]+s[:,None]*(A[1]-A[0])+n*l*P['thick']*.6+n0
        R.append(b);D.append(a-b)
    return np.concatenate(R),np.concatenate(D)
def start(mask,cam,P):
    """fit the bead layer to the first frame: a jittered close packing over the red area, extra beads on top"""
    r=P['r'];rng=np.random.default_rng(P['seed']);w=cam.unproj(np.argwhere(mask)[:,::-1].astype(float),r)
    lo,hi=w[:,:2].min(0)-.01,w[:,:2].max(0)+.01;d=2*r*1.03;g=[]
    for j in range(int((hi[1]-lo[1])/(d*.866))+1):
        x=np.arange(lo[0]+(j%2)*d/2,hi[0],d);g.append(np.c_[x,np.full(len(x),lo[1]+j*d*.866)])
    g=np.concatenate(g);dist=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)-cv2.distanceTransform(1-mask.astype(np.uint8),cv2.DIST_L2,5)
    def inside(q,z,e):
        u=np.round(cam.proj(np.c_[q,np.full(len(q),z)])[:,:2]).astype(int);ok=((u>=0)&(u<224)).all(1);u=np.clip(u,0,223);return ok&(dist[u[:,1],u[:,0]]>e)
    a=g[inside(g,r,P['edge'])];n=len(a);a=a+rng.uniform(-.02,.02,a.shape)*r;X=[np.c_[a,np.full(n,r)]];k=P['fill']-1
    if k<0: X[0]=X[0][rng.random(n)<P['fill']]
    z=r;lay=0
    while k>1e-6:
        lay+=1;z+=1.65*r;q=g+np.array([d/2,d*.2887])*(lay%2);q=q[inside(q,z,P['edge']+2)];q=q[rng.random(len(q))<min(k,1)];X.append(np.c_[q,np.full(len(q),z)]);k-=1
    return np.concatenate(X)
def simulate(IN,P=None,mask=None):
    P={**P0,**(P or {})};z=np.load(f'{IN}/robot.npz');T=len(z['t']);cam=sc.Cam()
    mask=cv2.imread(f'{IN}/mask_beads.png',0)>127
    if mask.sum()<5: mask=np.zeros((224,224),bool);mask[100:102,100:102]=1
    M={s:sc.Motion(z,s,P['dlag']) for s in('left','right')}
    # red pixels on the brush itself (its ferrule print) are not beads
    pt=Painter(cam,1,False);pt.begin();draw_robot(pt,M,0,None,P);pt.flush();clean=mask&(cv2.dilate((pt.id==2).astype(np.uint8),np.ones((3,3)))==0)
    if clean.sum()>.5*mask.sum(): mask=clean
    x=start(mask,cam,P);n=len(x);v=np.zeros_like(x);xt=np.zeros((n,2));nn=np.zeros(n,np.int32);nb=np.zeros((n,64),np.int32);xi=np.zeros((n,64,3));sl=np.zeros(n,np.int32)
    loc=[(s,)+tufts(s,P) for s in('left','right')];nt=sum(len(l[1]) for l in loc)
    par=np.array([P[k] for k in('r','kn','cn','kt','mut','mub','mubr','mutt','kb','cb','ka','mt','rb','kc')]+[.5*np.sqrt(P['kc']*P['mt']),NW,NL],float)
    def traj(fr):
        R=[];D=[]
        for s,r,d in loc: p,Q=M[s].pose(fr);R.append(p[:,None]-[0,0,P['ztab']]+np.einsum('tij,nj->tni',Q,r));D.append(np.einsum('tij,nj->tni',Q,d))
        return np.ascontiguousarray(np.concatenate(R,1)),np.ascontiguousarray(np.concatenate(D,1))
    R,D=traj(np.zeros(SUB+1));tx=(R[0]+D[0]).copy();tv=np.zeros_like(tx);cd=ctypes.c_double
    def adv(R,D): DEM.dem_run(n,*map(ptr,(x,v,xt,nn,nb,xi,sl)),nt,ptr(tx),ptr(tv),ptr(R),ptr(D),SUB,SPF,cd(DT),ptr(par))
    for _ in range(3): adv(R,D)          # settle under gravity
    X=[x.copy()];B=[tx.copy()]
    for i in range(T-1):
        R,D=traj(np.linspace(i,i+1,SUB+1));adv(R,D);X.append(x.copy());B.append(tx.copy())
    return P,np.array(X),np.array(B),M,cam
# ---------------- drawing ----------------
LIGHT=np.array([.25,.15,.95]);LIGHT/=np.linalg.norm(LIGHT)
class Painter:
    def __init__(s,cam,ss,colour): s.cam,s.ss,s.W,s.colour=cam,ss,cam.size*ss,colour;s.T=[];s.C=[];s.I=[]
    def begin(s,bg=None):
        s.z=np.full((s.W,s.W),1e6,np.float32);s.id=np.zeros((s.W,s.W),np.uint8);s.rgb=None if not s.colour else (bg.copy() if bg is not None else np.zeros((s.W,s.W,3),np.float32));s.T=[];s.C=[];s.I=[]
    def mesh(s,V,f,col,i,shade=.62):
        if s.colour:
            n=np.cross(V[f[:,1]]-V[f[:,0]],V[f[:,2]]-V[f[:,0]]);n/=np.linalg.norm(n,axis=1)[:,None]+1e-12
            vd=-s.cam.T@s.cam.R-V[f].mean(1);n*=np.sign((n*vd).sum(1))[:,None]
            k=(shade+(1.02-shade)*np.maximum(n@LIGHT,0)) if shade else np.ones(len(f));c=np.asarray(col,float)
            c=c[f] if c.ndim==2 else np.broadcast_to(c,(len(f),3,3));s.C.append((c*k[:,None,None]).astype(np.float32))
        s.T.append(s.cam.proj(V,s.ss)[f].reshape(-1,9));s.I.append(np.full(len(f),i,np.uint8))
    def flush(s):
        if not s.T: return
        t=np.ascontiguousarray(np.concatenate(s.T));c=np.ascontiguousarray(np.concatenate(s.C)) if s.colour else None;i=np.concatenate(s.I)
        RAS.tris(s.W,s.W,ptr(s.z),ptr(s.rgb) if s.colour else None,ptr(s.id),len(t),ptr(t),ptr(c) if s.colour else None,ptr(i));s.T=[];s.C=[];s.I=[]
    def beads(s,X,r,col=None):
        q=np.ascontiguousarray(s.cam.proj(X,s.ss));rx=r*s.cam.f*s.ss/np.maximum(q[:,2],.03);ry=rx*s.cam.asp
        RAS.beads(s.W,s.W,ptr(s.z),ptr(s.rgb) if s.colour else None,ptr(s.id),len(X),ptr(q),ptr(rx),ptr(np.ascontiguousarray(ry)),ctypes.c_double(r),ptr(col) if s.colour else None,1)
MESH={s:(sc.hand_mesh(s),sc.brush_mesh(s)) for s in('left','right')}
def draw_robot(pt,M,i,tips,P,full=True):
    """arms, brushes and the simulated (bent) bristles at video frame i"""
    k=0
    for s in('left','right'):
        p,Q=M[s].pose(i);p,Q=p[0],Q[0]
        for grp,sh in zip(MESH[s],(.62,.88)):
            for V,f,c in grp: pt.mesh(V@Q.T+p,f,c,2,sh)
        for V,f,c in sc.arm_mesh(sc.fk(M[s].joints(i),s)): pt.mesh(V,f,c,2)
        r,d=tufts(s,P);m=len(r);R=(r@Q.T+p).reshape(NL,NW,3);X=((r+d)@Q.T+p if tips is None else tips[k:k+m]+[0,0,P['ztab']]).reshape(NL,NW,3);k+=m
        # extend the outer tufts to the brush edge
        e=lambda A:np.concatenate([A[:,:1]*1.5-A[:,1:2]*.5,A,A[:,-1:]*1.5-A[:,-2:-1]*.5],1)
        R,X=e(R),e(X);nw=NW+2;c0=np.array((255,238,196) if s=='left' else (252,248,246),float);j=np.arange(nw)
        for l in range(NL):
            V=np.r_[R[l],X[l]];a=j[:-1];f=np.r_[np.c_[a,a+1,a+nw],np.c_[a+1,a+nw+1,a+nw]]
            tone=(1+.05*np.sin(j*2.4+l))[:,None];pt.mesh(V,f,np.r_[c0*tone*.97,c0*tone*1.04],2,.9)
        for l in range(NL-1):
            for A in (np.r_[X[l],X[l+1]],): a=j[:-1];pt.mesh(A,np.r_[np.c_[a,a+1,a+nw],np.c_[a+1,a+nw+1,a+nw]],c0,2,.9)
            for q in(0,-1): pt.mesh(np.array([R[l,q],X[l,q],R[l+1,q],X[l+1,q]]),np.array([[0,1,2],[1,3,2]]),c0*.95,2,.9)
def silhouettes(res,frames=None):
    P,X,B,M,cam=res;ss=3;pt=Painter(cam,ss,False);out=[];g=[0,0,P['ztab']]
    for i in (range(len(X)) if frames is None else frames):
        pt.begin();draw_robot(pt,M,i,B[i],P);pt.flush();pt.beads(X[i]+g,P['r']*P['rs'])
        a=cv2.resize((pt.id==1).astype(np.float32),(224,224),interpolation=cv2.INTER_AREA)
        a=cv2.GaussianBlur(a,(3,3),.6);out.append(a>P['thr'])
    return np.array(out)
def main():
    IN,OUT=sys.argv[1:3];os.makedirs(OUT,exist_ok=True)
    res=simulate(IN);m=silhouettes(res);np.savez_compressed(f'{OUT}/masks.npz',beads=m)
    if '--render' in sys.argv[3:]:
        import render;render.videos(IN,OUT,res)
if __name__=='__main__': main()
