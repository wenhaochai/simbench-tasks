"""Scene model: calibration, arm kinematics, first-frame fit of the towel, physics call."""
import numpy as np, ctypes, os, json, subprocess, tempfile, cv2
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as Ro
HERE=os.path.dirname(os.path.abspath(__file__))
def _load():
    try: return ctypes.CDLL(HERE+'/engine.so')
    except OSError:
        so=os.path.join(tempfile.mkdtemp(),'engine.so')
        subprocess.check_call(['gcc','-O3','-ffast-math','-fPIC','-shared','-o',so,HERE+'/engine.c','-lm'])
        return ctypes.CDLL(so)
L=_load()
PAR=json.load(open(HERE+'/params.json'))
X=np.array(PAR['calib'])
W,H=640,480
# table frame: z up from the table, origin at the left base
_n=np.array([X[18],X[19],1.]);_n/=np.linalg.norm(_n)
_ax=np.cross(_n,[0,0,1.]);_s=np.linalg.norm(_ax)
G=Ro.from_rotvec(_ax/(_s+1e-15)*np.arcsin(_s)).as_matrix()
CAM_P=G@X[1:4]-[0,0,X[17]]; CAM_R=G@Ro.from_rotvec(X[4:7]).as_matrix()
F0,CX,CY,K1=X[0],320+X[20],240+X[21],X[16]
BASE={'left':(G,np.array([0,0,-X[17]])),'right':(G@Ro.from_rotvec(X[10:13]).as_matrix(),G@X[7:10]-[0,0,X[17]])}
class Cam:
    def __init__(s,R,p,f=F0,cx=CX,cy=CY,k=K1):s.R,s.p,s.f,s.cx,s.cy,s.k=R,p,f,cx,cy,k
    def proj(s,P):
        c=(P-s.p)@s.R;z=np.where(c[...,2]>.02,c[...,2],np.nan);n=c[...,:2]/z[...,None]
        r=np.minimum((n**2).sum(-1,keepdims=True),1.6);n=n*(1+s.k*r)
        return np.stack([s.cx+s.f*n[...,0],s.cy+s.f*n[...,1],1/z],-1)
    def unproj(s,uv,z=0.):
        m=(np.asarray(uv,float)-[s.cx,s.cy])/s.f;n=m
        for _ in range(12):n=m/(1+s.k*(n**2).sum(-1,keepdims=True))
        d=np.concatenate([n,np.ones(n.shape[:-1]+(1,))],-1)@s.R.T
        return s.p+d*((z-s.p[2])/d[...,2:])
CAM=Cam(CAM_R,CAM_P)
def _r(ax,q):
    c,s=np.cos(q),np.sin(q);o,l=np.zeros_like(q),np.ones_like(q)
    m={'x':[l,o,o,o,c,-s,o,s,c],'y':[c,o,s,o,l,o,-s,o,c],'z':[c,-s,o,s,c,o,o,o,l]}[ax]
    return np.stack(m,-1).reshape(q.shape+(3,3))
def fk(q,side):
    """frames (R,p) of links 0..6 and the hand in the table frame; q (n,6)"""
    B,b=BASE[side];n=len(q);A=np.broadcast_to(B,(n,3,3));p=np.broadcast_to(b,(n,3));out=[(A,p)]
    for ax,sg,k,off in (('z',1,0,[.02,0,.104]),('y',1,1,[-.264,0,0]),('y',-1,2,[.245,0,.06]),('y',-1,3,[.074,0,0]),('z',-1,4,[.17,0,0])):
        A=A@_r(ax,sg*q[:,k]);out.append((A,p));p=p+A@np.array(off)
    A=A@_r('x',q[:,5]);out.append((A,p))
    return out     # 0 base,1 shoulder,2 upper,3 fore,4 wrist,5 wrist2,6 hand
def bodies(P,g):
    """convex bodies of one gripper in the hand frame at closure g: list of planes (n, d)"""
    y0=P['gap']+P['open']*(1-g);w,k,th=P['tip_w'],P['taper'],P['fing_t'];c=np.hypot(1,k);t0,sl=P['tip_t'],P['slant'];cs=np.hypot(1,sl)
    fing=lambda s:[[0,-s,0,-y0],[0,s,0,y0+th],[sl/cs,s/cs,0,(y0+t0+sl*P['tip_x'])/cs],[-1,0,0,.10]]+[[np.cos(q),0,np.sin(q),(P['tip_x']-w)*np.cos(q)+w] for q in np.radians([-70,-35,0,35,70])]+[[k/c,0,1/c,(w+k*P['tip_x'])/c],[k/c,0,-1/c,(w+k*P['tip_x'])/c]]
    return [fing(1),fing(-1),[[1,0,0,-.095],[-1,0,0,.17],[0,1,0,.055],[0,-1,0,.055],[0,0,1,.03],[0,0,-1,.03]]]
class Traj:
    def __init__(s,rob):
        s.t=np.asarray(rob['t'],float);s.t=s.t-s.t[0];s.j={}
        for a in ('left','right'):
            s.j[a]=(np.asarray(rob['joints_'+a],float),np.clip(np.asarray(rob['gripper_'+a],float),0,1))
    def at(s,a,t):
        q,g=s.j[a]
        if len(s.t)<2:return np.repeat(q,len(t),0),np.repeat(g,len(t))
        return PchipInterpolator(s.t,q)(t),PchipInterpolator(s.t,g)(t)
def lift(P,A,p,g):
    """arm compliance: the fingers cannot be pushed into the table; the hand gives way upwards"""
    lo=np.full(len(p),1e9)
    for sy in (1,-1):
        for yy in (0,P['tip_t']):
            y=sy*(P['gap']+P['open']*(1-g)+yy)
            lo=np.minimum(lo,p[:,2]+A[:,2,0]*(P['tip_x']-P['tip_w'])+A[:,2,1]*y-P['tip_w'])
    p=p.copy();p[:,2]+=np.maximum(0,P['clear']-lo);return p
def init_cloth(mask,h):
    """flat towel on the table whose outline is that of the towel in the first frame"""
    m=(mask>0).astype(np.uint8);cn,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    c=max(cn,key=cv2.contourArea)[:,0].astype(float)
    ctr=c.mean(0);c=c+(c-ctr)/np.linalg.norm(c-ctr,axis=1)[:,None]*.5
    w=CAM.unproj(c)[:,:2]
    (cx,cy),(a,b),ang=cv2.minAreaRect(w.astype(np.float32));ang=np.radians(ang)
    e=np.array([np.cos(ang),np.sin(ang)]);f=np.array([-e[1],e[0]])
    # u axis: along the image right (= -y of the table)
    if abs(e[1])<abs(f[1]):e,f,a,b=f,e,b,a
    if e[1]>0:e=-e
    if f[0]>0:f=-f          # v axis: towards the robot (image down)
    d=w-[cx,cy];u,v=d@e/(a/2),d@f/(b/2)
    k=[int(np.argmax(su*u+sv*v)) for su,sv in ((-1,-1),(1,-1),(1,1),(-1,1))]
    def arc(i,j):
        n=len(w);fwd=[(i+q)%n for q in range((j-i)%n+1)];bwd=[(i-q)%n for q in range((i-j)%n+1)]
        p=w[fwd if len(fwd)<len(bwd) else bwd]
        if len(p)>12:
            pp=np.vstack([np.repeat(p[:1],4,0),p,np.repeat(p[-1:],4,0)]);q=np.stack([np.convolve(pp[:,z],np.ones(9)/9,'valid') for z in (0,1)],1);q[0],q[-1]=p[0],p[-1];p=q
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];return p,s/s[-1]
    T,R_,B,L_=arc(k[0],k[1]),arc(k[1],k[2]),arc(k[3],k[2]),arc(k[0],k[3])
    ln=lambda q:np.linalg.norm(np.diff(q[0],axis=0),axis=1).sum()
    nx=int(round((ln(T)+ln(B))/2/h))+1;ny=int(round((ln(L_)+ln(R_))/2/h))+1
    s,t=np.linspace(0,1,nx),np.linspace(0,1,ny);ev=lambda q,s:np.stack([np.interp(s,q[1],q[0][:,z]) for z in (0,1)],1)
    t_,b_,l_,r_=ev(T,s),ev(B,s),ev(L_,t),ev(R_,t);S,TT=s[None,:,None],t[:,None,None]
    P=(1-TT)*t_[None]+TT*b_[None]+(1-S)*l_[:,None]+S*r_[:,None]-((1-S)*(1-TT)*t_[0]+S*(1-TT)*t_[-1]+(1-S)*TT*b_[0]+S*TT*b_[-1])
    return np.concatenate([P,np.zeros((ny,nx,1))],-1)
class Par(ctypes.Structure):_fields_=[(k,ctypes.c_double) for k in 'dt thick mu_table mu_finger mu_self kst_c ksh_c kb_c drag dself maxpush cap_table keep visc dmax maxself mu_out pmass grip_f grip_v'.split()]
MAXP=24
def dp(a):return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
def ip(a):return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
def simulate(rob,mask,P=None,force=False):
    P={**PAR['phys'],**(P or {})};tr=Traj(rob);nf=len(tr.t);fd=(tr.t[-1]/(nf-1)) if nf>1 else .1
    sub=max(1,int(round(fd*P['rate'])));dt=fd/sub;ns=(nf-1)*sub+1;t=np.interp(np.arange(ns)/sub,np.arange(nf),tr.t)
    x0=init_cloth(mask,P['h']);ny,nx=x0.shape[:2];x0=x0.copy();x0[...,2]=P['thick']/2
    # a finger body is one convex body per finger; closing moves it, so the planes stay fixed and the pose slides in y
    pl=np.zeros((6,MAXP,4));npl=np.zeros(6,np.int32);pose=np.zeros((ns,6,12))
    for ai,a in enumerate(('left','right')):
        q,g=tr.at(a,t);A,p=fk(q,a)[-1];p=lift(P,A,p,g)
        for b,(bd,s) in enumerate(zip(bodies(P,1.),(1,-1,0))):
            i=ai*3+b;pl[i,:len(bd)]=bd;npl[i]=len(bd);pl[i,-1]=[-.13,0,0,.075] if s==0 else [-.045,s*(P['gap']+.007),0,.066]
            pose[:,i,:9]=A.reshape(-1,9);pose[:,i,9:]=p+A[:,:,1]*(s*P['open']*(1-g))[:,None]
    # compliance x/(dt^2) terms; particle mass from areal density
    m=P['rho']*P['h']**2
    par=Par(dt,P['thick'],P['mu_table'],P['mu_finger'],P['mu_self'],m/(P['k_stretch']*dt*dt),m/(P['k_shear']*dt*dt),m*P['h']**2/(P['bend_D']*dt*dt),P['drag'],P['dself'],P['maxpush'],P['maxpush'],P['keep'],P['visc'],P['dmax'],P['maxself'],P['mu_out'],m,P['grip_f'],P['grip_v'])
    out=np.zeros((nf,ny,nx,3));ff=np.zeros((nf,6,3))
    pl=np.ascontiguousarray(pl);pose=np.ascontiguousarray(pose);xx=np.ascontiguousarray(x0)
    L.simulate(ctypes.byref(par),nx,ny,dp(xx),6,ip(npl),dp(pl),ns,dp(pose),sub,dp(out),dp(ff))
    return (out,ff*m) if force else out
def quads(ny,nx):
    i=np.arange(nx*ny).reshape(ny,nx);a,b,c,d=i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]
    return np.concatenate([np.stack([a,b,c],-1).reshape(-1,3),np.stack([a,c,d],-1).reshape(-1,3)])
class Buf:
    def __init__(s,w=W,h=H,na=6):s.w,s.h,s.na=w,h,na;s.z=np.zeros((h,w),np.float32);s.a=np.zeros((h,w,na),np.float32);s.i=np.zeros((h,w),np.int32)
    def draw(s,V,A,ids):
        ok=np.isfinite(V).all((1,2));V=np.ascontiguousarray(V[ok],float);A=np.ascontiguousarray(A[ok],np.float32);ids=np.ascontiguousarray(ids[ok],np.int32)
        fp=ctypes.POINTER(ctypes.c_float)
        L.raster(s.w,s.h,len(V),dp(V),s.na,A.ctypes.data_as(fp),ip(ids),s.z.ctypes.data_as(fp),s.a.ctypes.data_as(fp),ip(s.i))
