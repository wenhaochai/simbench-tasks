"""Camera, robot model (SO-100 kinematics), rope + nut model, start-state fit."""
import os,json,numpy as np,cv2
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
HERE=os.path.dirname(os.path.abspath(__file__))
C=json.load(open(os.path.join(HERE,'calib.json')))
RM=R.from_rotvec(C['rvec']).as_matrix();TV=np.array(C['t']);CAM=-RM.T@TV
ZT=C['paper'][3]
def proj(P):
    X=np.asarray(P)@RM.T+TV;z=X[...,2:];u=X[...,:2]/z;r2=(u**2).sum(-1,keepdims=True)
    return C['f']*u*(1+C['k1']*r2+C['k2']*r2**2)+[C['cx'],C['cy']],z[...,0]
def undist(p):
    d=(np.asarray(p,float)-[C['cx'],C['cy']])/C['f'];u=d.copy()
    for _ in range(12):
        r2=(u**2).sum(-1,keepdims=True);u=d/(1+C['k1']*r2+C['k2']*r2**2)
    return u
def rays(p):
    u=undist(p);d=np.concatenate([u,np.ones(u.shape[:-1]+(1,))],-1)@RM
    return d/np.linalg.norm(d,axis=-1,keepdims=True)
def ground(p,z):
    d=rays(p);return CAM+d*((z-CAM[2])/d[...,2:])

# ---------- tunable physical parameters (metres, kg, N) ----------
P=dict(N=24,L=.198,a1=.022,a2=.047,b1=.045,b2=.020,  # knot places: a1,a2 from end A; b1,b2 from end B
 r=.0028,rk=.0064,rk1=.0060,rt=.0052,nut_h=.0050,nut_o=.0096,nut_i=.0044,
 m_rope=.006,m_knot=.0012,m_nut=.004,k=.003,c=.0003,rest=.5,
 mu_table=.45,mu_roll=.0005,mu_grip=1.2,squeeze=6.,jaw_kp=2.,jaw_f=.6,grip_tc=.006,dt=.001,
 dz=0.,finger_w=.0065)
P.update(json.load(open(os.path.join(HERE,'params.json'))) if os.path.exists(os.path.join(HERE,'params.json')) else {})
if os.environ.get('SIMP'):P.update(json.loads(os.environ['SIMP']))

# ---------- rope start ----------
def zprof(s,sn,p):
    z=np.full_like(s,p['r'])
    def up(c,h,w,sl=.30):
        return h-sl*np.maximum(0,abs(s-c)-w)
    for c,h in knots(p): z=np.maximum(z,up(c,h,.002))
    z=np.maximum(z,up(sn,p['nut_o']-(p['nut_i']-p['r']),p['nut_h']))
    return z+ZT
def knots(p): return [(p['a1'],p['rk1']),(p['a2'],p['rk']),(p['L']-p['b1'],p['rk']),(p['L']-p['b2'],p['rk1'])]
KC=8
def curve(q,p,n=48):
    s=np.linspace(0,p['L'],n+1);h=np.interp((s[1:]+s[:-1])/2,np.linspace(0,p['L'],KC),q[2:2+KC])
    z=zprof(s,q[2+KC],p);dz=np.diff(z);l=p['L']/n;c=np.sqrt(np.maximum(l*l-dz**2,1e-9))
    i0=n//2;xy=np.c_[c*np.cos(h),c*np.sin(h)].cumsum(0);xy=np.r_[[[0,0]],xy];xy=xy-xy[i0]+q[:2]
    return s,np.c_[xy,z]
def nut_frame(s,X,sn):
    c=np.array([np.interp(sn,s,X[:,i]) for i in range(3)]);a=np.array([np.interp(min(sn+.004,s[-1]),s,X[:,i])-np.interp(max(sn-.004,0),s,X[:,i]) for i in range(3)])
    a/=np.linalg.norm(a);y=np.cross([0,0,1],a);y/=np.linalg.norm(y);z=np.cross(a,y);return c,np.array([a,y,z]).T
def draw(q,p,sc=1.):
    """quick silhouette of a rope lying free on the table: (rope+nut, nut)"""
    s,X=curve(q,p);u,d=proj(X);u=u*sc;px=C['f']*sc/d
    m=np.zeros((int(480*sc),int(640*sc)),np.uint8);S=16
    I=lambda a:tuple(int(v) for v in np.round(np.asarray(a)*S))
    rad=np.full(len(s),p['r']);L=p['L']
    rad[(s<.012)|(s>L-.012)]=p['rt']
    for i in range(len(s)-1):
        e=u[i+1]-u[i];e=np.array([-e[1],e[0]])/max(np.hypot(*e),1e-6)*rad[i]
        cv2.fillConvexPoly(m,np.round(np.array([u[i]+e*px[i],u[i+1]+e*px[i+1],u[i+1]-e*px[i+1],u[i]-e*px[i]])*S).astype(np.int32),255,cv2.LINE_AA,4)
    for i in (0,len(s)-1): cv2.circle(m,I(u[i]),int(rad[i]*px[i]*S),255,-1,cv2.LINE_AA,4)
    for c,r in knots(p):
        v=np.array([np.interp(c,s,u[:,k]) for k in (0,1)]);cv2.circle(m,I(v),int(r*np.interp(c,s,px)*S),255,-1,cv2.LINE_AA,4)
    c,M=nut_frame(s,X,q[2+KC]);a=np.arange(6)*np.pi/3+np.pi/6;ro=p['nut_o']/np.cos(np.pi/6)
    c=c.copy();c[2]=ZT+p['nut_o']
    H=np.array([[h,ro*np.sin(b),ro*np.cos(b)] for h in (-p['nut_h'],p['nut_h']) for b in a])@M.T+c
    b=np.zeros_like(m);h=cv2.convexHull((proj(H)[0]*sc*S).astype(np.float32)).astype(np.int32);cv2.fillConvexPoly(b,h,255,cv2.LINE_AA,4)
    return np.maximum(m,b),b
def centreline(mask):
    m=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8));n,l,st,_=cv2.connectedComponentsWithStats(m)
    m=(l==1+st[1:,4].argmax())
    def geo(seed):
        D=np.full(m.shape,-1);cur=np.zeros(m.shape,np.uint8);cur[seed]=1;k=0;K1=np.ones((3,3),np.uint8);K2=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3));mu=m.astype(np.uint8)
        while 1:
            new=(cur>0)&(D<0)
            if not new.any():break
            D[new]=k;k+=1;cur=cv2.dilate(cur,K1 if k%2 else K2)&mu
        return D
    ys,xs=np.nonzero(m);D=geo((ys[0],xs[0]));a=np.unravel_index(D.argmax(),D.shape);D=geo(a);mx=D.max()
    return np.array([[*(lambda t:(t[1].mean(),t[0].mean()))(np.nonzero((D>=k)&(D<k+4)))] for k in range(0,mx-2,4)])
def fit_start(img,mask,p,verbose=0,both=False,hook=None,deadline=None):
    mask=(mask>0).astype(np.uint8)*255;hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    yel=((hsv[...,1]>55)&(hsv[...,0]>18)&(hsv[...,0]<40));dark=((hsv[...,2]<105)&~yel&(mask>0)).astype(np.uint8)*255
    dark=cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,l,st,ce=cv2.connectedComponentsWithStats(dark);i=1+st[1:,4].argmax() if n>1 else 0
    # rope tip can also be a separate blob (nut not labelled): add dark hull
    nb=((l==i)*255).astype(np.uint8);h=cv2.convexHull(np.argwhere(nb>0)[:,::-1].astype(np.int32));nb=cv2.fillConvexPoly(nb*0,h,255)
    full=np.maximum(mask,nb)
    def W(m):
        q=cv2.resize(m,(160,120),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        return np.concatenate([(cv2.GaussianBlur(q,(0,0),g)*w).ravel() for g,w in ((.7,1),(2.3,1.5))])
    half=lambda m:cv2.resize(m,(320,240),interpolation=cv2.INTER_AREA);T=np.r_[W(half(full)),W(half(nb))*.7]
    cl=centreline(full);X=ground(cl,ZT+.005)[:,:2]
    X=np.array([np.convolve(np.pad(X[:,i],3,'edge'),np.ones(7)/7,'valid') for i in (0,1)]).T
    nc=np.array(ce[i]);out=[]
    for flip in (0,1):
        Y=X[::-1] if flip else X;c=cl[::-1] if flip else cl
        s=np.r_[0,np.linalg.norm(np.diff(Y,axis=0),axis=1).cumsum()];s=s/s[-1]*p['L']
        sk=np.linspace(0,p['L'],KC);d=.012
        g=lambda t:np.array([np.interp(t,s,Y[:,i]) for i in (0,1)]).T
        v=g(np.minimum(sk+d,p['L']))-g(np.maximum(sk-d,0));h=np.unwrap(np.arctan2(v[:,1],v[:,0]))
        sn=np.clip(np.interp(np.linalg.norm(c-nc,axis=1).argmin(),np.arange(len(s)),s),p['a2']+.012,p['L']-p['b1']-.012)
        q0=np.r_[g(p['L']/2),h,sn]
        lo,hi=p['a2']+.011,p['L']-p['b1']-.011
        def res(q,p=p):
            lo,hi=p['a2']+.011,p['L']-p['b1']-.011;q=q.copy();e=max(0,q[-1]-hi)+max(0,lo-q[-1]);q[-1]=np.clip(q[-1],lo,hi)
            m,b=draw(q,p,.5);return np.r_[np.r_[W(m),W(b)*.7]-T,np.diff(q[2:2+KC],2)*p.get('smooth',.8),e*400]
        if hook is not None: hook.append(res)
        best=None
        for w in (0,.25,-.25):
            if w and deadline and __import__('time').time()>deadline:break
            qq=q0.copy();qq[2:2+KC]+=w*np.linspace(-1,1,KC)
            r=least_squares(res,qq,x_scale=np.r_[.01,.01,np.full(KC,.2),.01],diff_step=np.r_[.002,.002,np.full(KC,.01),.01],max_nfev=30)
            if best is None or r.cost<best.cost:best=r
        q=best.x.copy();q[-1]=np.clip(q[-1],lo,hi);out.append((best.cost,q))
        if verbose:print('start fit',flip,round(best.cost,2),q.round(3))
    out.sort(key=lambda a:a[0]);return out if both else out[0][1]
