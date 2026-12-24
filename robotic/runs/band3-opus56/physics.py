"""Start state from the first frame, material, and the call of the C ribbon engine (all in the board frame)."""
import numpy as np,cv2,ctypes
from scipy.spatial import ConvexHull
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
import geom as G
PAR=dict(N=60,M=3,W=.0125,lam=.009,EA=6.,kw=300.,ks=120.,B=2.5e-6,cd=.004,drag=3.,kn=1500.,kt=800.,cn=.02,ct=.01,muf=.5,mup=.35,mug=.9,muw=.3,h=.0006,rho=1.,pre=0.,lean=1.,sub=12,GJr=1.5,Bf=0.,tau=.5,CL=1.35,jl=0.,je=0.,jw=0.,tx=0.,ty=0.,tz=0.)
import json,os
_f=os.path.join(G.HERE,'material.json')
if os.path.exists(_f): PAR.update(json.load(open(_f)))      # fitted values
def backproject(uv,z):
    R,t,f,k1,k2=G.CAM[:5];d=(np.atleast_2d(uv)-[320,240])/f;x=d.copy();z=np.broadcast_to(z,len(d))
    for _ in range(30): r=(x**2).sum(1,keepdims=True);x=d/(1+k1*r+k2*r*r)
    w=np.c_[x,np.ones(len(x))]@R;return t+w*((z-t[2])/w[:,2])[:,None]
def bridge(m,first):
    """the arm hides part of the ring in the first frame: join the two cut ends by a smooth curve behind the arm"""
    h=cv2.cvtColor(first,cv2.COLOR_BGR2HSV);pur=((h[...,0]>112)&(h[...,0]<140)&(h[...,1]>110)&(h[...,2]>90)).astype(np.uint8)
    pur=cv2.morphologyEx(pur,cv2.MORPH_CLOSE,np.ones((25,25),np.uint8));near=(cv2.dilate(pur,np.ones((9,9),np.uint8))>0)&(m>0)
    n,l,st,c=cv2.connectedComponentsWithStats(cv2.dilate(near.astype(np.uint8),np.ones((5,5),np.uint8)))
    if n<3: return m
    a,b=1+np.argsort(-st[1:,4])[:2];q=np.argwhere(m>0)[:,::-1].astype(float);e=[]
    for i in (a,b):
        nn,lb=cv2.connectedComponents(m);d=np.linalg.norm(q-c[i],axis=1);f=q[(d>12)&(d<26)].mean(0);t=c[i]-f;e.append((c[i],t/np.linalg.norm(t)))
    (p0,t0),(p1,t1)=e;L=np.linalg.norm(p1-p0);u=np.linspace(0,1,40)[:,None]
    B=(1-u)**3*p0+3*u*(1-u)**2*(p0+t0*L*.45)+3*u*u*(1-u)*(p1+t1*L*.45)+u**3*p1
    m=m.copy();cv2.polylines(m,[np.round(B).astype(np.int32)],False,1,6);return m
def holes_of(c):
    n,lab,st,_=cv2.connectedComponentsWithStats(1-c,connectivity=4)
    return lab,st,[i for i in range(1,n) if st[i,0]>0 and st[i,1]>0 and st[i,0]+st[i,2]<640 and st[i,1]+st[i,3]<480 and st[i,4]>1500]
def loop_from_mask(mask,first):
    """centre line (px) and visible width of the ring in the first frame"""
    m=(mask>127).astype(np.uint8)
    if not holes_of(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)))[2]: m=bridge(m,first)
    for k in (0,3,7,11,17,25,35,51,75):
        c=m if k==0 else cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
        lab,st,holes=holes_of(c)
        if holes: break
    else: raise RuntimeError('no loop in mask')
    hole=lab==max(holes,key=lambda i:st[i,4])
    # remove frayed threads
    n2,l2,s2,_=cv2.connectedComponentsWithStats(c,connectivity=8);b=(l2==1+np.argmax(s2[1:,4])).astype(np.uint8);b=((b>0)&~hole).astype(np.uint8)
    sol=((b>0)|hole).astype(np.uint8);cs,_=cv2.findContours(sol,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);sol[:]=0;cv2.drawContours(sol,[max(cs,key=cv2.contourArea)],-1,1,-1)
    E=lambda k:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    sol=cv2.morphologyEx(sol,cv2.MORPH_OPEN,E(15));hol=cv2.morphologyEx((hole&(sol>0)).astype(np.uint8),cv2.MORPH_CLOSE,E(15))&sol
    do=cv2.distanceTransform(sol,cv2.DIST_L2,5);di=cv2.distanceTransform(1-hol,cv2.DIST_L2,5)
    s=(do-di)  # >0 nearer to the hole
    cs,_=cv2.findContours(((s>0)|(hol>0)).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);p=max(cs,key=cv2.contourArea)[:,0].astype(float)
    p=gaussian_filter1d(p,5,axis=0,mode='wrap');q=np.round(p).astype(int);w=(do+di)[q[:,1],q[:,0]]
    return p,gaussian_filter1d(w,7,mode='wrap')
def resample(p,n,extra=None):
    q=np.r_[p,p[:1]];s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))];t=np.linspace(0,s[-1],n,endpoint=False)
    r=np.array([np.interp(t,s,q[:,k]) for k in range(p.shape[1])]).T
    return r if extra is None else (r,np.interp(t,s,np.r_[extra,extra[:1]]))
def start(mask,first,P):
    N,M,W=P['N'],P['M'],P['W'];p,w=loop_from_mask(mask,first);p,w=resample(p,400,w)
    z0=G.ZF+P['h'];c=backproject(p,z0+.4*W)
    d=np.linalg.norm(backproject(p+[0,1.],z0+.4*W)-c,axis=1)           # metres per px
    vis=np.clip((w*d-.0022)/W,0,1);phi=np.arccos(np.clip(vis,.05,1))       # turn out of the floor plane
    phi=gaussian_filter1d(phi,6,mode='wrap')
    c=backproject(p,z0+.5*W*np.sin(phi));X=np.c_[c@G.BOARD]                # board frame
    X,phi=resample(X,N,phi)
    t=np.roll(X,-1,0)-np.roll(X,1,0);t[:,2]=0;t/=np.linalg.norm(t,axis=1,keepdims=True)
    nrm=np.c_[-t[:,1],t[:,0],np.zeros(N)];area=.5*np.sum(X[:,0]*np.roll(X[:,1],-1)-X[:,1]*np.roll(X[:,0],-1))
    nrm*=-np.sign(area)                                                    # outward
    dv=P['lean']*np.cos(phi)[:,None]*nrm+np.sin(phi)[:,None]*np.array([0,0,1.])
    V=X[:,None]+np.linspace(-.5,.5,M)[None,:,None]*W*dv[:,None]
    V[...,2]=np.maximum(V[...,2],z0);return V
def ptr(a): return a.ctypes.data_as(ctypes.c_void_p)
def motion(J,g):
    """pose of the hand and of the moving jaw at every tick, board frame (same chain as geom.link_frames)"""
    from kin import B,q2R,Rz,JAW
    a=np.radians(J*G.GAIN+G.JOFF);R=np.repeat(np.eye(3)[None],len(J),0);p=np.zeros((len(J),3))
    def rz(a): c,s,o=np.cos(a),np.sin(a),np.zeros_like(a);return np.stack([np.stack([c,-s,o],-1),np.stack([s,c,o],-1),np.stack([o,o,o+1],-1)],-2)
    for k,(t,q) in enumerate(B): p=p+R@np.array(t);R=R@q2R(q)@rz(a[:,k])
    R=R@Rz(-np.pi/2);e=-np.radians(G.JAWDEG*(g-G.CLOSED));c,s,o=np.cos(e),np.sin(e),np.zeros_like(e)
    Q=np.stack([np.stack([c,o,s],-1),np.stack([o,o+1,o],-1),np.stack([-s,o,c],-1)],-2);h=np.array(JAW[0]);tj=h-Q@h
    Rj=R@Q;pj=p+(R@tj[:,:,None])[...,0];W=G.BOARD.T
    return np.c_[(W@R).reshape(-1,9),p@W.T,(W@Rj).reshape(-1,9),pj@W.T]
def pieces():
    out=[]
    for m in G.hand():
        if m.name in('tip','blade','body','motor','neck'):
            H=ConvexHull(np.unique(m.V.round(7),axis=0));e=np.unique(H.equations.round(7),axis=0);c=m.V.mean(0);out.append((m.link-5,e,np.r_[c,np.linalg.norm(m.V-c,axis=1).max()+.002]))
    return out
def simulate(mask,first,rob,**kw):
    P={**PAR,**kw};N,M=P['N'],P['M'];G.CLOSED=P['CL'];G.JOFF[1:4]=G.X[10:13]+[P['jl'],P['je'],P['jw']];X0=start(mask,first,P);x=X0.copy();v=np.zeros_like(x)
    nx=np.roll(x,-1,0)
    L0=np.linalg.norm(nx-x,axis=2)/(1+P['pre']);W0=np.linalg.norm(x[:,1:]-x[:,:-1],axis=2)
    S0=np.stack([np.linalg.norm(nx[:,1:]-x[:,:-1],axis=2),np.linalg.norm(nx[:,:-1]-x[:,1:],axis=2)],2)
    tg=nx-np.roll(x,1,0);wd=np.empty_like(x);wd[:,1:-1]=x[:,2:]-x[:,:-2];wd[:,0]=x[:,1]-x[:,0];wd[:,-1]=x[:,-1]-x[:,-2]
    u=lambda q:q/(np.linalg.norm(q,axis=2,keepdims=True)+1e-12);nn=u(np.cross(tg,wd));tg=u(tg);ww=np.cross(nn,tg);dd=np.roll(x,1,0)-2*x+nx
    K0=max(P['rho'],1e-3)*np.stack([(dd*tg).sum(2),(dd*nn).sum(2),(dd*ww).sum(2)],2)
    p0,p1,q0,q1=x[:,:-1],x[:,1:],nx[:,:-1],nx[:,1:];T0=max(P['rho'],1e-3)*((q1-q0-p1+p0)*u(np.cross(q0+q1-p0-p1,p1-p0+q1-q0))).sum(2)
    m=P['lam']*L0[:,0].sum()/(N*M)
    par=np.array([m,P['EA']/M,P['kw'],P['ks'],P['B']/M,P['cd'],P['drag'],P['kn'],P['kt'],P['cn'],P['muf'],P['mup'],P['mug'],P['h'],9.81,G.ZF,G.XW,G.RS,G.RC,G.XA,G.XB,P['muw'],P['ct'],P['GJr']*P['B']/(M-1),P['Bf']/M,P['tau'],P['GJr']*P['Bf']/(M-1),max(P['rho'],1e-3)])
    pc=pieces();off3=np.array([P['tx'],P['ty'],P['tz']])
    for b,e,c in pc: e[:,3]-=e[:,:3]@off3;c[:3]+=off3
    body=np.array([q[0] for q in pc],np.int32);off=np.cumsum([0]+[len(q[1]) for q in pc]).astype(np.int32);pl=np.concatenate([q[1] for q in pc]);cen=np.array([q[2] for q in pc])
    T=len(rob['t']);tk=100;n=np.arange(T);tt=np.arange((T-1)*tk+1)/tk
    J=PchipInterpolator(n,rob['joints'],axis=0)(np.clip(tt+G.LAG,0,T-1));g=PchipInterpolator(n,rob['gripper'])(np.clip(tt+G.LAG,0,T-1))
    mot=motion(J,g)
    out=np.zeros((T,N,M,3));info=np.zeros(8);c=np.ascontiguousarray;x=c(x);v=c(v)
    dt=float(np.median(np.diff(rob['t'])))
    r=G.lib().band_run(N,M,ptr(x),ptr(v),ptr(c(L0)),ptr(c(W0)),ptr(c(S0)),ptr(c(K0)),ptr(c(T0)),ptr(par),ptr(c(G.PILYZ)),len(pc),ptr(body),ptr(off),ptr(c(pl)),ptr(c(cen)),len(tt),ptr(mot),ctypes.c_double(dt/tk),P['sub'],tk,ptr(out),ptr(info))
    if r!=T: print('engine returned',r,'at',info[0]/tk)
    return out@G.BOARD.T      # base frame
def surface(X,th=.0009):
    """closed skin around the ribbon nodes: V,T"""
    N,M=X.shape[:2];tg=np.roll(X,-1,0)-np.roll(X,1,0);w=np.empty_like(X);w[:,1:-1]=X[:,2:]-X[:,:-2];w[:,0]=X[:,1]-X[:,0];w[:,-1]=X[:,-1]-X[:,-2]
    n=np.cross(tg,w);n/=np.linalg.norm(n,axis=2,keepdims=True)+1e-12
    V=np.r_[(X+th*n).reshape(-1,3),(X-th*n).reshape(-1,3)];q=N*M;T=[]
    for i in range(N):
        k=(i+1)%N
        for j in range(M-1):
            a,b,c,d=i*M+j,k*M+j,i*M+j+1,k*M+j+1;T+=[(a,b,d),(a,d,c),(a+q,d+q,b+q),(a+q,c+q,d+q)]
        for j,s in ((0,1),(M-1,-1)):
            a,b=i*M+j,k*M+j;T+=[(a,a+q,b+q)[::s],(a,b+q,b)[::s]]
    return V,np.array(T)
def masks(Xs,rob,step=1):
    o=np.zeros((len(Xs[::step]),480,640),bool);T=None
    for i,X in enumerate(Xs):
        if i%step: continue
        V,T=surface(X);S=G.Scene();S.add(V,T,1);G.add_static(S);j,g=G.robot_at(rob,i);G.add_arm(S,j,g);o[i//step]=S.label()==1
    return o
