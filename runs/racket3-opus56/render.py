"""Analytic ray caster for capsules / spheres / boxes (numpy only). Used for the masks (occlusion) and the videos."""
import numpy as np,cv2
from scene import *
def camera(cam=CAM,W=640,H=480,ss=1):
    f,r,C=cam; u,v=np.meshgrid((np.arange(W*ss)+.5)/ss-.5,(np.arange(H*ss)+.5)/ss-.5)
    D=np.stack([(u-W/2)/f,(v-H/2)/f,np.ones_like(u)],-1)@r.as_matrix()  # world direction, depth=1 along the optical axis
    return dict(cam=cam,W=W,H=H,ss=ss,D=D,C=C)
def bbox(c,pts,rad):
    f,r,C=c['cam']; q=r.apply(pts-C); 
    if (q[:,2]<.02).all(): return None
    q=q.copy(); q[:,2]=np.maximum(q[:,2],.02); s=c['ss']
    e=1.25*rad*f/q[:,2]+1; u=c['W']/2+f*q[:,0]/q[:,2]; v=c['H']/2+f*q[:,1]/q[:,2]
    x0=int(np.clip((u-e).min(),0,c['W']))*s; x1=int(np.clip(np.ceil((u+e).max())+1,0,c['W']))*s; y0=int(np.clip((v-e).min(),0,c['H']))*s; y1=int(np.clip(np.ceil((v+e).max())+1,0,c['H']))*s
    return None if x1<=x0 or y1<=y0 else (slice(y0,y1),slice(x0,x1))
def buffers(c):
    s=c['D'].shape[:2]; return dict(z=np.full(s,np.inf),id=np.full(s,-1,np.int32),n=np.zeros(s+(3,),np.float32))
def put(b,sl,t,hit,nf,i):
    z=b['z'][sl]; m=hit&(t>1e-3)&(t<z)
    if m.any(): z[m]=t[m]; b['id'][sl][m]=i; b['n'][sl][m]=nf(m)
def sphere(c,b,p,r,i):
    sl=bbox(c,p[None],r); 
    if sl is None: return
    D=c['D'][sl]; o=c['C']-p; A=(D*D).sum(-1); B=D@o; q=B*B-A*(o@o-r*r); hit=q>0; t=(-B-np.sqrt(np.maximum(q,0)))/A
    put(b,sl,t,hit,lambda m:(o+t[m][:,None]*D[m])/r,i)
def capsule(c,b,p0,p1,r,i):
    sl=bbox(c,np.stack([p0,p1]),r)
    if sl is None: return
    D=c['D'][sl]; o=c['C']-p0; a=p1-p0; aa=a@a
    if aa<1e-12: return sphere(c,b,p0,r,i)
    Da=D@a; oa=o@a; DD=(D*D).sum(-1); Do=D@o; A=aa*DD-Da*Da; B=aa*Do-oa*Da; C=aa*(o@o)-oa*oa-r*r*aa; q=B*B-A*C
    t=(-B-np.sqrt(np.maximum(q,0)))/np.maximum(A,1e-12); y=oa+t*Da; hit=(q>0)&(y>0)&(y<aa); t=np.where(hit,t,np.inf)
    for e in (p0,p1):
        oo=c['C']-e; Bs=D@oo; qs=Bs*Bs-DD*(oo@oo-r*r); ts=(-Bs-np.sqrt(np.maximum(qs,0)))/DD; ts=np.where(qs>0,ts,np.inf); t=np.minimum(t,ts)
    def nf(m):
        X=o+t[m][:,None]*D[m]; h=np.clip(X@a/aa,0,1); return (X-h[:,None]*a)/r
    put(b,sl,t,np.isfinite(t),nf,i)
def box(c,b,p,M,h,i,rd=0.):
    cs=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*h; sl=bbox(c,p+cs@M.T,.002)
    if sl is None: return
    D=c['D'][sl]@M; o=(c['C']-p)@M; D=np.where(np.abs(D)<1e-9,1e-9,D); t1=(-h-o)/D; t2=(h-o)/D; lo=np.minimum(t1,t2); hi=np.maximum(t1,t2); t=lo.max(-1); hit=(t<hi.min(-1))
    def nf(m):
        X=o+t[m][:,None]*D[m]; e=np.clip(np.abs(X)/h,0,1)**12*np.sign(X); e/=np.linalg.norm(e,axis=1)[:,None]+1e-9; return e@M.T
    put(b,sl,t,hit,nf,i)
# ---------------------------------------------------------------- the bodies of one frame
IDS=dict(ball=0,ring=1,neck=2,grip=3,knob=4,fing=5,palm=6,joint=7,forearm=8)
def rack_prims(o):
    p,M=o; w=lambda x:p+M@np.asarray(x,float); th=np.arange(49)*2*np.pi/48
    L_=[('c',w([RING*np.cos(a),RING*np.sin(a),0]),w([RING*np.cos(b),RING*np.sin(b),0]),RR,1) for a,b in zip(th[:-1],th[1:])]
    for s in (1,-1): L_+=[('c',w([a[0],s*a[1],.001]),w([b[0],s*b[1],.001]),.0075,2) for a,b in zip(NECK[:-1],NECK[1:])]
    L_+=[('c',w([-L+.004,0,.003]),w([-L-HL+.012,0,.003]),RH,3),('c',w([-L-HL+.004,0,.003]),w([-L-HL,0,.003]),RH-.001,4)]
    return L_
def hand_prims(side,o,full=False):
    z,M,pt,ax=hand_def(side); (p,W)=o[0]; ln=hand_links(side); out=[]; (pc,Mb),_=palm_geoms(side,DEF); Mb=W@Mb; pc=p+W@pc
    out.append(('b',pc,Mb,np.array(PALM['h']),6))
    for l,(q,Q) in zip(ln,o[1:]): 
        for (u,v,r) in l[4]: out.append(('c',q+Q@(u-l[2]),q+Q@(v-l[2]),r,5 if l[0]!='tb' else 7))
    if full: # looks only: wrist and forearm behind the palm
        a=p+W@pt([-.008,-.004,.0]); b=p+W@pt([-.02,-.004,-.10]); e=p+W@pt([-.02,-.004,-.32]); out+=[('c',a,b,.030,7),('c',b,e,.042,8)]
    return out
def draw(c,b,L_):
    for q in L_:
        if q[0]=='c': capsule(c,b,q[1],q[2],q[3],q[4])
        elif q[0]=='s': sphere(c,b,q[1],q[2],q[3])
        else: box(c,b,q[1],q[2],q[3],q[4])
def prims(o,i,full=False):
    return [('s',o['ball'][i][0],RB,0)]+rack_prims(o['racket'][i])+hand_prims('left',o['left'][i],full)+hand_prims('right',o['right'][i],full)
def masks(o):
    c=camera(); out=np.zeros((len(o['ball']),480,640),bool)
    for i in range(len(out)):
        b=buffers(c); draw(c,b,prims(o,i)); out[i]=b['id']==0
    return out
