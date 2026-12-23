"""Look of the two arms: convex solids and tubes placed on the links by forward kinematics."""
import numpy as np
from model import *
BLACK,DARK,WHITE,SILVER,CABLE=(26,26,24),(38,38,36),(240,232,230),(190,190,185),(48,46,42)   # BGR
def box(lo,hi,col,top=1.,ax=0):
    """box, optionally tapered: the face at hi[ax] is scaled by top"""
    lo,hi=np.array(lo,float),np.array(hi,float);V=[]
    for a in (0,1):
        for b in (0,1):
            for c in (0,1):
                p=np.where([a,b,c],hi,lo).astype(float)
                if [a,b,c][ax]:
                    m=(lo+hi)/2;q=m+(p-m)*top;q[ax]=p[ax];p=q
                V.append(p)
    V=np.array(V);Q=[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]
    return V,np.array([t for q in Q for t in ((q[0],q[1],q[2]),(q[0],q[2],q[3]))]),col
def tube(pts,r,col,n=10,caps=True):
    pts=np.array(pts,float);r=np.broadcast_to(r,len(pts));V=[];F=[]
    d=np.gradient(pts,axis=0);d/=np.linalg.norm(d,axis=1)[:,None]+1e-12
    u=np.cross(d[0],[0.31,0.77,0.55]);u/=np.linalg.norm(u)
    for i,(p,k) in enumerate(zip(pts,d)):
        u=u-k*(u@k);u/=np.linalg.norm(u);w=np.cross(k,u);a=np.arange(n)*2*np.pi/n
        V.append(p+r[i]*(np.cos(a)[:,None]*u+np.sin(a)[:,None]*w))
    for i in range(len(pts)-1):
        for j in range(n):
            a,b=i*n+j,i*n+(j+1)%n;F+=[(a,b,b+n),(a,b+n,a+n)]
    if caps:
        V=V+[pts[:1],pts[-1:]];m=len(pts)*n
        for j in range(n):F+=[(m,(j+1)%n,j),(m+1,m-n+j,m-n+(j+1)%n)]
    return np.vstack(V),np.array(F),col
def spline(P,n=24):
    from scipy.interpolate import CubicSpline
    P=np.array(P,float);s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];return CubicSpline(s,P)(np.linspace(0,s[-1],n))
def finger(s,g,P):
    y=lambda q:s*(P['gap']+P['open']*(1-g)+q);tx=P['tip_x'];w=P['tip_w'];b=-.055
    V=np.array([[tx,y(0),w],[tx,y(0),-w],[tx-.002,y(.004),w],[tx-.002,y(.004),-w],[b,y(0),.02],[b,y(0),-.02],[b,y(.022),.02],[b,y(.022),-.02]])
    F=np.array([t for q in ((0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)) for t in ((q[0],q[1],q[2]),(q[0],q[2],q[3]))])
    blk=box([-.085,min(y(-.002),y(.024)),-.024],[-.055,max(y(-.002),y(.024)),.024],DARK)
    return [(V,F,DARK),blk]
COL=dict(black=BLACK,dark=DARK,white=WHITE,silver=SILVER)
def arm(side,g):
    """list of (link index, solid); link frames as returned by fk; sizes from params.json"""
    S=[]
    for l,kind,col,q in PAR['solids']:
        if kind=='box':S.append((l,box(q[:3],q[3:6],COL[col],q[6] if len(q)>6 else 1.)))
        else:S.append((l,tube([q[:3],q[3:6]],q[6],COL[col],16)))
    for s in (1,-1):S+=[(6,q) for q in finger(s,g,PAR['phys'])]
    return S
def arms_mesh(rob,k):
    """triangles (n,3,3), colours (n,3) and normals of both arms in frame k"""
    T=[];C=[];N=[]
    for side in ('left','right'):
        q=np.asarray(rob['joints_'+side],float)[k:k+1];g=float(np.clip(rob['gripper_'+side][k],0,1));fr=fk(q,side)
        A,p=fr[-1];p2=lift(PAR['phys'],A,p,np.array([g]));dz=p2-p
        for l,(V,F,col) in arm(side,g):
            R,o=fr[l];W_=V@R[0].T+o[0]+(dz[0] if l==6 else 0);t=W_[F];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.linalg.norm(n,axis=1)[:,None]+1e-15
            c=W_.mean(0);n*=np.where((n*(t.mean(1)-c)).sum(1)<0,-1,1)[:,None]
            T.append(t);C.append(np.repeat([col],len(t),0));N.append(n)
        for pts,r in cables(side,fr):
            V,F,col=tube(pts,r,CABLE,8,False);t=V[F];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.linalg.norm(n,axis=1)[:,None]+1e-15
            T.append(t);C.append(np.repeat([col],len(t),0));N.append(n)
    return np.concatenate(T),np.concatenate(C).astype(float),np.concatenate(N)
def cables(side,fr):
    to=lambda l,q:np.array(q)@fr[l][0][0].T+fr[l][1][0]
    return [(spline([to(l,q) for l,q in c]),r) for r,c in PAR['cables'][side]]
def subdivide(T,C,N,m=.05):
    """split long triangles so that lens distortion and near clipping stay accurate"""
    for _ in range(4):
        e=np.linalg.norm(T-np.roll(T,-1,1),axis=2);b=e.max(1)>m
        if not b.any():break
        t=T[b];i=e[b].argmax(1);r=np.arange(len(t));p,q,o=t[r,i],t[r,(i+1)%3],t[r,(i+2)%3];h=(p+q)/2
        T=np.concatenate([T[~b],np.stack([p,h,o],1),np.stack([h,q,o],1)]);C=np.concatenate([C[~b],C[b],C[b]]);N=np.concatenate([N[~b],N[b],N[b]])
    return T,C,N
