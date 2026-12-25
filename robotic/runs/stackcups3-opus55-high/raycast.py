"""Analytic ray casting of convex primitives (numpy). Used for masks and rendering.
Origins may be one point (3,) or one per ray (N,3)."""
import numpy as np
INF=np.inf

def rays(cam, us, vs):
    """cam: dict f,cx,cy,R(3x3 world->cam),C (cam centre), k1. returns origin (3,), unit dirs (N,3) in world."""
    x=(us-cam['cx'])/cam['f']; y=(vs-cam['cy'])/cam['f']
    k1=cam.get('k1',0.0)
    if k1:
        s=1.0/(1+k1*(x*x+y*y)); x=x*s; y=y*s
    d=np.stack([x,y,np.ones_like(x,dtype=float)],-1)
    d=d@cam['R']  # = R^T d
    d/=np.linalg.norm(d,axis=-1,keepdims=True)
    return cam['C'],d

def _dot(a,b):
    return (a*b).sum(-1)

def hit_capsule(o,D,p0,p1,r):
    ba=p1-p0; baba=ba@ba; oa=o-p0
    bard=D@ba; baoa=oa@ba; rdoa=_dot(D,oa); oaoa=_dot(oa,oa)
    a=baba-bard*bard; b=baba*rdoa-baoa*bard; c=baba*oaoa-baoa*baoa-r*r*baba
    h=b*b-a*c
    t=np.full(len(D),INF)
    ok=h>=0
    with np.errstate(invalid='ignore',divide='ignore'):
        tt=(-b-np.sqrt(np.maximum(h,0)))/a
        y=baoa+tt*bard
        body=ok&(y>0)&(y<baba)&(a>1e-12)
        t[body]=tt[body]
        sel=~body&ok
        for pc in (p0,p1):
            oc=o-pc; bb=_dot(D,oc); cc=_dot(oc,oc)-r*r; hh=bb*bb-cc
            tc=-bb-np.sqrt(np.maximum(hh,0))
            m=sel&(hh>=0)&(tc<t)
            t[m]=tc[m]
    t[~(t>0)]=INF
    return t

def hit_box(o,D,c,R,h):
    ol=(o-c)@R; Dl=D@R
    with np.errstate(divide='ignore',invalid='ignore'):
        inv=1.0/np.where(np.abs(Dl)<1e-12,1e-12,Dl)
        t1=(-h-ol)*inv; t2=(h-ol)*inv
    tn=np.minimum(t1,t2).max(-1); tf=np.maximum(t1,t2).min(-1)
    return np.where((tn<=tf)&(tn>0),tn,INF)

def hit_frustum(o,D,c,ax,r0,r1,hgt):
    """solid truncated cone: base centre c, unit axis ax, radius r0 at base, r1 at top (distance hgt)."""
    k=(r1-r0)/hgt
    oc=o-c
    Da=D@ax; oa=oc@ax
    Dp=D-Da[:,None]*ax; op=oc-np.multiply.outer(oa,ax)
    A=_dot(Dp,Dp)-(k*Da)**2
    B=2*(_dot(Dp,op)-k*Da*(r0+k*oa))
    Cc=_dot(op,op)-(r0+k*oa)**2
    disc=B*B-4*A*Cc
    t=np.full(len(D),INF)
    with np.errstate(invalid='ignore',divide='ignore'):
        sq=np.sqrt(np.maximum(disc,0))
        for tt in ((-B-sq)/(2*A),(-B+sq)/(2*A)):
            s=oa+tt*Da
            m=(disc>=0)&(tt>0)&(s>=0)&(s<=hgt)&(tt<t)
            t[m]=tt[m]
        for s0,rr in ((0.0,r0),(hgt,r1)):
            tt=(s0-oa)/Da
            p=op+tt[:,None]*Dp
            m=(tt>0)&(_dot(p,p)<=rr*rr)&(tt<t)
            t[m]=tt[m]
    return t

def hit_plane(o,D,p,n):
    with np.errstate(divide='ignore',invalid='ignore'):
        t=((p-o)@n)/(D@n)
    t=np.broadcast_to(t,(len(D),)).copy()
    t[~(t>0)]=INF
    return t

def hit_poly(o,D,A,b):
    """convex polytope {x: A x <= b}"""
    den=D@A.T                       # (N,m)
    num=b-(o@A.T)                   # (N,m) or (m,)
    num=np.broadcast_to(num,den.shape)
    with np.errstate(divide='ignore',invalid='ignore'):
        tt=num/den
    ent=np.where(den<0,tt,-INF).max(1)
    ext=np.where(den>0,tt,INF).min(1)
    par=((den==0)&(num<0)).any(1)
    return np.where((ent<=ext)&(ent>0)&~par,ent,INF)

def hit(o,D,p):
    k=p[0]
    if k=='poly': return hit_poly(o,D,p[1],p[2])
    if k=='cap': return hit_capsule(o,D,*p[1:4])
    if k=='box': return hit_box(o,D,*p[1:4])
    if k=='fru': return hit_frustum(o,D,*p[1:6])
    if k=='plane': return hit_plane(o,D,*p[1:3])

def cast(o,D,prims):
    """returns depth (N,), id (N,) (-1 none)"""
    best=np.full(len(D),INF); idx=np.full(len(D),-1)
    for i,p in enumerate(prims):
        t=hit(o,D,p)
        m=t<best; best[m]=t[m]; idx[m]=i
    return best,idx

def normals(o,D,t,idx,prims):
    """surface normals at the hit points (N,3); zeros where no hit"""
    N=np.zeros((len(D),3))
    hitm=idx>=0
    P=o+D*np.where(hitm,t,0)[:,None]
    for i,p in enumerate(prims):
        m=idx==i
        if not m.any(): continue
        X=P[m]; k=p[0]
        if k=='cap':
            a,b,r=p[1],p[2],p[3]; ba=b-a; s=np.clip(((X-a)@ba)/(ba@ba),0,1)
            n=X-(a+s[:,None]*ba)
        elif k=='box':
            c,R,h=p[1],p[2],p[3]; l=(X-c)@R; q=np.abs(l)/h; j=q.argmax(1)
            nl=np.zeros_like(l); ar=np.arange(len(l)); nl[ar,j]=np.sign(l[ar,j]); n=nl@R.T
        elif k=='fru':
            c,ax,r0,r1,hg=p[1:6]; v=X-c; s=v@ax; perp=v-s[:,None]*ax
            pn=perp/np.maximum(np.linalg.norm(perp,axis=1,keepdims=True),1e-9)
            n=pn+((r0-r1)/hg)*ax[None,:]
            n[s>hg-1e-5]=ax; n[s<1e-5]=-ax
        elif k=='plane':
            n=np.tile(p[2],(len(X),1))
        elif k=='poly':
            A,b=p[1],p[2]; r=X@A.T-b; n=A[r.argmax(1)]
        N[m]=n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
    return N
