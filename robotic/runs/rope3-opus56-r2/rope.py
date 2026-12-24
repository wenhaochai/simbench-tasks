"""Rope template, and fit of the start state (centre line on the table + bead position) to the first frame."""
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.sparse.csgraph import dijkstra
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.distance import cdist
import robot as rb
N=25                      # rope segments
NC=5; DBG=[]
P=dict(tail=.017,short=.032,mid=.103,r=.0034,rk=.0071,rt=.0066,ro=.0116,ri=.0058,hb=.0060)
def layout(p=P):
    a=p['tail']; K=np.array([a,a+p['short'],a+p['short']+p['mid'],a+2*p['short']+p['mid']]); return K,K[3]+a
def radius(s,p=P):
    """visual radius along the rope: thin rope, four knots, frayed tails"""
    K,L=layout(p); r=np.full(len(s),p['r'])
    r=np.where((s<K[0])|(s>K[3]),p['rt'],r)
    for k in K: r=np.maximum(r,p['rk']*np.sqrt(np.maximum(0,1-((s-k)/(p['rk']*.95))**2)))
    return r
def height(s,sb,p=P):
    # stiff cord carried by its knots: nearly level, lifted a little where the bead stands
    zb=p['ro']-p['ri']+.0025; return .0062+(zb-.0062)*np.exp(-((s-sb)/.03)**2)
def curve(x,p=P,n=80):
    K,L=layout(p); s=np.linspace(0,L,n); M=len(x)-6
    h=CubicSpline(np.linspace(0,L,M),x[2:2+M],bc_type='natural')(s); ds=L/(n-1)*np.exp(x[-4])
    # x = centre xy, headings, log length scale, elevation of the two frayed tails, bead position
    sm=(s[1:]+s[:-1])/2; e=np.where(sm<K[0],-x[-3],np.where(sm>K[3],x[-2],0.)); e=np.clip(e,-1.3,1.3)
    m=(h[1:]+h[:-1])/2; X=np.zeros((n,3)); X[1:,0]=np.cumsum(np.cos(m)*np.cos(e))*ds; X[1:,1]=np.cumsum(np.sin(m)*np.cos(e))*ds
    X[:,:2]+=x[:2]-(X[(n-1)//2,:2]+X[n//2,:2])/2; zt=np.r_[0,np.cumsum(np.sin(e))]*ds; zt-=zt[n//2]; X[:,2]=height(s,x[-1],p)+zt; return s,X
def ring(c,t,p=P,n=16,up=None):
    """outline points of the bead (24 mm nut) with centre c, axis t"""
    t=t/np.linalg.norm(t); a=np.cross(t,[0,0,1.]); a/=np.linalg.norm(a)+1e-9; b=np.cross(a,t); q=np.linspace(0,2*np.pi,n,endpoint=False)
    o=p['ro']*(np.cos(q)[:,None]*a+np.sin(q)[:,None]*b); return np.r_[c+o+t*p['hb'],c+o-t*p['hb']]
def outline(cam,s,X,sb,p=P,hull=True):
    r=radius(s,p); q,z=cam.project(X); rp=r*cam.f/z*1.0
    i=np.interp(sb,s,np.arange(len(s))); k=int(np.clip(i,1,len(s)-2)); w=i-k; c=X[k]*(1-w)+X[k+1]*w; c[2]=p['ro']
    b,_=cam.project(ring(c,X[k+1]-X[k-1],p)); return q,rp,(cv2.convexHull(b.astype(np.float32))[:,0] if hull else b.astype(np.float32))
def draw(cam,s,X,sb,p=P,shape=(480,640)):
    q,rp,b=outline(cam,s,X,sb,p); m=np.zeros(shape,np.uint8); f=lambda v:(np.clip(v,-3e3,3e3)*16).round().astype(np.int32)
    for k in range(len(q)):
        cv2.circle(m,tuple(int(v) for v in f(q[k])),int(max(rp[k],1)*16),1,-1,cv2.LINE_8,4)
        if k: cv2.line(m,tuple(int(v) for v in f(q[k-1])),tuple(int(v) for v in f(q[k])),1,int(max(1,round(2*min(rp[k],rp[k-1])))),cv2.LINE_8,4)
    cv2.fillPoly(m,[f(b)],1,cv2.LINE_8,4); return m>0
PLATE=cv2.imread(__file__.replace('rope.py','plate.png'))
def refine_mask(img,mask):
    """the given mask can stop short of the rope ends: compare with the empty scene (yellower = rope, much darker = bead) near it"""
    f=lambda im:cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2LAB),(5,5),1.2).astype(int)
    d=f(img)-f(PLATE); near=cv2.dilate(mask.astype(np.uint8),np.ones((61,61)))>0
    L_=f(img)[...,0]; y=((d[...,2]>7)&(L_>112)&(d[...,0]>-45)|(d[...,0]>24)&(d[...,2]>2)&(L_>118)|mask&(d[...,2]>5)&(L_>100)|(d[...,0]<-60)&(L_<85))&near
    y=cv2.morphologyEx(y.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3))); y=cv2.morphologyEx(y,cv2.MORPH_CLOSE,np.ones((5,5)))
    n,l,st,_=cv2.connectedComponentsWithStats(y); keep=[k for k in range(1,n) if (mask&(l==k)).sum()>30]
    y=np.isin(l,keep); return y if (y&mask).sum()>.5*mask.sum() else mask.copy()
def fit(img,mask,cam=None,p=P,M=10,refine=True,x0=None,setup=False):
    cam=cam or rb.Cam(); m=refine_mask(img,mask) if refine else mask.copy()
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV); dark=(hsv[...,2]<85)&(cv2.erode(cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9))),np.ones((3,3)))>0)
    dark=cv2.morphologyEx(dark.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5))); n,l,st,ce=cv2.connectedComponentsWithStats(dark)
    bc=ce[1+np.argmax(st[1:,4])] if n>1 else None
    pts=np.argwhere(m)[:,::-1].astype(float); rng=np.random.default_rng(0); sub=pts[rng.choice(len(pts),min(500,len(pts)),False)]
    g=cam.unproject(sub,.006)[:,:2]; D=cdist(g,g); W=(D+1e-5)**2.0
    # double sweep for the two ends, then the shortest path between them
    geo=dijkstra(np.where(D<.012,D,D*6)); a,b=np.unravel_index(geo.argmax(),geo.shape); _,pr=dijkstra(W,indices=a,return_predecessors=True)
    path=[b]
    while path[-1]!=a: path.append(pr[path[-1]])
    G=g[path[::-1]]; d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(G,axis=0),axis=1))]
    K,L=layout(p); u=np.linspace(0,d[-1],60); Q=np.c_[np.interp(u,d,G[:,0]),np.interp(u,d,G[:,1])]
    w=np.ones(9)/9;Q=np.c_[[np.convolve(np.pad(c,4,'edge'),w,'valid') for c in Q.T]].T; Q=np.c_[np.convolve(np.pad(Q[:,0],4,'edge'),w,'valid'),np.convolve(np.pad(Q[:,1],4,'edge'),w,'valid')]
    t=np.gradient(Q,axis=0); h=np.unwrap(np.arctan2(t[:,1],t[:,0]))
    dt_out=cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5); sp=pts[rng.choice(len(pts),min(350,len(pts)),False)]
    def res(x,p=p):
        K,L=layout(p)
        s,X=curve(x,p,60); q,rp,bq=outline(cam,s,X,x[-1],p,False)
        A,B=q[:-1],q[1:]; AB=B-A; tt=np.clip(((sp[:,None]-A)*AB).sum(-1)/((AB**2).sum(-1)+1e-6),0,1); dd=np.linalg.norm(sp[:,None]-A-tt[...,None]*AB,axis=-1)-(rp[:-1]+rp[1:])/2
        db=np.linalg.norm(sp-bq.mean(0),axis=1)-np.sqrt(cv2.contourArea(cv2.convexHull(bq))/np.pi)*1.05
        e1=np.maximum(np.minimum(dd.min(1),db),0)
        tn=np.gradient(q,axis=0); nn=np.c_[-tn[:,1],tn[:,0]]/(np.linalg.norm(tn,axis=1,keepdims=True)+1e-9); o=np.r_[q+nn*rp[:,None]*.9,q-nn*rp[:,None]*.9,bq]
        ins=(o[:,0]>2)&(o[:,0]<637)&(o[:,1]>2)&(o[:,1]<477); c=np.clip(o,0,[639,479]).astype(np.float32)
        e2=cv2.remap(dt_out,c[None,:,0],c[None,:,1],1)[0]*ins
        e3=(bq.mean(0)-bc)*1.5 if bc is not None else np.zeros(2)
        return np.r_[np.minimum(e1,40),np.minimum(e2,40)*1.2,e3*2,np.diff(x[2:-4],2)*10.0,np.diff(x[2:-4])*6.0,x[-3:-1]*4,np.minimum(x[-3:-1],0)*30,np.maximum(x[-3:-1]-1.2,0)*30,x[-4]*25,4e3*max(0,min(abs(x[-1]-K[1]-.009),abs(K[2]-.009-x[-1]))-.004),max(0,K[1]+.003-x[-1])*3e3,max(0,x[-1]-K[2]+.003)*3e3]
    best=None
    if setup: return res
    if x0 is not None:
        z=least_squares(res,x0,x_scale=np.r_[.01,.01,np.full(M,.2),.02,.3,.3,.01],loss='soft_l1',f_scale=2,max_nfev=25); s,X=curve(z.x,p,200); return z.x,s,X,z.cost,m
    # starts: the template laid along the mask path in both directions, shifted along it, bead near its dark blob
    cand=[]
    for rev in (0,1):
        if rev: Q=Q[::-1]; h=np.unwrap(h[::-1]+np.pi)
        for sh in np.linspace(-.03,.03,7):
            sq=np.linspace(0,d[-1],60); c0=d[-1]/2+sh; sm=np.linspace(-L/2,L/2,M)+c0
            x=np.r_[np.interp(c0,sq,Q[:,0]),np.interp(c0,sq,Q[:,1]),np.interp(sm,sq,h),0,.3,.3,L/2]; s,X=curve(x,p,60)
            if bc is not None:
                bg=cam.unproject(bc[None],p['ro'])[0,:2]; x[-1]=np.clip(s[np.linalg.norm(X[:,:2]-bg,axis=1).argmin()],K[1]+.005,K[2]-.005)
            cand.append((np.abs(res(x)).sum(),x))
    cand.sort(key=lambda c:c[0]); kw=dict(x_scale=np.r_[.01,.01,np.full(M,.2),.02,.3,.3,.01],loss='soft_l1',f_scale=2)
    zs=[least_squares(res,x,max_nfev=8,**kw) for _,x in cand[:NC]]; zs.sort(key=lambda z:z.cost)
    DBG[:]=zs
    best=min((least_squares(res,z.x,max_nfev=25,**kw) for z in zs[:2]),key=lambda z:z.cost)
    DBG.append((bc,outline(cam,*curve(best.x,p,60),best.x[-1],p,False)[2].mean(0)))
    s,X=curve(best.x,p,200); return best.x,s,X,best.cost,m
