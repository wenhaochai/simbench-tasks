"""Start state of the band, fitted to the first frame: closed centre line on the table + lean angle of the strip, from the band mask."""
import numpy as np,cv2
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

def thin(m):
    m=np.pad(m.astype(np.uint8),1);nb=[(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1)]
    while True:
        ch=False
        for s in (0,1):
            P=[np.roll(m,(-a,-b),(0,1)) for a,b in nb];B=sum(P);A=sum(((P[i]==0)&(P[(i+1)%8]==1)).astype(int) for i in range(8))
            c1=P[0]*P[2]*P[4 if s==0 else 6];c2=(P[2]*P[4]*P[6]) if s==0 else (P[0]*P[4]*P[6])
            k=(m==1)&(B>=2)&(B<=6)&(A==1)&(c1==0)&(c2==0)
            if k.any(): m[k]=0;ch=True
        if not ch: return m[1:-1,1:-1].astype(bool)

def bfs(S,a):
    """distances and parents on an 8-connected pixel set"""
    from heapq import heappush,heappop
    D={a:0};Pn={a:None};h=[(0,a)]
    while h:
        d,p=heappop(h)
        if d>D[p]: continue
        for i in (-1,0,1):
            for j in (-1,0,1):
                q=(p[0]+i,p[1]+j)
                if q in S and q!=p:
                    e=d+(1.4142 if i and j else 1)
                    if e<D.get(q,1e9): D[q]=e;Pn[q]=p;heappush(h,(e,q))
    return D,Pn
def path(Pn,b):
    o=[]
    while b is not None: o.append(b);b=Pn[b]
    return o
def longest(S):
    a=next(iter(S));D,_=bfs(S,a);a=max(D,key=D.get);D,P=bfs(S,a);return path(P,max(D,key=D.get))

def arcs(mask):
    """ordered centre-line pixel arcs of the visible band; second value: True if one closed loop"""
    m=mask.astype(np.uint8)
    # drop thin loose threads
    o=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8));m=o if o.sum()>.8*m.sum() else m
    m=cv2.morphologyEx(np.pad(m,8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))[8:-8,8:-8]
    n,lab,st,_=cv2.connectedComponentsWithStats(m,connectivity=8);A=[]
    for c in range(1,n):
        if st[c,4]<60: continue
        comp=(lab==c);inv,il,ist,_=cv2.connectedComponentsWithStats((~np.pad(comp,1)).astype(np.uint8),connectivity=4)
        hole=[i for i in range(1,inv) if i!=il[0,0] and ist[i,4]>800]
        if not hole:  # fill pinholes
            f=np.pad(comp,1)|((il!=il[0,0])&(il!=0));sk=thin(f[1:-1,1:-1]);S=set(map(tuple,np.argwhere(sk)))
            if len(S)>8:
                L=longest(S)
                A.append(np.array(L)[:,::-1].astype(float))
            continue
        big=max(hole,key=lambda i:ist[i,4]);f=~((il==il[0,0])|(il==big));sk=thin(f[1:-1,1:-1])
        S=set(map(tuple,np.argwhere(sk)));H=np.argwhere(il==big)-1;ctr=H.mean(0)
        # cut the loop where a ray from the hole centre crosses it, then take the shortest way round between the two sides
        best=None
        for ang in np.radians([0,90,180,270]):
            u=np.array([np.sin(ang),np.cos(ang)]);w=np.array([-u[1],u[0]])
            R={q for q in S if (np.array(q)-ctr)@u>0 and abs((np.array(q)-ctr)@w)<=1.2}
            if not R: continue
            S2=S-R
            near=lambda sgn:[q for q in S2 if (np.array(q)-ctr)@u>0 and 1.2<sgn*((np.array(q)-ctr)@w)<=2.8]
            a,b=near(1),near(-1)
            if not a or not b: continue
            D,P=bfs(S2,a[0]);b=[q for q in b if q in D]
            if not b: continue
            L=path(P,min(b,key=D.get))
            if best is None or len(L)>len(best): best=L
        return [np.array(best)[4:-4,::-1].astype(float)],True
    return A,False

def resample(P,n,closed=True):
    Q=np.vstack([P,P[:1]]) if closed else P;s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Q,axis=0),axis=1))]
    return np.stack([np.interp(np.linspace(0,s[-1],n+1)[:n] if closed else np.linspace(0,s[-1],n),s,Q[:,k]) for k in range(Q.shape[1])],1)

def chain(A):
    """join arcs end to end into one closed ordering (smallest gaps first, brute force for a few arcs)"""
    from itertools import permutations,product
    if len(A)==1: return A
    A=sorted(A,key=len)[-5:];best=(1e18,None)
    for pm in permutations(range(1,len(A))):
        for fl in product((1,-1),repeat=len(A)-1):
            L=[A[0]]+[A[i][::f] for i,f in zip(pm,fl)];c=sum(np.linalg.norm(L[i][-1]-L[(i+1)%len(L)][0]) for i in range(len(L)))
            if c<best[0]: best=(c,L)
    return best[1]

def soft(r): return r/np.sqrt(1+(r/8)**2)

class Unproject:
    def __init__(s,C):
        s.C=C;s.o=C.cam@C.Rb
    def plane(s,uv,h):
        """pixels -> board coordinates on the plane z = table + h"""
        C=s.C;uv=np.asarray(uv,float);d=np.hypot(*(uv-[C.cx,C.cy]).T)/C.f;th=d.copy()
        for _ in range(30): th=th-(th*(1+C.k1*th**2+C.k2*th**4)-d)/(1+3*C.k1*th**2+5*C.k2*th**4)
        a=(uv-[C.cx,C.cy])/(d[:,None]*C.f+1e-12)*np.tan(th)[:,None];w=np.c_[a,np.ones(len(a))]@C.Rc@C.Rb
        return s.o+w*((C.zt+h-s.o[2])/w[:,2])[:,None]

def fit(C,mask,occ,N,R,width,length,thick,K=26,verbose=False):
    """mask: visible band, occ: pixels where the band may be hidden (robot, outside the image). Returns node positions (N*R,3) in board coordinates."""
    U=Unproject(C);A,closed=arcs(mask);A=chain(A);Q=[]
    for a in A:
        if len(a)>12: a=a[3:-3]
        Q.append(U.plane(a,width*.35)[:,:2])
    known=[];pts=[]
    for i,a in enumerate(Q):
        a=resample(a,max(6,int(np.linalg.norm(np.diff(a,axis=0),axis=1).sum()/.003)),False);pts.append(a)
    if not closed:  # bridge the gaps with smooth arcs whose total length completes the loop
        tot=sum(np.linalg.norm(np.diff(a,axis=0),axis=1).sum() for a in pts);gaps=[np.linalg.norm(pts[i][-1]-pts[(i+1)%len(pts)][0]) for i in range(len(pts))]
        miss=max(length-tot,sum(gaps));out=[]
        for i,a in enumerate(pts):
            b=pts[(i+1)%len(pts)];want=miss*gaps[i]/max(sum(gaps),1e-9)
            ta=a[-1]-a[-min(5,len(a))];tb=b[min(4,len(b)-1)]-b[0];ta/=np.linalg.norm(ta);tb/=np.linalg.norm(tb);t=np.linspace(0,1,40)[:,None];lo,hi=0.,.6;br=None
            for _ in range(30):
                m=(lo+hi)/2;br=(2*t**3-3*t**2+1)*a[-1]+(t**3-2*t**2+t)*m*ta+(-2*t**3+3*t**2)*b[0]+(t**3-t**2)*m*tb
                if np.linalg.norm(np.diff(br,axis=0),axis=1).sum()<want: lo=m
                else: hi=m
            out+=[a,br[2:-2]]
        poly=np.vstack(out)
    else: poly=pts[0]
    from scipy.ndimage import gaussian_filter1d
    poly=gaussian_filter1d(resample(poly,240),4,axis=0,mode='wrap');c0=resample(poly,K);S=4*K;tk=np.arange(K+1)/K;ts=np.arange(S)/S
    # linear spline operators
    W=np.stack([CubicSpline(tk,np.r_[e,e[:1]],bc_type='periodic')(ts) for e in np.eye(K)],1);Wd=np.stack([CubicSpline(tk,np.r_[e,e[:1]],bc_type='periodic')(ts,1) for e in np.eye(K)],1);Wdd=np.stack([CubicSpline(tk,np.r_[e,e[:1]],bc_type='periodic')(ts,2) for e in np.eye(K)],1)
    m=mask.astype(np.uint8);m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)) if m.sum()>0 else m
    H,Wi=m.shape;fz=m.astype(np.float32);ocf=cv2.dilate(occ.astype(np.uint8),np.ones((5,5),np.uint8)).astype(np.float32)
    def geo(q):
        """edges, middle line, tangent, lean angle; q may carry leading batch axes"""
        sh=q.shape[:-1];c=W@q[...,:2*K].reshape(*sh,K,2);d=Wd@q[...,:2*K].reshape(*sh,K,2);th=q[...,2*K:]@W.T;n=np.stack([-d[...,1],d[...,0]],-1)/np.linalg.norm(d,axis=-1)[...,None]
        ct,st=np.cos(th),np.sin(th);h=C.zt+thick+width/2*np.sqrt(st**2+.01);mid=np.concatenate([c,h[...,None]],-1);o=np.concatenate([n*ct[...,None],st[...,None]],-1)*width/2
        return mid-o,mid+o,mid,d,th
    prj=lambda X:C.project(C.board(X))[...,:2]
    def measure(q):
        """mask interval along the image normal at every station"""
        a,b,mid,_,_=geo(q);pa,pb,pm=prj(a),prj(b),prj(mid);t=np.roll(pm,-1,0)-np.roll(pm,1,0);t/=np.linalg.norm(t,axis=1)[:,None]+1e-9;nn=np.stack([-t[:,1],t[:,0]],1)
        ctr=(pa+pb)/2;r=np.arange(-26,26.01,.25);X=ctr[:,None]+r[None,:,None]*nn[:,None];g=cv2.remap(fz,X[...,0].astype(np.float32),X[...,1].astype(np.float32),cv2.INTER_LINEAR);oc=cv2.remap(ocf,X[...,0].astype(np.float32),X[...,1].astype(np.float32),cv2.INTER_LINEAR,borderValue=1)
        lo=np.full(S,np.nan);hi=np.full(S,np.nan)
        for i in range(S):
            on=g[i]>.5
            if not on.any(): continue
            j=np.flatnonzero(on);k=j[np.abs(r[j]).argmin()];l=k
            while l>0 and on[l-1]: l-=1
            u=k
            while u<len(r)-1 and on[u+1]: u+=1
            if abs(r[k])>14: continue
            if oc[i,max(l-3,0)]<.5 and l>0: lo[i]=r[l]
            if oc[i,min(u+3,len(r)-1)]<.5 and u<len(r)-1: hi[i]=r[u]
        return ctr,nn,lo,hi
    tw=thick*2/ .0007  # apparent thickness in px of an edge-on strip
    TG=np.radians(np.arange(25,156,5.))
    def lean(q):
        """lean angle per station whose projected width matches the mask, smooth along the loop (dynamic programming)"""
        ctr,nn,lo,hi=measure(q);w=hi-lo;ok=~np.isnan(w);qq=np.repeat(q[None],len(TG),0);qq[:,2*K:]=TG[:,None];a,b,_,_,_=geo(qq)
        pw=np.sqrt((((prj(a)-prj(b))*nn).sum(-1))**2+tw**2).T;c=np.where(ok[:,None],np.minimum((pw-np.nan_to_num(w)[:,None])**2,36),0)+.6*np.cos(TG)[None]**2
        tr=(np.subtract.outer(TG,TG)*180/np.pi/5)**2*.12;cc=np.vstack([c,c,c]);D=cc[0];B=[]
        for i in range(1,len(cc)):
            m=D[:,None]+tr;b_=m.argmin(0);B.append(b_);D=m[b_,np.arange(len(TG))]+cc[i]
        k=int(D.argmin());o=[k]
        for b_ in B[::-1]: k=int(b_[k]);o.append(k)
        t=TG[np.array(o[::-1])[S:2*S]];return np.linalg.lstsq(np.vstack([W,.05*np.eye(K)]),np.r_[t,np.full(K,.05*np.pi/2)],rcond=None)[0]
    best=None
    for start in (0,):
        q=np.r_[c0.ravel(),np.full(K,np.pi/2)]
        for it in range(12):
            if it in (1,3,5,7): q[2*K:]=lean(q)
            ref=q[2*K:].copy();tie=20. if it<8 else 1.5   # first the middle line for a given lean, then both
            ctr,nn,lo,hi=measure(q);tt=np.stack([nn[:,1],-nn[:,0]],1);wl,wh=~np.isnan(lo),~np.isnan(hi);lo0,hi0=np.nan_to_num(lo),np.nan_to_num(hi);sm=.05
            def res(q):
                a,b,mid,d,th=geo(q);ea=((prj(a)-ctr)*nn).sum(-1);eb=((prj(b)-ctr)*nn).sum(-1);s=np.sqrt((ea-eb)**2+tw**2);mn=(ea+eb-s)/2;mx=(ea+eb+s)/2;sh=q.shape[:-1]
                nd=np.linalg.norm(d,axis=-1);L=nd.mean(-1);dd=Wdd@q[...,:2*K].reshape(*sh,K,2);k=dd/L[...,None,None]**2;t=q[...,2*K:]
                return np.concatenate([soft(mn-lo0)*wl,soft(mx-hi0)*wh,.006*(k-np.roll(k,1,-2)).reshape(*sh,-1),(nd/L[...,None]-1)*4,12*sm*(np.roll(t,-1,-1)-t),.25*np.cos(th),tie*(t-ref),.4*((((prj(a)+prj(b))/2-ctr)*tt).sum(-1)),((L-length)/.0025*(1 if closed else 2))[...,None]],-1)
            def jac(q):
                e=np.r_[np.full(2*K,1e-6),np.full(K,1e-5)];return ((res(q+np.diag(e))-res(q))/e[:,None]).T
            s=least_squares(res,q,jac=jac,max_nfev=12,x_scale=np.r_[np.full(2*K,.003),np.full(K,.2)]);q=s.x
            if verbose=='full': print(it,s.cost,s.nfev,s.status,s.optimality)
        if verbose=='full':
            ctr,nn,lo,hi=measure(q);print(np.c_[ctr,lo,hi,res(q)[:S],res(q)[S:2*S],np.degrees(geo(q)[4])].round(1))
        if verbose: print('start fit cost',round(s.cost,2),'length',np.linalg.norm(geo(q)[3],axis=1).mean())
        if best is None or s.cost<best[0]: best=(s.cost,q)
    q=best[1]
    # nodes at equal arc length
    a,b,mid,d,th=geo(q);f=np.linspace(0,1,2001)[:-1];cs=CubicSpline(tk,np.vstack([q[:2*K].reshape(K,2)]+[q[:2]]),bc_type='periodic');ct=CubicSpline(tk,np.r_[q[2*K:],q[2*K]],bc_type='periodic')
    P=cs(f);s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([P,P[:1]]),axis=0),axis=1))];u=np.interp(np.arange(N)/N*s[-1],s,np.r_[f,1.])
    c=cs(u);d=cs(u,1);t=ct(u);n=np.stack([-d[:,1],d[:,0]],1)/np.linalg.norm(d,axis=1)[:,None]
    w=np.linspace(-.5,.5,R)*width;X=np.zeros((N,R,3))
    for j in range(R):
        X[:,j,:2]=c+n*(np.cos(t)*w[j])[:,None];X[:,j,2]=C.zt+thick+width/2*np.abs(np.sin(t))+np.sin(t)*w[j]
    return X.reshape(-1,3),dict(length=s[-1],cost=best[0],theta=t)
