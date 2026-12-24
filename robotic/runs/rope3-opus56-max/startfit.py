"""Start state from the first frame: centre line of the rope mask, bead, arc-length model on the counter."""
P_K1=.95
import numpy as np,cv2
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scene import project,on_plane,EYE,C
from physics import sections
def path(mask):
    """geodesic centre line of the rope blob, pixels from one end to the other"""
    m=mask.astype(np.uint8); n,lb,st,_=cv2.connectedComponentsWithStats(m)
    if n>2: m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); n,lb,st,_=cv2.connectedComponentsWithStats(m)
    m=lb==1+np.argmax(st[1:,4]); ys,xs=np.nonzero(m); idx=-np.ones(m.shape,int); idx[ys,xs]=np.arange(len(ys)); I=[];J=[];W=[]
    for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
        y2,x2=ys+dy,xs+dx; ok=(y2<m.shape[0])&(x2<m.shape[1])&(y2>=0); a=np.where(ok)[0]; b=idx[y2[ok],x2[ok]]; g=b>=0; I.append(a[g]);J.append(b[g]);W.append(np.full(g.sum(),np.hypot(dx,dy)))
    G=coo_matrix((np.concatenate(W),(np.concatenate(I),np.concatenate(J))),shape=(len(ys),)*2).tocsr(); f=lambda d:np.where(np.isfinite(d),d,-1)
    a=np.argmax(f(dijkstra(G,False,0))); d=dijkstra(G,False,a); b=np.argmax(f(d)); s=d-dijkstra(G,False,b); s=(s-s.min())/2; P=[]
    for t in np.arange(1,s.max(),2.0):
        q=np.abs(s-t)<1.5
        if q.sum()>1: P.append([xs[q].mean(),ys[q].mean()])
    return np.array(P)
def refine(img,mask):
    """add rope-coloured (yellow) pixels that touch the given mask, drop shadow"""
    lab=cv2.cvtColor(cv2.GaussianBlur(img,(3,3),0),cv2.COLOR_BGR2LAB).astype(int); t=lab[...,2]-lab[...,1]+6; yel=((t>9)&(lab[...,0]>136))|((t>15)&(lab[...,0]>95)); near=cv2.dilate(mask.astype(np.uint8),np.ones((25,25),np.uint8))>0
    y=cv2.morphologyEx((yel&near).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); n,lb,st,_=cv2.connectedComponentsWithStats(y); keep=np.zeros(mask.shape,bool)
    for k in range(1,n):
        c=lb==k
        if st[k,4]>40 and (c&mask).sum()>.25*st[k,4]: keep|=c
    return keep
def bead_find(img,mask,U,ro):
    """disc of the bead's size along the centre line with the most dark pixels -> centre (px), radius (px)"""
    I=img.astype(int); dark=((I.max(2)<92)&(I.max(2)-I.min(2)<40)).astype(np.float32); best=(-1,None,None)
    for u in U[2:-2:2]:
        r=ro*518/np.linalg.norm(on_plane(u[None],np.array([ro]))[0]-EYE); R=int(np.ceil(r))+8; x,y=int(round(u[0])),int(round(u[1]))
        if x-R<0 or y-R<0 or x+R>=640 or y+R>=480: continue
        w=dark[y-R:y+R+1,x-R:x+R+1]; g=np.mgrid[-R:R+1,-R:R+1]; d=np.hypot(*g); k=(d<=r).astype(np.float32)-((d>r+1)&(d<=r+5))*.5; k/=(d<=r).sum()
        for dy in range(-6,7,2):
            for dx in range(-6,7,2): 
                v=(np.roll(k,(dy,dx),(0,1))*w).sum()-.004*np.hypot(dx,dy)
                if v>best[0]: best=(v,np.array([x+dx,y+dy],float),r)
    return best
def heights(L,K,sb,P):
    """resting height of the nodes: knots and bead carry the rope"""
    S=np.r_[0,np.cumsum(L)]; z=np.full(len(S),P['r_rope']+.0005)
    for i,k in enumerate(K):
        if k=='k': z[i]=z[i+1]=P['r_knot']
    kn=[(S[i]+S[i+1])/2 for i,k in enumerate(K) if k=='k']; zk=np.interp(S,np.r_[0,kn,S[-1]],np.r_[P['r_tuft'],[P['r_knot']]*4,P['r_tuft']]); far=np.min([np.abs(S-a) for a in kn],0); z=np.maximum(z,zk-np.clip(far-.012,0,None)*.12)
    zb=P['bead_ro']-P['hole']+P['r_rope']+.0004; z=np.maximum(z,zb-np.clip(np.abs(S-sb)-.004,0,None)*.22)
    # bead next to a knot: it carries the rope like the pivot of a seesaw, the short end stays in the air
    for side,kc in ((-1,kn[1]),(1,kn[2])):
        if abs(sb-kc)<.018: d=(S-sb)*side; z=np.where(d>0,np.maximum(z,P['zpiv']+P['up']*np.minimum(d,.045)),z)
    return z
def smooth(U,k):
    n=len(U); w=np.exp(-.5*(np.arange(-3*k,3*k+1)/k)**2); V=np.vstack([2*U[0]-U[3*k:0:-1],U,2*U[-1]-U[-2:-3*k-2:-1]]); return np.stack([np.convolve(V[:,c],w/w.sum(),'valid') for c in range(2)],1)[:n]
SEC=('t','k','l','k','m','k','l','k','t')
def find_knots(U,hw,bp,br,mm,arc,kc,total,gap,front=None):
    """wide places of the rope outside the bead, labelled with the four knots of the model so that bead, knots and
    ends agree best with the known layout. returns {knot number 0..3: (index on the path, weight)}, bead arc length"""
    n=len(U); w=hw/mm; w=np.convolve(np.r_[w[0],w,w[-1]],[.25,.5,.25],'valid'); d=np.linalg.norm(U-bp,axis=1); inside=np.where(d<br*.95)[0]; kb=int(np.argmin(d)); cand=[]
    if not len(inside): return {},None
    out_=np.r_[w[:inside[0]],w[inside[-1]+1:]]; thr=np.clip(1.35*np.percentile(out_,30),5.4,6.4)
    for sg,start in ((-1,inside[0]-1),(1,inside[-1]+1)):
        i=start
        while 0<=i<n:
            q=i
            while 0<=q<n and w[q]<=thr: q+=sg
            if not (0<=q<n): break
            e=q
            while 0<=e<n and w[e]>thr: e+=sg
            r=6.2*mm[q]/2; long_=abs(e-q)>2.6*r; closed=0<=e<n; c=(q+e-sg)/2 if closed and not long_ else q+sg*r*P_K1; near=abs(q-start)<=4
            if 1<=c<n-1: cand.append((int(round(c)),sg,.4 if near else 1.2,near))
            i=e
    if front is not None:                                       # knot seen in front of the bead
        c=int(np.argmin(np.linalg.norm(U-front,axis=1))); cand=[a for a in cand if not a[3]]+[(int(np.clip(c,1,n-2)),-1 if c<kb else 1,1.,True)]
    best=(1e9,None,{})
    for sb in np.arange(kc[1]+gap,kc[2]-gap+.0005,.001):
        lab={}; cost=.35*(min(abs(sb+arc[0]-arc[kb]),.03)+min(abs(sb+arc[-1]-arc[kb]-total),.03))+.3*min(sb-kc[1]-gap,kc[2]-gap-sb,.015); used={}
        for c,sg,wt,near in cand:
            p=sb+arc[c]-arc[kb]; ks=((1,) if sg<0 else (2,)) if near and front is not None else ((1,0) if sg<0 else (2,3)); k=min(ks,key=lambda k:abs(p-kc[k])); e=abs(p-kc[k])
            if e<.016 and (k not in used or e<used[k][0]): used[k]=(e,c,wt); 
            cost+=min(e,.02)*(1.5 if near and front is not None else .5 if near else 1)
        if cost<best[0]: best=(cost,sb,{k:(c,wt) for k,(e,c,wt) in used.items()})
    return best[2],best[1]
def fit(img,mask,P):
    """rope model on the counter fitted to the first frame.
    unknowns: node positions, bead position, height of raised ends, small stretch of the five sections"""
    L0,K=sections(P); S0=np.r_[0,np.cumsum(L0)]; n=len(S0); v,bp,br=bead_find(img,mask,path(mask),P['bead_ro']); yel=refine(img,mask); g=np.mgrid[0:img.shape[0],0:img.shape[1]]
    disc=(np.hypot(g[1]-bp[0],g[0]-bp[1])<=br+1) if v>.25 else np.zeros(mask.shape,bool); M=yel|disc
    if v<=.25: bp=None
    if M.sum()<.5*mask.sum(): M=mask
    U=path(M); edt=cv2.distanceTransform((yel&~disc).astype(np.uint8),cv2.DIST_L2,5); hw=np.array([edt[max(0,int(y)-3):int(y)+4,max(0,int(x)-3):int(x)+4].max() for x,y in U]); cut=lambda q:min(q[0],q[1],img.shape[1]-1-q[0],img.shape[0]-1-q[1])<6
    kid=[i for i,k in enumerate(K) if k=='k']; ew=[.15 if cut(U[0]) else .6,.15 if cut(U[-1]) else .6]
    q0=on_plane(U,np.full(len(U),.006)); a0=np.r_[0,np.cumsum(np.linalg.norm(np.diff(smooth(q0[:,:2],2),axis=0),axis=1))]; ok=(a0>(0 if cut(U[0]) else .0045))&(a0<a0[-1]-(0 if cut(U[-1]) else .0045))
    if ok.sum()>20: U=U[ok]; hw=hw[ok]
    Us=smooth(U,max(1,min(4,(len(U)-2)//3))); W=on_plane(Us,np.full(len(U),.006)); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(W,axis=0),axis=1))]; mm=C['f']/np.linalg.norm(W-EYE,axis=1)/1000
    kb=np.argmin(np.linalg.norm(U-bp,axis=1)) if bp is not None else len(U)//2; gap=P.get("gap",.0065); kc=(S0[kid]+S0[np.array(kid)+1])/2; lo,hi=kc[1]+gap,kc[2]-gap
    KN,sbk,front=({},None,None)
    if bp is not None:
        e2=cv2.distanceTransform(yel.astype(np.uint8),cv2.DIST_L2,5)*(np.hypot(g[1]-bp[0],g[0]-bp[1])<br*1.15); y_,x_=np.unravel_index(np.argmax(e2),e2.shape)
        if e2[y_,x_]/mm[kb]>5.2: front=np.array([x_,y_],float)
        KN,sbk=find_knots(U,hw,bp,br,mm,s,kc,S0[-1],gap,front)
    # initial arc-length map through bead and knots
    ax=[0,S0[-1]]; ay=[0,s[-1]]
    for k,(e,w) in KN.items(): ax.append(kc[k]); ay.append(s[e])
    if bp is not None:
        sb0=float(np.clip(sbk if sbk is not None else s[kb]/s[-1]*S0[-1],lo+.001,hi-.001)); ax.append(sb0); ay.append(s[kb])
    else: sb0=float(np.clip(s[kb]/s[-1]*S0[-1],lo+.001,hi-.001))
    o=np.argsort(ax); ax=np.array(ax)[o]; ay=np.maximum.accumulate(np.array(ay)[o]); c=np.interp(S0,ax,ay); q=np.array([np.interp(c,s,W[:,a]) for a in range(2)]).T; t=np.interp(c,s,np.arange(len(U)))
    D=np.gradient(Us,axis=0); D/=np.linalg.norm(D,axis=1)[:,None]+1e-9; p=np.r_[q.ravel(),np.zeros(5),0,0,sb0]; ks=np.array([3. if 'k' in (K[i],K[i+1]) else 1. for i in range(n-2)])
    m1,m2=kid[1],kid[2]+1; rA=np.clip((S0[m1]-S0)/S0[m1],0,1); rB=np.clip((S0-S0[m2])/(S0[-1]-S0[m2]),0,1)
    sec=np.zeros(n-1,int); sec[kid[0]+1:kid[1]]=1; sec[kid[1]+1:kid[2]]=2; sec[kid[2]+1:kid[3]]=3; sec[kid[3]+1:]=4; isk=np.zeros(n-1,bool); isk[kid]=True
    def geom(p):
        L=np.where(isk,L0,L0*np.exp(p[2*n:2*n+5])[sec]); X=np.zeros((n,3)); X[:,:2]=p[:2*n].reshape(n,2); X[:,2]=heights(L,K,p[-1],P)+rA*max(p[-3],0)+rB*max(p[-2],0); return X,L
    for it in range(6):
        u,_=project(geom(p)[0]); w=8 if it<2 else 5; j=np.zeros(n,int)
        for i in range(n):
            a=int(np.clip(t[i]-w,0,len(U)-1)); b=int(np.clip(t[i]+w+1,1,len(U))); j[i]=a+np.argmin(((Us[a:b]-u[i])**2).sum(1))
        t=np.maximum.accumulate(j).astype(float); nr=np.c_[-D[j][:,1],D[j][:,0]]; tg=Us[j]
        def res(p):
            X,L=geom(p); S=np.r_[0,np.cumsum(L)]; u,_=project(X); e=np.diff(X[:,:2],axis=0); l=np.linalg.norm(e,axis=1); lz=np.sqrt(np.maximum(L**2-np.diff(X[:,2])**2,1e-8)); th=np.arctan2(e[:-1,0]*e[1:,1]-e[:-1,1]*e[1:,0],(e[:-1]*e[1:]).sum(1))
            r=[((u-tg)*nr).sum(1),(l-lz)*8000,th*ks*2.2,np.diff(th)*1.2,(u[0]-Us[0])*ew[0],(u[-1]-Us[-1])*ew[1],((u-tg)*D[j]).sum(1)*.04,p[2*n:2*n+5]/np.array([.10,.05,.03,.05,.10])]
            for k,(e_,w_) in KN.items(): i=kid[k]; r.append(((u[i]+u[i+1])/2-(front if front is not None and k in (1,2) and w_==1. else U[e_]))*w_)
            if bp is not None: r.append((project(np.array([[np.interp(p[-1],S,X[:,0]),np.interp(p[-1],S,X[:,1]),P['bead_ro']+.0008]]))[0][0]-bp)*1.5)      # the bead rests on its flat side, the rope lies low in its hole
            lo_,hi_=S[kid[1]]+.005+gap,S[kid[2]]+.005-gap; r.append([3000*max(0,lo_-p[-1]),3000*max(0,p[-1]-hi_),p[-3]*60,p[-2]*60,min(p[-3],0)*2000,min(p[-2],0)*2000]); return np.concatenate(r)
        r=least_squares(res,p,x_scale=np.r_[np.full(2*n,.005),np.full(5,.05),.005,.005,.005],max_nfev=10); p=r.x
    X,L=geom(p); return dict(cost=r.cost,X=X,L=L,K=K,sb=p[-1],U=Us,front=front,KN={k:U[e] for k,(e,w) in KN.items()},bp=bp,g=p[2*n:2*n+5])
