"""Start state of the band from the first frame: closed centre line of the mask, tilt of the ribbon from the local mask width."""
import numpy as np,cv2
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import gaussian_filter1d
from scene import *
def unproject(cam,uv):
    x=(np.asarray(uv,float)-np.array(cam.c))/cam.f; y=x.copy()
    for _ in range(30): r2=(y**2).sum(-1,keepdims=True); y=x/(1+cam.k[0]*r2+cam.k[1]*r2*r2)
    return np.concatenate([y,np.ones(y.shape[:-1]+(1,))],-1)@cam.R
def hole(m):
    n,l,s,_=cv2.connectedComponentsWithStats((~m).astype(np.uint8),connectivity=4); e=set(np.r_[l[0],l[-1],l[:,0],l[:,-1]].tolist())
    c=[k for k in range(1,n) if k not in e and s[k,4]>800 and (~m)[l==k].all()]; return (l==max(c,key=lambda k:s[k,4])) if c else None
def bridge(m,cover):
    """close a loop that is partly hidden: join the two loose ends with a smooth curve (they end at the robot)"""
    n,l,s,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8); big=[k for k in range(1,n) if s[k,4]>60]; m=np.isin(l,big)
    c=cv2.dilate(cover.astype(np.uint8),np.ones((9,9)))>0; n,l,s,ce=cv2.connectedComponentsWithStats((m&c).astype(np.uint8),connectivity=8); E=sorted([k for k in range(1,n) if s[k,4]>5],key=lambda k:-s[k,4]); ends=[]
    for k in E:
        p=np.argwhere(l==k)[:,::-1].mean(0); q=np.argwhere(m)[:,::-1]; q=q[np.hypot(*(q-p).T)<32]; d=p-q.mean(0); ends.append((p,d/(np.linalg.norm(d)+1e-9)))
    if len(ends)<2: return m
    best=max(((i,j) for i in range(len(ends)) for j in range(i)),key=lambda t:np.linalg.norm(ends[t[0]][0]-ends[t[1]][0])); (p,d),(q,e)=ends[best[0]],ends[best[1]]; L=np.linalg.norm(p-q); u=np.linspace(0,1,60)[:,None]
    c=(2*u**3-3*u**2+1)*(p-2*d)+(u**3-2*u**2+u)*L*d*1.3+(-2*u**3+3*u**2)*(q-2*e)-(u**3-u**2)*L*e*1.3; o=m.astype(np.uint8); cv2.polylines(o,[np.round(c).astype(np.int32)],False,1,7); return o>0
def centre_line(m):
    """cheapest closed path around the hole; cost falls with the distance to the edge of the mask"""
    h=hole(m); c=np.argwhere(h)[:,::-1]; dt=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5); hd=cv2.distanceTransform(h.astype(np.uint8),cv2.DIST_L2,5); cy,cx=np.unravel_index(hd.argmax(),hd.shape)
    x=cx                                          # cut: from the centre of the hole upwards or downwards, whichever crosses the mask once
    def runs(a): return int((np.diff(np.r_[0,a.astype(int)])==1).sum())
    up,dn=m[:cy,x],m[cy:,x]; ys=np.arange(cy) if runs(up)<=runs(dn) else np.arange(cy,m.shape[0]); cut=np.zeros_like(m); cut[ys,x]=True
    ix=-np.ones(m.shape,int); P=np.argwhere(m); ix[m]=np.arange(len(P)); co=1./(.3+dt)**2; I=[];J=[];W=[]
    for dy,dx in((0,1),(1,0),(1,1),(1,-1)):
        a=P; b=P+[dy,dx]; ok=(b[:,0]<m.shape[0])&(b[:,1]>=0)&(b[:,1]<m.shape[1]); a,b=a[ok],b[ok]; ok=m[b[:,0],b[:,1]]; a,b=a[ok],b[ok]
        x0,x1=np.minimum(a[:,1],b[:,1]),np.maximum(a[:,1],b[:,1]); on=np.isin(a[:,0],ys); keep=~((x0==x)&(x1==x+1)&on); a,b=a[keep],b[keep]
        I.append(ix[a[:,0],a[:,1]]);J.append(ix[b[:,0],b[:,1]]);W.append(np.hypot(dy,dx)*(co[a[:,0],a[:,1]]+co[b[:,0],b[:,1]])/2)
    G=coo_matrix((np.concatenate(W),(np.concatenate(I),np.concatenate(J))),shape=(len(P),)*2).tocsr(); cand=[y for y in ys if m[y,x] and m[y,x+1]]
    near=[y for y in cand]; y=max(near,key=lambda y:dt[y,x]); d,pr=dijkstra(G,directed=False,indices=ix[y,x],return_predecessors=True); k=ix[y,x+1]; path=[]
    while k>=0: path.append(P[k][::-1]); k=pr[k]
    p=np.array(path,float); return p,dt
def resample(p,n,closed=True):
    q=np.r_[p,p[:1]] if closed else p; s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; t=np.arange(n)*s[-1]/n; return np.stack([np.interp(t,s,q[:,k]) for k in range(q.shape[1])],1),s[-1]
def star(m,cover):
    """fallback when no closed path exists: median radius of the mask around the middle of its convex hull, gaps filled in"""
    h=cv2.convexHull(np.argwhere(m)[:,::-1].astype(np.float32))[:,0]; M=cv2.moments(h); c=np.array([M['m10'],M['m01']])/max(M['m00'],1e-6) if M['m00']>1 else h.mean(0)
    d=np.argwhere(m)[:,::-1]-c; r=np.hypot(*d.T); b=((np.arctan2(d[:,1],d[:,0])+np.pi)/(2*np.pi)*72).astype(int)%72; k=np.array([j for j in range(72) if (b==j).any()]); R=np.interp(np.arange(72),np.r_[k-72,k,k+72],np.tile([np.median(r[b==j]) for j in k],3)); R=np.maximum(gaussian_filter1d(R,1.5,mode='wrap'),6)
    t=(np.arange(72)+.5)/72*2*np.pi-np.pi; return c+R[:,None]*np.stack([np.cos(t),np.sin(t)],1)
def start_state(first,mask,cam,N,M,w,th,cover=None,flat=.0):
    """returns nodes (M,N,3), extra half width per station (the knot) and the image centre line"""
    m=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3)))>0; m0=m.copy()
    if cover is None: cover=np.zeros_like(m)
    if hole(m) is None: m=bridge(m,cover)
    k=5
    while hole(m) is None and k<90: m=cv2.morphologyEx(m0.astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))>0; k+=6
    try: p,dt=centre_line(m)
    except (ValueError,AttributeError,IndexError): m=m0; p=star(m,cover)
    q,_=resample(p,400); q=np.stack([gaussian_filter1d(q[:,k],5,mode='wrap') for k in(0,1)],1); q,Lp=resample(q,400)
    a=np.sum(q[:,0]*np.roll(q[:,1],-1)-np.roll(q[:,0],-1)*q[:,1]); q=q if a>0 else q[::-1]         # same turning sense for every run
    t=np.roll(q,-3,0)-np.roll(q,3,0); t/=np.linalg.norm(t,axis=1)[:,None]; n=np.stack([t[:,1],-t[:,0]],1)        # outward normal in the image
    # width across the line, both sides
    s=np.arange(0,22,.25); far=[]
    for sg in(1,-1):
        uv=q[:,None]+sg*n[:,None]*s[None,:,None]; v=cv2.remap(m.astype(np.float32),uv[...,0].astype(np.float32),uv[...,1].astype(np.float32),cv2.INTER_LINEAR).reshape(uv.shape[:2])>.5; far.append(np.where(v.all(1),s[-1],s[np.argmin(v,1)]))
    hid=cv2.remap(cv2.dilate(cover.astype(np.float32),np.ones((7,7))),q[:,0].astype(np.float32),q[:,1].astype(np.float32),cv2.INTER_LINEAR).reshape(-1)>.3
    q=q+n*np.clip(gaussian_filter1d(np.where(hid,0,(far[0]-far[1])/2),6,mode='wrap'),-4,4)[:,None]; wd=np.where(hid,np.nan,far[0]+far[1]); wd=np.where(np.isnan(wd),np.nanmedian(wd),wd); wd=gaussian_filter1d(wd,5,mode='wrap')
    zt=CAL['zt']; ray=unproject(cam,q); X=cam.p+ray*((zt+w*.4-cam.p[2])/ray[:,2])[:,None]
    T3=np.roll(X,-3,0)-np.roll(X,3,0); T3[:,2]=0; T3/=np.linalg.norm(T3,axis=1)[:,None]; n3=np.stack([T3[:,1],-T3[:,0],0*T3[:,0]],1); g=cam(X+n3*.002)-cam(X-n3*.002); n3*=np.sign((g[:,:2]*n).sum(1))[:,None]
    # tilt phi (0 = on edge, + = upper edge outwards): predicted width for a table of angles, smoothest path
    ph=np.radians(np.arange(-88,89,4.)); k=len(ph); e=np.array([0,0,1.]); C=np.zeros((400,k))
    for j,f in enumerate(ph):
        v=(np.cos(f)*e+np.sin(f)*n3)*w/2; u=(cam(X+v)-cam(X-v))[:,:2]; pw=np.abs((u*n).sum(1))+th*(np.abs(np.cos(f)))*cam.f/(cam.p[2]-X[:,2]); C[:,j]=((pw-np.minimum(wd,w*cam.f/(cam.p[2]-zt)))/1.5)**2+.15*(f/1.)**2
    A=((ph[:,None]-ph[None])/np.radians(5))**2; best=None
    B=C.copy(); 
    bk=np.zeros((800,k),int); c=np.zeros(k)
    for i in range(800): t2=c[None]+A; bk[i]=t2.argmin(1); c=t2.min(1)+C[i%400]; c-=c.min()
    j=int(c.argmin()); path=np.zeros(800,int)
    for i in range(799,-1,-1): path[i]=j; j=bk[i][j]
    f=np.zeros(400); 
    for i in range(200,600): f[i%400]=ph[path[i]]
    f=gaussian_filter1d(f,5,mode='wrap')
    ex=np.clip((wd-w*cam.f/(cam.p[2]-zt))/2,0,8)/(cam.f/(cam.p[2]-zt)); hz=zt+th/2+w/2*np.abs(np.cos(f))
    X=cam.p+ray*((hz-cam.p[2])/ray[:,2])[:,None]; Q=np.c_[X,f,ex]; s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.r_[X,X[:1]],axis=0),axis=1))]; ti=np.arange(N)*s[-1]/N; Q=np.stack([np.interp(ti,s,np.r_[Q[:,i],Q[0,i]]) for i in range(5)],1)
    X,f,ex=Q[:,:3],Q[:,3],Q[:,4]; T3=np.roll(X,-1,0)-np.roll(X,1,0); T3[:,2]=0; T3/=np.linalg.norm(T3,axis=1)[:,None]; o=X[:,:2].mean(0); n3=np.stack([T3[:,1],-T3[:,0],0*T3[:,0]],1); n3*=np.sign(np.sum((X[:,:2]-o)*n3[:,:2]))
    v=np.cos(f)[:,None]*e+np.sin(f)[:,None]*n3; c=(np.arange(M)/(M-1)-.5)*w; return X[None]+c[:,None,None]*v[None],ex,q,dict(phi=f,length=s[-1],mask=m)
