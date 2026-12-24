import numpy as np, cv2, robot as rb, rope
from scipy.interpolate import CubicSpline
CAM_=rb.Cam()
def fine(P,n=100):
    L=rope.layout()[1]; s=np.linspace(0,L,len(P)); u=np.linspace(0,L,n); return u,CubicSpline(s,P)(u)
def zbuf(polys,shape):
    """depth image of convex parts given as (projected verts, depth) with triangle fill"""
    Z=np.full(shape,1e9,np.float32)
    for p,z,fa in polys:
        if (z<.05).any(): continue
        x0,y0=np.maximum(np.floor(p.min(0)).astype(int),0); x1=min(int(p[:,0].max())+2,shape[1]); y1=min(int(p[:,1].max())+2,shape[0])
        if x1<=x0 or y1<=y0: continue
        for f in fa:
            a,b,c=p[f]; ar=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
            if abs(ar)<1e-3: continue
            u0,v0=np.maximum(np.floor(p[f].min(0)).astype(int),0); u1=min(int(p[f][:,0].max())+2,shape[1]); v1=min(int(p[f][:,1].max())+2,shape[0])
            if u1<=u0 or v1<=v0: continue
            g,h=np.meshgrid(np.arange(u0,u1),np.arange(v0,v1)); w1=((g-a[0])*(c[1]-a[1])-(h-a[1])*(c[0]-a[0]))/ar; w2=((b[0]-a[0])*(h-a[1])-(b[1]-a[1])*(g-a[0]))/ar
            ins=(w1>=0)&(w2>=0)&(w1+w2<=1); iz=(1-w1-w2)/z[f[0]]+w1/z[f[1]]+w2/z[f[2]]; q=Z[v0:v1,u0:u1]; np.minimum(q,np.where(ins,1/np.where(ins,iz,1),1e9),out=q)
    return Z
def rope_mask(P,bp,bR,F,cam=CAM_):
    u,X=fine(P); r=rope.radius(u); q,z=cam.project(X); m=np.zeros((480,640),bool)
    if (z<.05).any(): r=np.where(z<.05,0,r)
    rp=np.clip(r*cam.f/np.maximum(z,.05),0,200)
    parts=[(cam.project(v@F[l][0].T+F[l][1])+(fa,)) for (l,n,v,c),fa in zip(rb.PARTS,rb.FACES) if l>=2]
    Z=zbuf(parts,(480,640)); Zr=np.full((480,640),1e9,np.float32)
    for k in range(len(u)):
        if rp[k]<=0: continue
        x,y=q[k]; R_=rp[k]
        if not(-R_<x<640+R_ and -R_<y<480+R_): continue
        x0,x1,y0,y1=max(int(x-R_),0),min(int(x+R_)+2,640),max(int(y-R_),0),min(int(y+R_)+2,480)
        if x1<=x0 or y1<=y0: continue
        g,h=np.meshgrid(np.arange(x0,x1),np.arange(y0,y1)); e=1-((g-x)**2+(h-y)**2)/R_**2
        zz=np.where(e>=0,z[k]-r[k]*np.sqrt(np.maximum(e,0)),1e9); np.minimum(Zr[y0:y1,x0:x1],zz,out=Zr[y0:y1,x0:x1])
    b,zb=cam.project(rope.ring(bp,bR[:,0]))
    if (zb>.05).all():
        bm=np.zeros((480,640),np.uint8); cv2.fillConvexPoly(bm,cv2.convexHull((np.clip(b,-2e3,2e3)*16).round().astype(np.int32)),1,cv2.LINE_8,4); Zr=np.where(bm>0,np.minimum(Zr,zb.mean()-.004),Zr)
    return (Zr<1e8)&(Zr<Z)
def masks(P,bp,bR,Fs): return np.array([rope_mask(P[k],bp[k],bR[k],Fs[k]) for k in range(len(P))])

# ---------------------------------------------------------------- shaded video (own software rasteriser, no GPU)
PLATE=rope.PLATE
LIGHT=np.array([.25,.15,1.]); LIGHT/=np.linalg.norm(LIGHT)
def facets(v):
    """merged planar facets of a convex point set: list of (vertex loop, outward normal)"""
    from scipy.spatial import ConvexHull
    h=ConvexHull(v); g={}
    for s,e in zip(h.simplices,h.equations): g.setdefault(tuple(np.round(e,3)),[]).append(s)
    o=[]
    for e,ss in g.items():
        n=np.array(e[:3]); n/=np.linalg.norm(n); i=np.unique(np.concatenate(ss)); c=v[i].mean(0); a=v[i[0]]-c; a/=np.linalg.norm(a); b=np.cross(n,a); w=v[i]-c
        o.append((v[i[np.argsort(np.arctan2(w@b,w@a))]],n))
    return o
def _extra():
    c=rb.cyl; D=(.10,.10,.12); S=(.45,.45,.47); o=[(5,c((.0365,-.030,.004),0,.0050,.0008),D)]
    for x,y in((-.026,-.021),(-.0145,-.021),(-.026,-.033),(-.0145,-.033)): o.append((6,c((x,y,-.0174),2,.0021,.0006),S))
    for x,y in((.026,-.022),(.020,-.045)): o.append((5,c((x,y,-.0163),2,.0014,.0005),D))
    return o
ROBOT=[(p[0],facets(p[2]),p[3]) for p in rb.PARTS]+[(l,facets(v),c) for l,v,c in _extra()]
def _nut():
    p=rope.P; a=np.arange(6)*np.pi/3; ho=p['ro']*.98; hi=.0062; h=p['hb']; O=np.c_[0*a,ho*np.cos(a),ho*np.sin(a)]; I=np.c_[0*a,hi*np.cos(a),hi*np.sin(a)]; X=np.array([h,0,0]); o=[]
    for k in range(6):
        j=(k+1)%6; m=O[k]+O[j]; m=m/np.linalg.norm(m); o+=[(np.array([O[k]-X,O[j]-X,O[j]+X,O[k]+X]),m),(np.array([I[k]-X,I[j]-X,I[j]+X,I[k]+X]),-m),
          (np.array([O[k]+X,O[j]+X,I[j]+X,I[k]+X]),np.array([1.,0,0])),(np.array([O[k]-X,O[j]-X,I[j]-X,I[k]-X]),np.array([-1.,0,0]))]
    return o
NUT=_nut()
class Canvas:
    def __init__(s,bg,cam,ss): s.cam=cam; s.ss=ss; s.im=cv2.resize(bg,None,fx=ss,fy=ss,interpolation=cv2.INTER_LINEAR).astype(np.float32); s.Z=np.full(s.im.shape[:2],1e9,np.float32)
    def pr(s,X): p,z=s.cam.project(X); return (p+.5)*s.ss-.5,z
    def facet(s,X,n,col):
        c=X.mean(0)
        if n@(s.cam.C-c)<=0: return
        p,z=s.pr(X)
        if (z<.04).any() or np.abs(p).max()>2e4: return
        H,W=s.Z.shape; x0,y0=np.maximum(np.floor(p.min(0)).astype(int)-1,0); x1=min(int(p[:,0].max())+2,W); y1=min(int(p[:,1].max())+2,H)
        if x1<=x0 or y1<=y0: return
        m=np.zeros((y1-y0,x1-x0),np.uint8); cv2.fillPoly(m,[((p-[x0,y0])*16).round().astype(np.int32)],1,cv2.LINE_8,4)
        a=np.linalg.lstsq(np.c_[p,np.ones(len(p))],1/z,rcond=None)[0]; g=a[0]*np.arange(x0,x1)[None]+a[1]*np.arange(y0,y1)[:,None]+a[2]; d=1/np.clip(g,1/z.max(),1/z.min())
        q=s.Z[y0:y1,x0:x1]; k=(m>0)&(d<q); q[k]=d[k]; v=(s.cam.C-c); v/=np.linalg.norm(v); hv=LIGHT+v; hv/=np.linalg.norm(hv)
        sh=.60+.30*max(n@LIGHT,0)+.12*max(n@v,0); s.im[y0:y1,x0:x1][k]=np.array(col[::-1])*235*sh+18*max(n@hv,0)**12
    def balls(s,X,r,col,tex):
        """rope: dense shaded spheres; col (n,3) rgb, tex = phase along the cord for the braid"""
        p,z=s.pr(X); H,W=s.Z.shape
        for k in np.flatnonzero(z>.05):
            R_=r[k]*s.cam.f/z[k]*s.ss; x,y=p[k]; x0,x1,y0,y1=max(int(x-R_),0),min(int(x+R_)+2,W),max(int(y-R_),0),min(int(y+R_)+2,H)
            if x1<=x0 or y1<=y0: continue
            u=(np.arange(x0,x1)-x)[None]/R_; w=(np.arange(y0,y1)-y)[:,None]/R_; e=1-u*u-w*w; d=np.where(e>0,z[k]-r[k]*np.sqrt(np.maximum(e,0)),1e9); q=s.Z[y0:y1,x0:x1]; m=d<q
            if not m.any(): continue
            nz=np.sqrt(np.maximum(e,0)); L=s.cam.R@LIGHT; sh=.62+.36*np.clip(u*L[0]+w*L[1]-nz*L[2],-.4,1)+.10*nz; sh=sh*(1+.05*np.sin(tex[k]+4*(u-w)))
            q[m]=d[m]; s.im[y0:y1,x0:x1][m]=(np.asarray(col[k])[::-1]*235*sh[...,None])[m]
def shadow(cam,X,r,z0=.0,shape=(480,640)):
    m=np.zeros(shape,np.float32); S=X.copy(); S[:,:2]-=LIGHT[:2]/LIGHT[2]*X[:,2:]; h=X[:,2]; S[:,2]=0; p,z=cam.project(S)
    for k in range(0,len(X),2):
        if z[k]>.05 and abs(p[k]).max()<3000:
            a=float(np.exp(-h[k]/.035)); t=np.zeros_like; c=tuple(int(v) for v in p[k]); R_=max(1,int(r[k]*1.25*cam.f/z[k])); x0,x1,y0,y1=max(c[0]-R_,0),max(min(c[0]+R_+1,shape[1]),0),max(c[1]-R_//2-1,0),max(min(c[1]+R_//2+2,shape[0]),0)
            m[y0:y1,x0:x1]=np.maximum(m[y0:y1,x0:x1],a)
    return cv2.GaussianBlur(m,(0,0),3.)*.42
CORD=np.array([.80,.78,.55]); FRAY=np.array([.84,.83,.68]); rng=np.random.default_rng(1); NOI=rng.normal(0,1,(4000,3))
def rope_points(P,seg):
    """centre line, coils of the four knots and frayed tails"""
    K,L=rope.layout(); u,X=fine(P,190); r=np.full(len(u),.0033); C=np.tile(CORD,(len(u),1)); T=u*2200.
    for a,b in((0,K[0]),(K[3],L)):
        m=(u>=a)&(u<=b); f=np.abs(u-(K[0] if a==0 else K[3]))/K[0]; r[m]=(.0033+.0024*np.clip(f*1.6,0,1))[m]; C[m]=CORD+(FRAY-CORD)*np.clip(f*2,0,1)[m][:,None]
    Xs,rs,Cs,Ts=[X],[r],[C],[T]
    for a,b in((0,K[0]*.6),(L-K[0]*.6,L)): # loose fibres
        i=np.flatnonzero((u>=a)&(u<=b)); i=np.repeat(i,11); n=len(i); Xs.append(X[i]+np.clip(NOI[:n],-1.8,1.8)*.0027); rs.append(np.full(n,.0016)); Cs.append(np.clip(FRAY*(1+.03*NOI[:n,:1]),0,1.05)); Ts.append(np.zeros(n))
    l=L/len(seg)
    for c in K:
        th=np.linspace(-2.5*np.pi,2.5*np.pi,64); ax=th/(2.5*np.pi)*.0050; i=np.clip(((c+ax)/l).astype(int),0,len(seg)-1); Xc=np.array([np.interp(c+ax,u,X[:,k]) for k in range(3)]).T
        rho=.0043*np.cos(np.clip(np.abs(th)/(2.5*np.pi),0,1)*1.2); Y=seg[i,:,1]; Z=seg[i,:,2]; Xs.append(Xc+rho[:,None]*(np.cos(th)[:,None]*Y+np.sin(th)[:,None]*Z)); rs.append(np.full(len(th),.0031)); Cs.append(np.tile(CORD*.97,(len(th),1))); Ts.append(th*3)
    return np.vstack(Xs),np.concatenate(rs),np.vstack(Cs),np.concatenate(Ts)
def frame(bg,cam,F,P,bp,bR,seg,links,ss=2):
    X,r,C,T=rope_points(P,seg); sX=[X]; sr=[r]
    for l,n,v,c in rb.PARTS:
        if 'finger' in n: w=v@F[l][0].T+F[l][1]; t=np.linspace(0,1,14)[:,None]; a,b=w[[0,1,5,6]].mean(0),w[[2,3,7,8]].mean(0); sX.append(a+t*(b-a)); sr.append(np.linspace(.004,.012,14))
    q=np.linspace(0,2*np.pi,16); sX.append(bp+.009*(np.cos(q)[:,None]*bR[:,1]+np.sin(q)[:,None]*bR[:,2])); sr.append(np.full(16,.005))
    b=bg*(1-shadow(cam,np.vstack(sX),np.concatenate(sr))[...,None]); cv=Canvas(b.astype(np.float32),cam,ss)
    for l,fs,c in ROBOT:
        if l in links:
            M,t=F[l]
            for V,n in fs: cv.facet(V@M.T+t,M@n,c)
    for V,n in NUT: cv.facet(V@bR.T+bp,bR@n,(.21,.21,.215))
    cv.balls(X,r,C,T); o=cv2.resize(cv.im,(640,480),interpolation=cv2.INTER_AREA); return np.clip(cv2.GaussianBlur(o,(0,0),.55),0,255).astype(np.uint8)
def look(C,to,f=560.):
    z=np.array(to,float)-C; z/=np.linalg.norm(z); x=np.cross(z,[0,0,1.]); x/=np.linalg.norm(x); Rm=np.array([x,np.cross(z,x),z]); return rb.Cam(Rm,-Rm@np.array(C,float),f,0.,0.,(320,240))
def novel_background(cam,bg):
    """table plane, backsplash and wall, textured with what the recorded camera sees of them"""
    g=np.stack(np.meshgrid(np.arange(640.),np.arange(480.)),-1); d=cam.rays(g.reshape(-1,2)); C=cam.C
    A,B=CAM_.unproject([[330,92],[630,133]],0.); e=(B-A)/np.linalg.norm(B-A); n=np.array([-e[1],e[0],0]); n*=np.sign(n@(CAM_.C-A)); r1=CAM_.rays([[330,21]])[0]; k=(n@(A-CAM_.C))/(n@r1); H=CAM_.C[2]+k*r1[2]
    with np.errstate(all='ignore'): tt=-C[2]/d[:,2]; tt[tt<=0]=1e9; tw=(n@(A-C))/(d@n); tw[tw<=0]=1e9
    tb=tt<=tw; X=C+d*np.minimum(np.minimum(tt,tw),1e3)[:,None]; p,z=CAM_.project(X); fr=(z>.02)
    # granite tile for what the camera never saw
    tile=bg[300:470,5:130].astype(np.float32); u=(X[:,0]*900).astype(int); v=(X[:,1]*900).astype(int); mi=lambda q,m:np.abs((q%(2*m-2))-(m-1)); fill=tile[mi(u,170),mi(v,125)]
    wall=np.tile(np.array([176.,172,176]),(len(X),1)); ok=fr&(p[:,0]>1)&(p[:,0]<638)&(p[:,1]>1)&(p[:,1]<478)&~((p[:,0]<215)&(p[:,1]<200))
    s=cv2.remap(bg,np.clip(p[:,0],0,639).astype(np.float32).reshape(480,640),np.clip(p[:,1],0,479).astype(np.float32).reshape(480,640),cv2.INTER_LINEAR).reshape(-1,3).astype(np.float32)
    w=cv2.GaussianBlur(ok.reshape(480,640).astype(np.float32),(0,0),4).reshape(-1,1); w=np.clip(w*2-1,0,1); zz=X[:,2]; base=np.where((tb|(zz<H))[:,None],fill,wall); out=s*w+base*(1-w); return np.clip(out,0,255).reshape(480,640,3)
def videos(O,img,P,bp,bR,arm,tt,only=None,deadline=460.):
    import time; T0=time.time(); done=0; total=2*len(P); ss=2
    import imageio_ffmpeg
    # background: the empty scene, taken from the first frame wherever neither robot nor rope was in the way
    F0=arm.links(tt[0]); d=cv2.GaussianBlur(np.abs(img.astype(np.float32)-PLATE).max(2),(0,0),2); far=np.zeros((480,640),np.uint8); far[:260,:285]=1; q,z=CAM_.project(P[0]); 
    for k in range(len(q)):
        if z[k]>.05: cv2.circle(far,tuple(int(v) for v in np.clip(q[k],-500,1500)),45,1,-1)
    w=cv2.GaussianBlur(((d<22)&(far==0)).astype(np.float32),(0,0),3)[...,None]; bg=img*w+PLATE*(1-w)
    nc=look([-.02,.34,.33],[.12,-.13,.035]); nb=novel_background(nc,bg)
    for name,b,cam,links in(('camera',bg,CAM_,(2,3,4,5,6)),('novel',nb,nc,(0,1,2,3,4,5,6))):
        if only and name not in only: continue
        wr=imageio_ffmpeg.write_frames(f'{O}/{name}.mp4',(640,480),fps=10,codec='libx264',quality=8,macro_block_size=8,pix_fmt_in='bgr24',ffmpeg_log_level='error'); wr.send(None)
        for k in range(len(P)):
            if done>10 and (time.time()-T0)/done*(total-done)>deadline-(time.time()-T0): ss=1   # slow machine: less anti-aliasing
            wr.send(frame(b,cam,arm.links(tt[k]),P[k],bp[k],bR[k],arm.seg[k],links,ss).tobytes()); done+=1
        wr.close()
