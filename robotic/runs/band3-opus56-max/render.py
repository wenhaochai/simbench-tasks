"""camera.mp4 / novel.mp4: z-buffer renderer with a shadow map.  The scenery texture comes from IN/first.png with arm and band painted out."""
import numpy as np,cv2,imageio_ffmpeg
from scene import *
import engine
from core import band_mesh,static_mesh,robot_cover
LIGHT=np.array([-.25,-.30,1.]); LIGHT/=np.linalg.norm(LIGHT)
def tube(P,r,n=6):
    """triangle mesh of a tube along a polyline"""
    P=np.asarray(P,float); t=np.gradient(P,axis=0); t/=np.linalg.norm(t,axis=1)[:,None]+1e-12; a=np.cross(t,[.3,.5,.81]); a/=np.linalg.norm(a,axis=1)[:,None]+1e-12; b=np.cross(t,a); th=np.arange(n)*2*np.pi/n
    V=(P[:,None]+r*(np.cos(th)[None,:,None]*a[:,None]+np.sin(th)[None,:,None]*b[:,None])).reshape(-1,3); i=np.arange(len(P)-1)[:,None]*n; j=np.arange(n)[None]; k=(j+1)%n
    A,B,C,D=i+j,i+k,i+n+k,i+n+j; return V,np.concatenate([np.stack([A,B,C],-1).reshape(-1,3),np.stack([A,C,D],-1).reshape(-1,3)])
def bez(a,b,c,d,n=14):
    u=np.linspace(0,1,n)[:,None]; return (1-u)**3*a+3*u*(1-u)**2*b+3*u*u*(1-u)*c+u**3*d
def details(solids):
    """small parts that only matter for the picture: screws and horns, fixed to their link"""
    S=[]; SI=(205,212,215); F=CAL['feat']; f=lambda k:np.array(F[k])
    for k in('S1','S2'): S.append((5,cyl(f(k)-[0,.001,0],f(k)+[0,.0022,0],.0032,10),SI))
    p=np.array(JAW['pivot'])
    for y,s in((.0215,1),(-.0215,-1)):
        J=T(JAW['pivot'],rpy(P/2,0,0)); q=lambda v:(np.array(v)-J[:3,3])@J[:3,:3]
        for a in(45,135,225,315) if s>0 else (0,): d=np.array([np.cos(np.radians(a)),0,np.sin(np.radians(a))])*(.0075 if s>0 else 0); S.append((6,cyl(q(p+d+[0,y,0]),q(p+d+[0,y+s*.0018,0]),.0027 if s>0 else .006,10),SI))
    return S
def arm_mesh(A,solids,extra):
    V=[];Tr=[];C=[];n=0
    def add(v,t,c):
        nonlocal n; V.append(v);Tr.append(t+n);C.append(np.tile(np.array(c,float),(len(t),1)));n+=len(v)
    for l,(v,t,_),c,_ in solids: add(v@A[l,:3,:3].T+A[l,:3,3],t,c)
    for l,(v,t,_),c in extra: add(v@A[l,:3,:3].T+A[l,:3,3],t,c)
    w=lambda l,p:A[l,:3,:3]@np.array(p,float)+A[l,:3,3]; f=CAL['feat']; B=[np.array(f[k]) for k in('B1','B2','B3','B4')]; c5=np.array(f['C']); nrm=np.cross(B[1]-B[0],B[3]-B[0]); nrm/=np.linalg.norm(nrm); nrm*=np.sign(nrm[1])
    # camera cable (black) and servo leads (white, red, black)
    a=w(5,c5+nrm*.002); b=w(5,c5+nrm*.030+np.array([0,0,.022])); d=w(4,[.0,-.020,.052]); e=w(3,[-.105,.004,.050]); add(*tube(np.r_[bez(a,b,w(4,[.004,-.045,.066]),d),bez(d,w(4,[.0,.0,.060]),w(3,[-.125,.004,.056]),e)[1:]],.0021),(40,38,36))
    for k,col in enumerate(((235,238,238),(60,70,215),(45,42,40))):
        o=np.array([.0013*k,0,0]); add(*tube(bez(w(4,np.array([-.020,-.044,.040])+o),w(4,np.array([-.030,-.070,.078])+o),w(4,np.array([-.030,.010,.082])+o),w(3,np.array([-.115,-.012,.046])+o)),.0011),col)
    return np.concatenate(V),np.concatenate(Tr),np.concatenate(C)
def fray(X,ex,seed=3):
    """loose threads along the edges of the elastic (picture only)"""
    r=np.random.default_rng(seed); M,N=X.shape[:2]; k=np.argmax(ex) if ex.max()>5e-4 else 0; n=14; i=np.r_[r.integers(0,N,n),(k+r.integers(-3,4,6))%N]; e=np.r_[r.integers(0,2,n),r.integers(0,2,6)]; return i,e,r.uniform(.003,.007,len(i)),r.normal(size=(len(i),3))*.5
def fray_mesh(X,fr):
    i,e,L,z=fr; M=len(X); V=[];Tr=[];n=0
    for a,b,l,d in zip(i,e,L,z):
        w=X[-1,a]-X[0,a]; w/=np.linalg.norm(w)+1e-12; s=1 if b else -1; p=X[-1 if b else 0,a]; q=s*w+d*.6; q/=np.linalg.norm(q); v,t=tube(np.stack([p-s*w*.001,p+q*l*.5,p+q*l+d*.0006]),.00045,4); V.append(v);Tr.append(t+n);n+=len(v)
    return np.concatenate(V),np.concatenate(Tr)
SCREWS=[(x,y) for y,X in((11,(306,327,347,367)),(224,(192,213,235,257)),(226,(412,434,456,478))) for x in X]    # three hinge plates of the platform, image position
def plates(first,mask):
    """scenery without arm and band, and without the pegs too (texture for the other view)"""
    c=robot_cover(first).astype(np.uint8); n,l,s,_=cv2.connectedComponentsWithStats(c); 
    if n>1: c=(l==1+np.argmax(s[1:,4])).astype(np.uint8)
    cs,_=cv2.findContours(c,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); c=np.zeros_like(c); 
    for q in cs: cv2.drawContours(c,[cv2.convexHull(q)] if cv2.contourArea(q)<4e4 else [q],-1,1,-1)
    h=cv2.dilate(c,np.ones((13,13)))|cv2.dilate(mask.astype(np.uint8),np.ones((11,11))); h[:4][cv2.dilate(c,np.ones((3,31)))[:4]>0]=1; A=fill(first,h)
    for x,y in SCREWS:      # screws hidden in the first frame
        if h[y,x]: cv2.circle(A,(x*16,y*16),50,(196,203,205),-1,cv2.LINE_AA,4); cv2.line(A,(x*16-24,y*16+16),(x*16+24,y*16-16),(120,126,128),1,cv2.LINE_AA,4)
    cam=Camera(); g=np.zeros(first.shape[:2],np.uint8)
    for V,t,_ in static_mesh(): cv2.fillConvexPoly(g,cv2.convexHull(np.round(cam(V)[:,:2]).astype(np.int32)),1)
    return A,fill(A,cv2.dilate(g,np.ones((9,9))))
def fill(im,h):
    """smooth fill: small scale solution pushed up a pyramid, then a little grain"""
    s=cv2.resize(im,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); hs=cv2.resize(h,(s.shape[1],s.shape[0]),interpolation=cv2.INTER_NEAREST); hs=cv2.dilate(hs,np.ones((3,3))); f=cv2.inpaint(s,hs,4,cv2.INPAINT_NS); f=cv2.GaussianBlur(f,(0,0),1.5)
    f=cv2.resize(f,(im.shape[1],im.shape[0]),interpolation=cv2.INTER_CUBIC).astype(np.float32)+np.random.default_rng(0).normal(0,1.2,im.shape[:2])[...,None]; a=cv2.GaussianBlur(cv2.dilate(h,np.ones((3,3))).astype(np.float32),(0,0),1.5)[...,None]; a=np.maximum(a,h[...,None]); return np.clip(im*(1-a)+f*a,0,255).astype(np.uint8)
def grid(o,u,v,n,m):
    i,j=np.meshgrid(np.linspace(0,1,n+1),np.linspace(0,1,m+1),indexing='ij'); V=np.array(o,float)+i[...,None]*np.array(u,float)+j[...,None]*np.array(v,float); V=V.reshape(-1,3); a=(np.arange(n)[:,None]*(m+1)+np.arange(m)[None]).ravel(); return V,np.concatenate([np.stack([a,a+m+1,a+m+2],1),np.stack([a,a+m+2,a+1],1)])
def scenery(novel):
    """planes (kind 0 = textured from the plate) and pegs (kind 1)"""
    C=CAL; zt,xw,yl,yr=C['zt'],C['xw'],C['yl'],C['yr']; x0=-.075; G=[]
    G.append((grid([x0,yl,zt],[xw-x0,0,0],[0,yr-yl,0],24,20),0)); G.append((grid([xw,yl,zt],[0,yr-yl,0],[0,0,.25],20,16),2)); G.append((grid([-.5,-.8,zt-.006],[1.4,0,0],[0,1.6,0],40,44),3))
    if novel: G.append(((lambda b:(b[0],b[1]))(box([(x0+xw)/2,(yl+yr)/2,zt-.0032],[xw-x0,yr-yl,.0056])),4)); G.append(((lambda b:(b[0],b[1]))(box([xw+.0055,(yl+yr)/2,zt+.125],[.010,yr-yl,.25])),4))
    return G
class View:
    def __init__(s,cam,ss,plate,tex,first,novel):
        s.out=cam.size; s.cam=cam.scaled(ss); s.ss=ss; s.novel=novel; s.W,s.H=s.cam.size; V=[];Tr=[];K=[];n=0
        for (v,t),k in scenery(novel): V.append(v);Tr.append(t+n);K.append(np.full(len(t),k));n+=len(v)
        for v,t,_ in static_mesh(): V.append(v);Tr.append(t+n);K.append(np.full(len(t),1));n+=len(v)
        s.V,s.T,s.K=np.concatenate(V),np.concatenate(Tr),np.concatenate(K); s.P=s.cam(s.V); s.z0,s.i0,_=engine.raster(s.W,s.H,s.P,s.T,np.arange(len(s.T)))
        # world position of every scenery pixel (for shadows and texture)
        yy,xx=np.mgrid[0:s.H,0:s.W]; x=np.stack([(xx-s.cam.c[0])/s.cam.f,(yy-s.cam.c[1])/s.cam.f],-1).astype(np.float64); y=x.copy()
        for _ in range(12): r2=(y**2).sum(-1,keepdims=True); y=x/(1+s.cam.k[0]*r2+s.cam.k[1]*r2*r2)
        s.ray=np.concatenate([y,np.ones(y.shape[:-1]+(1,))],-1)@s.cam.R; X=s.cam.p+s.ray*np.minimum(s.z0,5)[...,None]; kind=np.where(s.i0>=0,s.K[np.maximum(s.i0,0)],-1); s.kind=kind; s.X0=X
        nrm=np.cross(s.V[s.T[:,1]]-s.V[s.T[:,0]],s.V[s.T[:,2]]-s.V[s.T[:,0]]); nrm/=np.linalg.norm(nrm,axis=1)[:,None]+1e-15; s.N0=nrm
        if novel:
            u=Camera()(X); samp=cv2.remap(tex,u[...,0].astype(np.float32),u[...,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); inside=(u[...,0]>2)&(u[...,0]<637)&(u[...,1]>2)&(u[...,1]<477)&(u[...,2]>0)
            dark=np.median(first[300:400,300:420].reshape(-1,3),0); base=np.empty_like(samp); base[:]=(212,206,200); base[kind==4]=dark*.9; base[kind==0]=dark*1.2; base[kind==2]=dark*.7
            wood=np.array([165,196,214.]); g=np.sin(X[...,0]*160+6*np.sin(X[...,1]*7)+3*np.sin(X[...,0]*37))*6; base[kind==3]=(wood+g[...,None])[kind==3]; k=((kind==0)|(kind==2))&inside; base[k]=samp[k]
            holes=(kind==2)&(np.hypot((X[...,1]+.0125)%.025-.0125,(X[...,2])%.025-.0125)<.0022)&~inside; base[holes]*=.4
            peg=kind==1; sh=.62+.38*np.clip((s.N0[np.maximum(s.i0,0)]@LIGHT),0,1); base[peg]=(np.array([95,205,45.])*sh[...,None])[peg]; s.bg=base
        else: s.bg=cv2.resize(plate,(s.W,s.H),interpolation=cv2.INTER_CUBIC).astype(np.float32)
        x=np.cross(LIGHT,[0,1,0]); x/=np.linalg.norm(x); s.LR=np.stack([x,np.cross(LIGHT,x),-LIGHT]); s.lp=s.V
        s.pu=np.median(first[robot_cover(first)].reshape(-1,3),0) if robot_cover(first).sum()>500 else np.array([238,82,92])
    def light(s,V,T):
        """depth from the light, orthographic 720 x 720 over the scene"""
        q=(V-[.2,0,0])@s.LR.T; return np.c_[q[:,0]*900+360,q[:,1]*900+360,q[:,2]+3.]
    def shadow(s,X,lz):
        q=(X-np.array([.2,0,0],np.float32))@s.LR.T.astype(np.float32); i=np.clip(q[...,0]*900+360.5,0,719).astype(np.int32); j=np.clip(q[...,1]*900+360.5,0,719).astype(np.int32); return (lz[j,i]<q[...,2]+2.994).astype(np.float32)
    def frame(s,V,T,C,soft):
        """V,T,C: moving bodies; soft: strength of the shadow on the scenery"""
        Pm=s.cam(V); z,ib=s.z0.copy(),np.full((s.H,s.W),-1,np.int32); z,ib=raster_on(s.W,s.H,Pm,T,z,ib); hit=ib>=0
        lz,_,_=engine.raster(720,720,s.light(V,T),T,np.zeros(len(T),int)); im=s.bg.copy();
        sh=s.shadow(s.X0[::2,::2].astype(np.float32),lz); sh=cv2.GaussianBlur(sh,(0,0),s.ss*2.2); sh=cv2.resize(sh,(s.W,s.H),interpolation=cv2.INTER_LINEAR); im*=(1-soft*sh)[...,None]
        n=np.cross(V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]]); n/=np.linalg.norm(n,axis=1)[:,None]+1e-15; k=ib[hit]; v=-s.ray[hit]; nn=n[k]; nn*=np.sign((nn*v).sum(1))[:,None]; X=s.cam.p+s.ray[hit]*z[hit][:,None]
        ss=np.zeros((s.H,s.W),np.float32); ss[hit]=s.shadow((X+nn*.002).astype(np.float32)[None],lz)[0]; ss=cv2.GaussianBlur(ss,(0,0),s.ss*1.2)[hit]
        d=np.clip(nn@LIGHT,0,1); f=.60+.12*nn[:,2]+.40*d*(1-.65*ss); im[hit]=C[k]*f[:,None]; o=cv2.resize(np.clip(im,0,255).astype(np.uint8),s.out,interpolation=cv2.INTER_AREA); return o
def raster_on(W,H,P,T,z,ib):
    P=engine.D(P); T=engine.I(T); ids=engine.I(np.arange(len(T))); engine.L.raster(W,H,engine.pd(P),len(T),engine.pi(T),engine.pi(ids),None,engine.pf(z),engine.pi(ib),None); return z,ib
def video(path,view,out,ex,A,solids,p,soft):
    W,H=view.out; w=imageio_ffmpeg.write_frames(path,(W,H),fps=10,codec='libx264',quality=8,macro_block_size=2,pix_fmt_in='bgr24',ffmpeg_log_level='error',output_params=['-threads','1']); w.send(None)
    solids=[(l,s,(view.pu*1.12 if c[0]-c[2]>90 else c),t) for l,s,c,t in solids]; extra=details(solids); fr=fray(out[0],ex); k=np.argmax(ex)
    for f in range(len(out)):
        Va,Ta,Ca=arm_mesh(A[f],solids,extra); Vb,Tb,_=band_mesh(out[f],ex,p['th'],p['w']); Vf,Tf=fray_mesh(out[f],fr); wc=np.array([250,246,238.])
        V=np.concatenate([Va,Vb,Vf]); T_=np.concatenate([Ta,Tb+len(Va),Tf+len(Va)+len(Vb)]); C=np.concatenate([Ca,np.tile(wc,(len(Tb),1)),np.tile(wc,(len(Tf),1))]); w.send(view.frame(V,T_,C,soft).tobytes())
    w.close()
def camera_video(path,first,mask,out,ex,A,solids,p):
    a,b=plates(first,mask); video(path,View(Camera(),2,a,b,first,False),out,ex,A,solids,p,.30)
def novel_video(path,first,mask,out,ex,A,solids,p):
    a,b=plates(first,mask); cam=look([-.10,-.50,.40],[.245,-.005,.005],760,(640,480)); video(path,View(cam,2,a,b,first,True),out,ex,A,solids,p,.40)
