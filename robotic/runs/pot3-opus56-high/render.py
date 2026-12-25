"""camera.mp4 and novel.mp4: software-rendered robot, pot and kitchen."""
import numpy as np, cv2, subprocess
from geom import *
from phys import TOOL,half_gap
from init import Rz
SRGB=lambda b,g,r:np.array([b,g,r],float)
MAT=dict(pot=SRGB(158,146,104),band=SRGB(140,164,192),rim=SRGB(150,146,122),inner=SRGB(120,112,78),handle=SRGB(150,176,208),
 finger=SRGB(44,38,33),pad=SRGB(120,108,96),dark=SRGB(48,42,36),shell=SRGB(246,228,214),ring=SRGB(86,66,58),silver=SRGB(158,164,168),arm=SRGB(238,228,220),dot=SRGB(74,66,60),screw=SRGB(170,176,180),
 faucet=SRGB(120,114,106),wood=SRGB(130,170,205),white=SRGB(225,225,222),wall=SRGB(58,50,38),steel=SRGB(110,104,92),post=SRGB(120,140,155),black=SRGB(45,40,30),floor=SRGB(110,108,100))
L1=np.array([-.55,-.50,.67]); L1/=np.linalg.norm(L1); LS=np.array([.30,.90,-1.])  # key light, direction of the pot shadow
def loft(sec,n=40,p=4):
    a=np.linspace(0,2*np.pi,n,endpoint=False); V=[]; F=[]
    for z,hx,hy,e in sec:
        c,s=np.cos(a),np.sin(a); V.append(np.c_[hx*np.sign(c)*np.abs(c)**(2/e),hy*np.sign(s)*np.abs(s)**(2/e),np.full(n,z)])
    i=np.arange(n); j=(i+1)%n
    for q in range(len(sec)-1): F+=[np.c_[q*n+i,q*n+j,(q+1)*n+j],np.c_[q*n+i,(q+1)*n+j,(q+1)*n+i]]
    return np.concatenate(V),np.concatenate(F)
def cyl(a,b,r0,r1=None,n=24,caps=True):
    a,b=np.array(a,float),np.array(b,float); r1=r0 if r1 is None else r1; w=(b-a)/np.linalg.norm(b-a); u=np.cross(w,[1,0,0] if abs(w[0])<.9 else [0,1,0]); u/=np.linalg.norm(u); v=np.cross(w,u)
    t=np.linspace(0,2*np.pi,n,endpoint=False); c=np.outer(np.cos(t),u)+np.outer(np.sin(t),v); V,F=strip(a+c*r0,b+c*r1)
    if caps: V=np.r_[V,[a,b]]; i=np.arange(n); j=(i+1)%n; F=np.r_[F,np.c_[j,i,np.full(n,2*n)],np.c_[i+n,j+n,np.full(n,2*n+1)]]
    return V,F
def sphere(c,r,n=20):
    pr=[(max(r*np.sin(a),1e-3),-r*np.cos(a)) for a in np.linspace(0,np.pi,n//2+1)]; V,F=lathe(pr,n); return V+c,F
def prism(poly,x0,x1):  # polygon in (y,z), extruded along x
    P2=np.array(poly,float); n=len(P2); a=np.c_[np.full(n,x0),P2]; b=np.c_[np.full(n,x1),P2]; V,F=strip(a,b); f=[[0,i,i+1] for i in range(1,n-1)]; return V,np.r_[F,f,np.array(f)+n]
def robot_mesh(P,g,op,D):
    """gripper in the tool frame (z along the approach direction); g half gap [0.1 m], op recorded opening"""
    m=Mesh()
    m.add(*loft([(-.01,.385,.40,2.1),(.06,.35,.45,3.5),(.15,.31,.485,5),(.32,.27,.52,6),(.67,.27,.52,6),(.80,.265,.50,6),(.89,.24,.45,5),(.93,.19,.38,4)]),'shell')
    m.add(*cyl([0,0,-.07],[0,0,.02],.385),'ring')
    m.add(*cyl([0,0,-.62],[0,0,-.07],.375),'silver'); m.add(*cyl([0,0,-.345],[0,0,-.325],.379),'ring')
    m.add(*cyl([0,0,-1.75],[0,0,-.62],.40,.385),'arm')
    for (z,y,x) in ((.13,.334,-.25),(.32,.405,-.25),(.67,.408,-.25)):
        for s in (-1,1): m.add(*cyl([x-.045-(.05 if z<.2 else 0),s*y,z],[-.2,s*y,z],.021,n=8),'dot')
    m.add(*box([0,0,.96],[.12,.36,.06]),'dark')
    for s in (-1,1):
        yp=g+.268; z0=1.13; w=D['pad_w']*10
        m.add(*prism([(s*.36,.55),(s*(yp+.05),.80),(s*(yp+.07),1.04),(s*(yp-.05),1.16),(s*(yp-.13),1.02),(s*.24,.72)],-.13,.13),'dark')
        # finger: slightly pointed plate with a lighter pad on the inner side
        t=D['pad_t']*10; tip=z0+D['tip']*10
        m.add(*prism([(s*(g+.02),z0-.08),(s*(g+.02),tip),(s*(g+t*.6),tip),(s*(g+t),tip-.12),(s*(g+t+.03),z0-.05)],-w,w),'finger')
        m.add(*box([0,s*(g+.012),z0+D['tip']*10-.24],[w*.86,.012,.21]),'pad')
        for z in (z0-.04,z0+.09): m.add(*cyl([-.16,s*(g+.08),z],[-.10,s*(g+.08),z],.022,n=8),'screw')
    return m.done()
def arm_mesh(tool,Rt,P):
    """crude rest of the arm: wrist housing, forearm to the elbow, upper arm, base (kitchen frame)"""
    m=Mesh(); base=np.array(P['rob']['t']); W=tool+Rt@[0,0,-1.75]; k=np.clip((tool[0]-1.45)/3.2,0,1)
    C=tool+[-1.0,-.30,.72+.28*k]; E=C+np.array([-2.0-.3*k,-.25,1.8])
    m.add(*sphere(W,.42),'arm'); m.add(*cyl(W,C+[-.35,0,.35],.40,.44),'arm'); m.add(*sphere(C,.50),'arm'); m.add(*cyl(C,E,.50,.56),'arm'); m.add(*sphere(E,.6),'arm')
    m.add(*cyl(E,base+[-.1,0,.9],.55,.6),'arm'); m.add(*sphere(base+[-.1,0,.9],.62),'arm'); m.add(*cyl(base+[-.1,0,-1.2],base+[-.1,0,.9],.62),'arm'); return m.done()
def smooth_normals(V,F):
    n=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); l=np.linalg.norm(n,axis=1,keepdims=True); n=n/np.maximum(l,1e-12); vn=np.zeros_like(V)
    for k in range(3): np.add.at(vn,F[:,k],n*l)
    vn/=np.maximum(np.linalg.norm(vn,axis=1,keepdims=True),1e-12); return n,vn
def shade(cam,V,F,M,colors,ss,box=None,tex=None):
    """-> color (h,w,3) float, depth, mask"""
    d,i,b=raster(cam,V,F,ss,box); fn,vn=smooth_normals(V,F); ok=i>=0; f=F[i[ok]]; bb=b[ok]
    N=(vn[f]*bb[...,None]).sum(1); N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-9); X=(V[f]*bb[...,None]).sum(1)
    flat=fn[i[ok]]; sharp=np.abs((N*flat).sum(1))<.80; N[sharp]=flat[sharp]; view=cam.pos-X; view/=np.linalg.norm(view,axis=1,keepdims=True); N*=np.where((N*view).sum(1)<0,-1,1)[:,None]
    names=np.array(M)[i[ok]]; base=np.zeros((len(names),3)); 
    for k in np.unique(names): base[names==k]=colors[k]
    dif=np.clip(N@L1,0,1); amb=.80+.08*N[:,2]; hl=np.clip((N*((L1+view)/np.linalg.norm(L1+view,axis=1,keepdims=True))).sum(1),0,1)**40
    if tex is not None: base,amb,dif=tex(i[ok],bb,base,amb,dif)
    spec=np.where(np.isin(names,['shell','silver','arm','faucet','steel']),28,np.where(np.isin(names,['finger','dark']),12,6))
    c=base*(amb+.28*dif)[:,None]+(hl*spec)[:,None]; out=np.zeros(d.shape+(3,)); out[ok]=c; return out,d,ok,(names,X,N)
def robot_all(P,tool,Rt,g,op,D):
    a=robot_mesh(P,g,op,D); b=arm_mesh(tool,Rt,P); m=Mesh(); V=a.V@Rt.T+tool; m.V=np.r_[V,b.V]; m.F=np.r_[a.F,b.F+len(V)]; m.M=np.r_[a.M,b.M]; return m
def clean_background(first,plate,P,D,mask,tool,Rt,g):
    """first frame with the robot and the pot replaced by the empty scene (plate matched in brightness)"""
    cam=Cam(*[P['cam'][k] for k in ('f','r','cx','cy','R','pos')]); r=robot_all(P,tool,Rt,g,4,D); m=raster(cam,r.V,r.F,1)[1]>=0
    pm=mask>0; m=cv2.dilate((m|pm).astype(np.uint8),np.ones((9,9))); ys,xs=np.nonzero(pm)
    if len(xs): cv2.ellipse(m,(int(xs.mean()+9),int(ys.max()-3)),(int(np.ptp(xs)*.62),11),8,0,360,1,-1)
    hs=np.zeros_like(m); hs[:46,:70]=((first.min(2)>112)|(np.abs(first.astype(int)-plate).max(2)>45))[:46,:70]; m|=cv2.dilate(hs,np.ones((5,5)))
    a,b=first.astype(np.float32),plate.astype(np.float32); w=(1-m).astype(np.float32); k=(41,41)
    gain=(cv2.GaussianBlur(a*w[...,None],k,0)+2*1)/(cv2.GaussianBlur(b*w[...,None],k,0)+2*1); gain=np.where((cv2.GaussianBlur(w,k,0)<.05)[...,None],1,np.clip(gain,.8,1.25))
    al=cv2.GaussianBlur(m.astype(np.float32),(5,5),0)[...,None]; al=np.maximum(al,m[...,None]*(cv2.erode(m,np.ones((3,3)))[...,None]>0)); return np.clip(a*(1-al)+b*gain*al,0,255)
class PotTexture:
    """colour of the pot surface as seen in the first frame, re-used wherever that part of the surface is visible later"""
    def __init__(s,first,mask,P,pot,pose):
        s.pot=pot; ref=Cam(*[P['cam'][k] for k in ('f','r','cx','cy','R','pos')]); s.ref=ref; s.Rp,s.p=pose[1],np.asarray(pose[0])*10; s.V=pot.V@s.Rp.T+s.p
        s.d=raster(ref,s.V,pot.F,3)[0]; s.dn=cv2.erode(np.where(np.isfinite(s.d),s.d,99.).astype(np.float32),np.ones((11,11)));  s.fn=smooth_normals(s.V,pot.F)[1]; m=cv2.erode((mask>0).astype(np.uint8),np.ones((3,3))); s.w=cv2.GaussianBlur(m.astype(np.float32),(3,3),0); s.first=first.astype(np.float32); s.n=len(pot.F)
    def __call__(s,fi,bb,base,amb,dif):
        k=np.nonzero(fi<s.n)[0]; f=s.pot.F[fi[k]]; X=(s.V[f]*bb[k][...,None]).sum(1); N=(s.fn[f]*bb[k][...,None]).sum(1); p,z=s.ref.proj(X); v=s.ref.pos-X; v/=np.linalg.norm(v,axis=1,keepdims=True); face=np.abs((N*v).sum(1))
        n=len(k); g=lambda a:np.resize(np.pad(np.clip(a,-9,999),(0,-n%1024)),((n+1023)//1024,1024)).astype(np.float32); mp=lambda im,q=1:cv2.remap(im,g(p[:,0]),g(p[:,1]),q).reshape(-1,*im.shape[2:])[:n]
        u=np.clip(((p[:,0]+.5)*3).astype(int),0,s.d.shape[1]-1); w_=np.clip(((p[:,1]+.5)*3).astype(int),0,s.d.shape[0]-1)
        a=mp(s.w)*np.clip((face-.12)/.2,0,1)*(z<s.d[w_,u]+.03)*(z<s.dn[w_,u]+.22); sh=(amb[k]+.28*dif[k])[:,None]; c=mp(s.first)
        base=base.copy(); amb=amb.copy(); dif=dif.copy(); base[k]=base[k]*sh*(1-a[:,None])+c*a[:,None]*(.75+.25*sh/max(np.median(sh),.1)); amb[k]=1; dif[k]=0; return base,amb,dif
def planes(P): return P['z']['counter'],P['z']['stove'],P['z']['sink']
def surf_shadow(cam,P,V,F,ss):
    """soft pot/gripper shadow on counter, stove and sink floor: list of (alpha image)"""
    zc,zs,zk=planes(P); H,W=cam.H,cam.W; out=np.zeros((H,W),np.float32)
    lo=V[:,2].min(); insink=(SINK[0]<V[:,0].mean()<SINK[1]) and (SINK[2]<V[:,1].mean()<SINK[3])
    for z,reg in ((zc,'top'),(zk,'sink')):
        k=np.maximum(V[:,2]-z,0); S=V+LS*k[:,None]; S[:,2]=z+.003
        a=(raster(cam,S,F,1)[1]>=0).astype(np.float32); h=max(lo-z,0); a=cv2.GaussianBlur(a,(0,0),1.4+3.2*h)*(.30/(1+.3*h))
        hole=np.zeros((H,W),np.uint8); r=rrect(*SINK); q,_=cam.proj(np.c_[r,np.full(len(r),zc)]); cv2.fillPoly(hole,[np.round(q).astype(np.int32)],1); hole=cv2.GaussianBlur(hole.astype(np.float32),(3,3),0)
        top=np.zeros((H,W),np.uint8); c=np.array([[TOP[0]-.6,TOP[2],zc],[TOP[1],TOP[2],zc],[TOP[1],TOP[3],zc],[TOP[0]-.6,TOP[3],zc]]); q,_=cam.proj(c); cv2.fillPoly(top,[np.round(q).astype(np.int32)],1)
        out=np.maximum(out,a*(hole if reg=='sink' else (1-hole)*top))
    return out
def down(x,ss): h,w=x.shape[:2]; return x.reshape(h//ss,ss,w//ss,ss,-1).mean((1,3))
def frame(cam,bg,bgdepth,P,D,pot,pose,tool,Rt,g,op,colors,ss=3,shadow=True,tex=None):
    """composite the simulated bodies over a background with depth"""
    pos,R=pose; V=pot.V@R.T+np.asarray(pos)*10; r=robot_all(P,tool,Rt,g,op,D); Va=np.r_[V,r.V]; Fa=np.r_[pot.F,r.F+len(V)]; Ma=np.r_[pot.M,r.M]
    base=bg.copy()
    if shadow:
        gr=np.isin(r.M,['finger','dark','shell']); sh=surf_shadow(cam,P,Va,np.r_[pot.F,r.F[gr]+len(V)],ss); base*=(1-sh)[...,None]
    c,d,ok,_=shade(cam,Va,Fa,Ma,colors,ss,tex=tex); vis=ok&(d<bgdepth+.03); a=down(vis[...,None].astype(float),ss); col=down(c*vis[...,None],ss)
    return np.clip(base*(1-a)+col,0,255)
def fit_colors(first,P,pot,pose):
    """albedo of the pot materials from the first frame"""
    C=dict(MAT); cam=Cam(*[P['cam'][k] for k in ('f','r','cx','cy','R','pos')]); pos,R=pose; c,d,ok,(names,X,N)=shade(cam,pot.V@R.T+np.asarray(pos)*10,pot.F,pot.M,MAT,1)
    for k in ('pot','band','inner','rim'):
        m=np.zeros(ok.shape,bool); m[ok]=names==k
        if k!='rim': m=cv2.erode(m.astype(np.uint8),np.ones((2,2)))>0
        if k=='band': m&=first[...,2].astype(int)>first[...,0].astype(int)+12
        if m.sum()>25: C[k]=MAT[k]*np.clip(np.median(first[m],0)/np.maximum(np.median(c[m],0),1),.5,1.8)
    C['handle']=C['band']*1.05; return C
def static_scene(P):
    """textured proxies of the kitchen for the novel view"""
    zc,zs,zk=planes(P); m=Mesh(); st=occluder_static(P); 
    m.add(st.V[:-4],st.F[:-2],'wood'); r=rrect(*SINK); n=len(r); c=r.mean(0); s=[(1,zc),(.985,zc-.12),(.96,zk+.22),(.90,zk+.05),(.80,zk)]
    for (a,za),(b,zb) in zip(s[:-1],s[1:]): m.add(*strip(np.c_[c+(r-c)*a,np.full(n,za)],np.c_[c+(r-c)*b,np.full(n,zb)]),'steel')
    m.add(*fan(np.c_[c+(r-c)*.8,np.full(n,zk)]),'steel')
    x0,x1,y0,y1=STOVE; m.add([[x0,y0,zs],[x1,y0,zs],[x1,y1,zs],[x0,y1,zs]],[[0,1,2],[0,2,3]],'black')
    for a,b in (((x0,y0),(x1,y0)),((x1,y0),(x1,y1))): m.add([[*a,zs],[*b,zs],[*b,zc],[*a,zc]],[[0,1,2],[0,2,3]],'black')
    X0,X1,Y0,Y1=-.25,6.95,TOP[2],TOP[3]; q=lambda a,b,c,d,mt:m.add([a,b,c,d],[[0,1,2],[0,2,3]],mt)
    q([X0,Y0,zc],[X1,Y0,zc],[X1,Y0,zc-5],[X0,Y0,zc-5],'white'); q([X1,Y0,zc],[X1,Y1,zc],[X1,Y1,zc-5],[X1,Y0,zc-5],'wood')
    def grid(f,u,v,mt):
        A,B=np.meshgrid(u,v); n=len(u); V=f(A.ravel(),B.ravel()); k=(np.arange(len(v)-1)[:,None]*n+np.arange(n-1)).ravel(); m.add(V,np.r_[np.c_[k,k+1,k+n+1],np.c_[k,k+n+1,k+n]],mt)
    grid(lambda a,b:np.c_[a,np.full(len(a),Y1+.02),b],np.arange(-30,21,2.),np.arange(zc-5,14,1.5),'wall'); grid(lambda a,b:np.c_[a,b,np.full(len(a),zc-5)],np.arange(-30,21,2.),np.linspace(-8,Y1,9),'floor')
    m.add(*box([-.05,4.55,2.6],[.10,.72,2.6-zc]),'post')
    f=lambda a,b,r0,r1=None:m.add(*cyl(a,b,r0,r1),'faucet'); x,y=5.42,4.75
    f([x,y,zc],[x,y,zc+.07],.22); f([x,y,zc],[x,y,zc+.95],.135); f([x,y,zc+.95],[x,y,zc+1.45],.075); f([x,y,zc+.62],[x+.34,y,zc+.62],.08); f([x+.34,y,zc+.42],[x+.34,y,zc+.86],.035)
    a=np.linspace(0,np.pi,9); pth=np.c_[np.full(9,x),y-.32+.32*np.cos(a),zc+1.45+.32*np.sin(a)]
    for u,v in zip(pth[:-1],pth[1:]): f(u,v,.075)
    f(pth[-1],pth[-1]-[0,0,.32],.085); return m.done()
def novel_background(cam,ref,bg,P,ss):
    """project the cleaned first frame onto the proxies and look at them from the new camera"""
    m=static_scene(P); d,i,b=raster(cam,m.V,m.F,ss); ok=i>=0; X=(m.V[m.F[i[ok]]]*b[ok][...,None]).sum(1); names=m.M[i[ok]]
    c,_,_,_=shade(cam,m.V,m.F,m.M,MAT,ss); c=c[ok]; p,z=ref.proj(X); rd=raster(ref,m.V,m.F,2)[0]
    x,y=p[:,0],p[:,1]; inn=(x>1)&(x<ref.W-2)&(y>1)&(y<ref.H-2); u=np.clip(((x+.5)*2).astype(int),0,2*ref.W-1); v=np.clip(((y+.5)*2).astype(int),0,2*ref.H-1)
    rn=cv2.erode(np.where(np.isfinite(rd),rd,99.).astype(np.float32),np.ones((7,7))); vis=inn&(z<rd[v,u]+np.where(names=='wood',.3,.12))&((names!='steel')|(z<rn[v,u]+.3))&~np.isin(names,['faucet','floor'])
    # do not smear the tap onto the wall and the counter behind it
    fm=m.M=='faucet'; tap=cv2.dilate((raster(ref,m.V,m.F[fm],1)[1]>=0).astype(np.uint8),np.ones((9,9))); clean=cv2.inpaint(np.clip(bg,0,255).astype(np.uint8),tap,4,cv2.INPAINT_TELEA).astype(np.float32)
    n=len(x); g=lambda a:np.resize(np.pad(np.clip(a,-9,999),(0,-n%1024)),((n+1023)//1024,1024)).astype(np.float32); s=cv2.remap(clean,g(x),g(y),cv2.INTER_CUBIC).reshape(-1,3)[:n]
    w=np.clip(np.minimum(np.minimum(x,ref.W-1-x),np.minimum(y,ref.H-1-y))/10,0,1)*vis
    k=names=='wall'; 
    for nm in np.unique(names):  # match the untextured colour to the visible part
        a=(names==nm)&vis&(w>=1)
        if a.sum()>200: c[names==nm]*=np.clip(np.median(s[a],0)/np.maximum(np.median(c[a],0),1),.3,3)
    c=c*(1-w[:,None])+s*w[:,None]; out=np.zeros(d.shape+(3,)); out[ok]=c; return down(np.clip(out,0,255),ss),d
def write(path,fr,fps=5,size=None):
    import imageio_ffmpeg; h,w=fr[0].shape[:2]
    p=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','1','-crf','12','-pix_fmt','yuv420p',path],stdin=subprocess.PIPE)
    for f in fr: p.stdin.write(np.round(f).astype(np.uint8).tobytes())
    p.stdin.close(); assert p.wait()==0
