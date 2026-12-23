"""Small CPU ray caster (numpy): UR5-like arm from inverse kinematics, T block, table; any camera."""
import numpy as np,cv2,os
from geom import rects,centroid,project,C0
HERE=os.path.dirname(os.path.abspath(__file__))
BLUE=(88,134,154);GREY=(80,77,73);DARK=(28,28,31);STICK=(46,49,58);STEEL=(168,166,163);TUBE=(150,148,146);RED=(180,32,36)  # RGB
ARM=dict(zh=.285,hb=.03,flange=.226,disk=.196)
def U(v):return v/np.linalg.norm(v)
def arm(tip,A=ARM):
    """primitives ('c',p0,p1,r0,colour,round-ends) for the arm with its stick straight down at tip"""
    x,y=tip;S=.109;zh=A['zh'];D=np.hypot(x,y);rho=np.sqrt(D*D-S*S);ph=np.arctan2(y,x)+np.arcsin(S/D)
    er=np.array([np.cos(ph),np.sin(ph),0]);es=np.array([np.sin(ph),-np.cos(ph),0]);ez=np.array([0,0,1.])
    P=lambda r,s,z:r*er+s*es+z*ez
    rw=rho-.0947;zs=A['hb']+.089;dx,dz=rw,zh-zs;L=np.hypot(dx,dz);a,b=.425,.392;L=min(L,a+b-1e-6)
    g=np.arctan2(dz,dx)+np.arccos(np.clip((a*a+L*L-b*b)/(2*a*L),-1,1));ex,ezz=a*np.cos(g),zs+a*np.sin(g)
    c=lambda p,q,r,col,rnd=0:('c',np.asarray(p,float),np.asarray(q,float),r,col,rnd);o=[]
    o+=[c((0,0,-.75),(0,0,A['hb']-.012),.047,(44,42,41)),c((0,0,A['hb']-.03),(0,0,A['hb']),.072,(110,106,100))]
    o+=[c(P(0,0,A['hb']),P(0,0,zs+.045),.060,GREY),c(P(0,0,zs+.045),P(0,0,zs+.066),.058,BLUE,1),c(P(0,0,zs),P(0,.15,zs),.058,GREY),c(P(0,.15,zs),P(0,.185,zs),.057,BLUE,1)]
    E0,E1=P(ex,.136,ezz),P(ex,.016,ezz);W0,W1=P(rw,.016,zh),P(rw,S,zh)
    u=U(E0-P(0,.136,zs));o+=[c(P(0,.136,zs),E0,.043,TUBE),c(P(0,.136,zs),P(0,.136,zs)+u*.09,.054,GREY),c(E0-u*.07,E0,.05,GREY)]
    o+=[c(E0+es*.045,E1-es*.03,.05,GREY),c(E0+es*.045,E0+es*.062,.049,BLUE,1),c(E1-es*.03,E1-es*.047,.049,BLUE,1)]
    u=U(W0-E1);o+=[c(E1,W0,.0375,TUBE),c(E1,E1+u*.08,.046,GREY),c(W0-u*.135,W0-u*.105,.041,DARK),c(W0-u*.058,W0,.040,GREY)]
    o+=[c(W0-es*.035,W1,.0405,GREY),c(W0-es*.035,W0-es*.058,.040,BLUE,1),c(W0+es*.044,W0+es*.047,.0412,STEEL)]
    T5=P(rho,S,zh)
    o+=[c(W1-er*.032,T5,.0405,GREY),c(W1-er*.032,W1-er*.056,.040,BLUE,1),c(W1+er*.044,W1+er*.047,.0412,STEEL)]
    B=lambda z:np.array([x,y,z])
    o+=[c(T5+ez*.012,B(A['flange']),.0405,GREY),c(T5+ez*.010,T5+ez*.040,.0415,BLUE,1),c(B(A['flange']),B(A['disk']+.012),.039,STEEL),
        c(B(A['disk']+.012),B(A['disk']-.006),.042,DARK),c(B(A['disk']),B(.0121),.0121,STICK,1)]
    br=B(A['disk']+.02)-es*.05*.9;o+=[c(B(A['disk']+.02)+es*.03+er*.012,B(A['disk']+.012)+es*.05+er*.012,.009,(120,118,116))]
    k0,k3=br,W0-u*.11-es*.045;k1=k0-es*.10+ez*.03;k2=W0-es*.13-ez*.0
    q=[(1-w)**3*k0+3*w*(1-w)**2*k1+3*w*w*(1-w)*k2+w**3*k3 for w in np.linspace(0,1,11)]
    o+=[c(q[i],q[i+1],.0045,(20,20,22),1) for i in range(10)]
    return o
class Cam:
    def __init__(s,f,R,t,k1=0.,ss=2):
        s.f,s.R,s.t,s.k1,s.ss=f,R,t,k1,ss;s.W,s.H=320*ss,240*ss
        u,v=np.meshgrid((np.arange(s.W)+.5)/ss-.5,(np.arange(s.H)+.5)/ss-.5);q=np.stack([u-C0[0],v-C0[1]],-1)/f;p=q.copy()
        for _ in range(5):p=q/(1+k1*(p**2).sum(-1,keepdims=True))
        d=np.concatenate([p,np.ones_like(p[...,:1])],-1)@R;s.d=d/np.linalg.norm(d,axis=-1,keepdims=True);s.o=-R.T@t
    def pix(s,X):
        q=np.asarray(X)@s.R.T+s.t;z=np.maximum(q[...,2:],.02);p=q[...,:2]/z;p=p*(1+s.k1*(p**2).sum(-1,keepdims=True));return (p*s.f+C0+.5)*s.ss
    @staticmethod
    def look(eye,at,f,ss=2):
        z=U(np.array(at,float)-eye);x=U(np.cross(z,[0,0,1.]));y=np.cross(z,x);R=np.array([x,y,z]);return Cam(f,R,-R@np.array(eye,float),0,ss)
SUN=U(np.array([.25,-.1,1.]))
def shade(col,n,d,spec=.12):
    l=.50+.38*np.clip(n@SUN,0,1)+.16*n[...,2]+.14*np.clip(-(n*d).sum(-1),0,1)
    h=U(SUN-np.array([-.5,0,-.6]));return np.asarray(col,float)*l[...,None]+255*spec*(np.clip(n@h,0,1)**30)[...,None]
class Frame:
    def __init__(s,cam,bg,z=None):s.c=cam;s.img=bg.astype(np.float32).copy();s.z=np.full(bg.shape[:2],1e9,np.float32) if z is None else z.copy()
    def put(s,sl,t,hit,n,col,spec=.12):
        z=s.z[sl];m=hit&(t<z)&(t>.02)
        if m.any():z[m]=t[m];s.img[sl][m]=np.clip(shade(col,n[m],s.c.d[sl][m],spec),0,255)
    def box2(s,X,r):
        q=np.asarray(X)@s.c.R.T+s.c.t;zm=q[:,2].min()-r
        if q[:,2].max()<.05:return None
        if zm<.1:return np.s_[0:s.c.H,0:s.c.W]
        p=s.c.pix(X);m=r*s.c.f*s.c.ss/zm*1.25+2;a=np.floor(p.min(0)-m).astype(int);b=np.ceil(p.max(0)+m).astype(int)
        a=np.maximum(a,0);b=np.minimum(b,[s.c.W,s.c.H]);return None if (b<=a).any() else np.s_[a[1]:b[1],a[0]:b[0]]
    def cyl(s,p0,p1,r,col,rnd):
        sl=s.box2([p0,p1],r)
        if sl is None:return
        d=s.c.d[sl];o=s.c.o-p0;L=np.linalg.norm(p1-p0);a=(p1-p0)/L;da=d@a;oa=o@a;dp=d-da[...,None]*a;op=o-oa*a
        A=(dp**2).sum(-1)+1e-12;B=dp@op;C=op@op-r*r;D=B*B-A*C;t=(-B-np.sqrt(np.maximum(D,0)))/A;h=oa+t*da
        s.put(sl,t,(D>0)&(h>=0)&(h<=L),(op+t[...,None]*dp)/r,col)
        for end,pc,sg in((0,p0,-1),(1,p1,1)):
            if rnd: # flattened round end (half-ellipsoid)
                k=1. if r<.02 else .35;q=s.c.o-pc;S=lambda v:v+np.multiply.outer(v@a,a)*(1/k-1);dd=S(d);qq=S(q)
                A=(dd**2).sum(-1);B=dd@qq;D=B*B-A*(qq@qq-r*r);t=(-B-np.sqrt(np.maximum(D,0)))/A;X=q+t[...,None]*d;n=S(S(X));n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9
                s.put(sl,t,(D>0)&((X@a)*sg>=0),n,col)
            else:
                with np.errstate(all='ignore'):t=((pc-s.c.o)@a)/da
                t=np.where(np.isfinite(t),t,-1);X=s.c.o+t[...,None]*d-pc;s.put(sl,t,((X**2).sum(-1)<=r*r)&(da*sg<0),np.broadcast_to(a*sg,d.shape),col)
    def box(s,lo,hi,p,col,sidecol=None,spec=.02):
        """axis-aligned box in a frame at (x,y) turned by th"""
        lo,hi=np.array(lo,float),np.array(hi,float);co,si=np.cos(p[2]),np.sin(p[2]);M=np.array([[co,-si,0],[si,co,0],[0,0,1]]);T=np.array([p[0],p[1],0.])
        X=np.array([[x,y,z] for x in(lo[0],hi[0]) for y in(lo[1],hi[1]) for z in(lo[2],hi[2])])@M.T+T;sl=s.box2(X,.002)
        if sl is None:return
        d=s.c.d[sl]@M;o=(s.c.o-T)@M;d=np.where(abs(d)<1e-9,1e-9,d);t1=(lo-o)/d;t2=(hi-o)/d;n_=np.minimum(t1,t2);t=n_.max(-1);f=np.maximum(t1,t2).min(-1);k=n_.argmax(-1)
        n=np.zeros(d.shape);np.put_along_axis(n,k[...,None],-np.sign(np.take_along_axis(d,k[...,None],-1)),-1)
        hit=t<f
        s.put(sl,t,hit&(k==2),n@M.T,col,spec);s.put(sl,t,hit&(k!=2),n@M.T,sidecol or col,spec)
    def T(s,shape,p,col):
        g=centroid(shape)
        for a,b,c,d in rects(shape):s.box((a,c-g[1],0),(b,d-g[1],shape[4]),p,col,tuple(np.array(col)*.88))
    def out(s):return np.clip(cv2.resize(s.img,(320,240),interpolation=cv2.INTER_AREA),0,255)
# --- soft ambient shadow on the table, on a ground raster
GX0,GY0,GR=-.05,-1.0,.01;GN=(110,190)
def shadow(prims,shape,p):
    m=np.zeros(GN,np.float32);g=lambda X:(int(round((X[1]-GY0)/GR*16)),int(round((X[0]-GX0)/GR*16)))
    for _,a,b,r,_,_ in prims[6:]:
        z=max(0,min(a[2],b[2]));w=.62*np.exp(-z/.35)
        if r<.006 or max(a[2],b[2])<.0:continue
        l=np.zeros(GN,np.float32);cv2.line(l,g(a-SUN*a[2]*.6),g(b-SUN*b[2]*.6),float(w),max(1,int(2*r/GR)),cv2.LINE_8,4)
        m=np.maximum(m,cv2.GaussianBlur(l,(0,0),max(.8,(.012+.17*z)/GR)))
    l=np.zeros(GN,np.float32);cz=centroid(shape);co,si=np.cos(p[2]),np.sin(p[2])
    for a,b,c,d in rects(shape):
        q=np.array([[a,c],[b,c],[b,d],[a,d]])-cz;q=np.c_[co*q[:,0]-si*q[:,1]+p[0],si*q[:,0]+co*q[:,1]+p[1]];cv2.fillConvexPoly(l,np.array([g(v) for v in q],np.int32),1.,cv2.LINE_8,4)
    return 1-np.clip(np.maximum(m,.22*cv2.GaussianBlur(l,(0,0),1.0)),0,.6)
def ground_maps(cam):
    """for each pixel the table point (nan above the horizon) and its distance"""
    with np.errstate(all='ignore'):t=-cam.o[2]/cam.d[...,2]
    t=np.where((cam.d[...,2]<-1e-3),t,np.nan);return cam.o+t[...,None]*cam.d,t
def sample(img,X,x0,y0,r):
    return cv2.remap(img,np.nan_to_num((X[...,1]-y0)/r,nan=-9).astype(np.float32),np.nan_to_num((X[...,0]-x0)/r,nan=-9).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
# table outline, corners measured from its image edges: far-left, far-right, near-right, near-left
TAB=np.array([[.272,-.60],[.253,.51],[.825,.51],[.86,-.60]])
def intable(X):
    x,y=X[...,0],X[...,1];f=(y+.6)/1.11;return (y>-.60)&(y<.51)&(x>.272+f*(.253-.272))&(x<.853+f*(.826-.853))
def camera_cam(c,ss=2):return Cam(c[0],cv2.Rodrigues(np.asarray(c[2:5],float))[0],np.asarray(c[5:8],float),c[1],ss)
def plate(first,maskT,c,shape,p0,tip0,A=ARM):
    """static picture without robot and block: stored clean plate, matched to the first frame, which wins where nothing moves"""
    b=cv2.imread(os.path.join(HERE,'plate.png'))[...,::-1].astype(np.float32);f=first.astype(np.float32)
    F=Frame(camera_cam(c,1),np.zeros((240,320,3)));
    for q in arm(tip0,A):F.cyl(*q[1:])
    cov=((F.z<1e8)|(maskT>0)).astype(np.uint8);near=cv2.dilate(cov,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(51,51)))>0;near[:26,125:206]=1
    far=~near;b*=np.clip(np.median(f[far]/np.maximum(b[far],8),0),.6,1.6)
    w=cv2.GaussianBlur((far&(np.abs(cv2.GaussianBlur(f-b,(0,0),1)).max(-1)>np.where(intable(ground_maps(camera_cam(c,1))[0]),40,14))).astype(np.float32),(0,0),1.2)[...,None]*far[...,None]
    return b*(1-w)+f*w
def block_colour(first,maskT):
    e=cv2.erode((maskT>0).astype(np.uint8),np.ones((5,5),np.uint8))>0;q=first[e].astype(float);return tuple(np.median(q[q.sum(1)>=np.median(q.sum(1))],0)*.95)
class CameraView:
    def __init__(s,pl,c,shape,col):
        s.c=camera_cam(c);s.shape=shape;s.col=col;s.bg=cv2.resize(pl,(640,480),interpolation=cv2.INTER_LINEAR);s.X,_=ground_maps(s.c);s.tab=intable(s.X)[...,None]
    def __call__(s,tip,p,A=ARM):
        P=arm(tip,A);sh=sample(shadow(P,s.shape,p),s.X,GX0,GY0,GR)[...,None];F=Frame(s.c,np.where(s.tab,s.bg*sh,s.bg))
        F.T(s.shape,p,s.col)
        for q in P[2:]:F.cyl(*q[1:])
        return F.out()
class NovelView:
    def __init__(s,pl,c,shape,col,eye=(1.22,-.92,.78),at=(.40,-.03,.10),f=285):
        s.c=Cam.look(eye,at,f);s.shape=shape;s.col=col
        R=.002;x0,y0=.2,-.65;gx,gy=np.meshgrid(x0+np.arange(350)*R,y0+np.arange(600)*R,indexing='ij');uv=project(c,np.stack([gx,gy,0*gx],-1)).astype(np.float32)
        # table texture seen by the real camera; keep off the table border and the clamps, replicate outwards
        tex=cv2.remap(pl.astype(np.float32),uv[...,0],uv[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        ok=(uv[...,0]>9)&(uv[...,0]<303)&(uv[...,1]>76)&(uv[...,1]<226);med=np.median(tex[ok],0);d=cv2.distanceTransformWithLabels((~ok).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)[1]
        lut=np.zeros((d.max()+1,3),np.float32);lut[d[ok]]=tex[ok];sm=cv2.GaussianBlur(lut[d],(0,0),14);tex=np.where(ok[...,None],tex,sm)
        s.X,t=ground_maps(s.c);s.tab=intable(s.X)
        # floor and walls
        o,dv=s.c.o,s.c.d;img=np.zeros(dv.shape,np.float32);z=np.full(t.shape,1e9,np.float32)
        with np.errstate(all='ignore'):
            tf=(-.75-o[2])/dv[...,2];tw=(-.75-o[0])/dv[...,0];ty=(1.6-o[1])/dv[...,1]
        for tt,col_ in((tf,(74,71,67)),(tw,(112,109,101)),(ty,(100,97,90))):
            m=(tt>0)&(tt<z);H=o+np.nan_to_num(tt,nan=0,posinf=0,neginf=0)[...,None]*dv;base=np.array(col_,np.float32)*np.ones_like(img)
            if tt is not tf:base[H[...,2]<-.60]=(48,46,43)
            img[m]=base[m];z[m]=tt[m]
        F=Frame(s.c,img,z)
        for x in(.32,.79):
            for y in(-.53,.44):F.box((x-.02,y-.02,-.75),(x+.02,y+.02,-.03),(0,0,0),(40,40,42))
        F.box((.27,-.60,-.03),(.84,.51,-.0005),(0,0,0),(120,118,115),(125,122,118))
        s.bg=F.img;s.z=F.z;m=s.tab&(t<s.z+.01);s.tm=m;s.bg[m]=sample(tex,s.X,x0,y0,R)[m];s.z[m]=t[m]
    def __call__(s,tip,p,A=ARM):
        P=arm(tip,A);sh=sample(shadow(P,s.shape,p),s.X,GX0,GY0,GR);b=s.bg.copy();b[s.tm]*=sh[s.tm][:,None];F=Frame(s.c,b,s.z);F.T(s.shape,p,s.col)
        for q in P:F.cyl(*q[1:])
        return F.out()
