"""camera.mp4 (recorded view, background from the first frame) and novel.mp4 (fully synthetic view)."""
import numpy as np,cv2,imageio_ffmpeg
import geom as G,physics as P
BAND=(250,248,244);SS=2
def writer(path,w=640,h=480):
    g=imageio_ffmpeg.write_frames(path,(w,h),fps=10,codec='libx264',pix_fmt_in='bgr24',pix_fmt_out='yuv420p',output_params=['-crf','16','-threads','1'],macro_block_size=1);g.send(None);return g
def background(first,mask,rob):
    """first frame without band and arm: the floor behind them is filled in from its surroundings"""
    f=first.copy();S=G.Scene();j,g=G.robot_at(rob,0);G.add_arm(S,j,g)
    h=cv2.cvtColor(f,cv2.COLOR_BGR2HSV);pur=((h[...,0]>108)&(h[...,0]<145)&(h[...,1]>90)&(h[...,2]>60)).astype(np.uint8)
    pur=cv2.morphologyEx(pur,cv2.MORPH_OPEN,np.ones((3,3),np.uint8));n,l,st,_=cv2.connectedComponentsWithStats(pur);keep=np.zeros_like(pur)
    for i in range(1,n):
        if st[i,4]>150: keep[l==i]=1
    arm=((S.label()==3)|(keep>0)).astype(np.uint8);arm=cv2.morphologyEx(arm,cv2.MORPH_CLOSE,np.ones((31,31),np.uint8));arm=cv2.dilate(arm,np.ones((13,13),np.uint8))
    r=np.random.default_rng(0);F=cv2.GaussianBlur(f,(0,0),2).astype(float);out=f.astype(float);b=cv2.dilate((mask>127).astype(np.uint8),np.ones((13,13),np.uint8))
    k=((b|arm)==0).astype(np.float32);num=cv2.GaussianBlur(f.astype(np.float32)*k[...,None],(0,0),7);den=cv2.GaussianBlur(k,(0,0),7)[...,None]+1e-4
    e=cv2.GaussianBlur(b.astype(np.float32),(0,0),1.5)[...,None];out[:]=out*(1-(b>0)[...,None])+(b>0)[...,None]*(num/den+cv2.GaussianBlur(r.normal(0,3,f.shape),(0,0),.8))
    for row in (((192,224),(213,224),(234,224),(255,224)),((412,227),(434,227),(456,228),(477,228))):      # screws hidden by the band: copy a visible neighbour
        hid=[p for p in row if b[p[1]-3:p[1]+4,p[0]-3:p[0]+4].any()];see=[p for p in row if not b[p[1]-6:p[1]+7,p[0]-6:p[0]+7].any()]
        for x,y in hid:
            if see: u,v=see[0];out[y-6:y+7,x-6:x+7]=f[v-6:v+7,u-6:u+7]
    F=cv2.GaussianBlur(out,(0,0),2)
    for y in range(480):
        x=np.flatnonzero(arm[y])
        if len(x)==0: continue
        for run in np.split(x,np.flatnonzero(np.diff(x)>1)+1):
            a,c=max(run[0]-3,0),min(run[-1]+3,639);t=np.linspace(0,1,len(run))[:,None];out[y,run]=F[y,a]*(1-t)+F[y,c]*t+r.normal(0,1.2,(len(run),1))
    m=cv2.GaussianBlur((arm*255).astype(np.uint8),(0,0),2)[...,None]/255.;sm=cv2.GaussianBlur(out,(0,0),4);out=np.where(arm[...,None]>0,out*.4+sm*.6,out)
    return np.clip(out,0,255).astype(np.uint8)
def tube(pts,r,col,n=8):
    p=np.asarray(pts,float);t=np.gradient(p,axis=0);t/=np.linalg.norm(t,axis=1,keepdims=True)+1e-9;u=np.cross(t,[.31,.2,.93]);u/=np.linalg.norm(u,axis=1,keepdims=True)+1e-9;w=np.cross(t,u)
    a=np.linspace(0,2*np.pi,n,endpoint=False);V=(p[:,None]+r*(np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None])).reshape(-1,3);T=[]
    for i in range(len(p)-1):
        for k in range(n): A,B,C,D=i*n+k,i*n+(k+1)%n,(i+1)*n+k,(i+1)*n+(k+1)%n;T+=[(A,B,D),(A,D,C)]
    return V,np.array(T),col
def spline(P0,n=26):
    from scipy.interpolate import CubicSpline
    P0=np.asarray(P0);return CubicSpline(np.arange(len(P0)),P0)(np.linspace(0,len(P0)-1,n))
def cables(j,g):
    F=G.link_frames(j,g);at=lambda l,q:F[l][1]+F[l][0]@np.array(q,float);c=G.X[30:33]
    o=[tube(spline([at(5,c),at(5,c+[0,.018,.016]),at(5,c+[.0,.022,.055]),at(4,[-.03,0,.035]),at(3,[-.09,-.03,.03]),at(3,[-.03,-.035,.03]),at(2,[-.10,.03,.03])]),.0022,(35,30,30))]
    for k,col in enumerate(((235,235,235),(60,60,210))):
        o.append(tube(spline([at(4,[-.014,0,.03+.0016*k]),at(4,[-.03,.02,-.02]),at(3,[-.125,-.035,-.03+.0016*k]),at(3,[-.10,-.04,-.012]),at(3,[-.09,-.018,0])]),.0011,col))
    return o
_R=np.random.default_rng(5);THREADS=[(_R.random(),_R.integers(2),_R.uniform(-1,1),_R.uniform(.0015,.006),_R.uniform(-.5,.5)) for _ in range(30)]
def threads(X):
    """frayed threads at the edges of the band, carried along with the simulated surface (looks only)"""
    N,M=X.shape[:2];o=[]
    for s,e,a,l,b in THREADS:
        i=int(s*N)%N;k=(i+1)%N;j=0 if e==0 else M-1;p=X[i,j];t=X[k,j]-p;t=t/(np.linalg.norm(t)+1e-9);w=X[i,j]-X[i,1];w=w/(np.linalg.norm(w)+1e-9);n=np.cross(t,w)
        q=p+l*(w+a*t+b*n*.5)/np.sqrt(1+a*a+b*b*.25);o.append(tube([p-w*.001,(p+q)/2+n*b*.001,q],.00045,BAND,5))
    return o
def scene(S,X,j,g,cam,sc,pil=True):
    V,T=P.surface(X);S.add(V,T,1,G.shade(V,T,BAND,cam[1],two=True,amb=.92),cam,sc)
    G.add_static(S,2,cam,True,sc);G.add_arm(S,j,g,3,cam,True,sc)
    for V,T,c in threads(X): S.add(V,T,1,G.shade(V,T,c,cam[1],two=True,amb=.92),cam,sc)
    for V,T,c in cables(j,g): S.add(V,T,3,G.shade(V,T,c,cam[1],two=True),cam,sc)
def camera(path,Xs,rob,bg):
    w=writer(path);B=cv2.resize(bg,None,fx=SS,fy=SS,interpolation=cv2.INTER_CUBIC)
    for i,X in enumerate(Xs):
        j,g=G.robot_at(rob,i);S=G.Scene(640*SS,480*SS,B);scene(S,X,j,g,G.CAM,SS);l=S.label()[...,None];im=np.where((l==0)|(l==2),B,S.rgb())
        im=cv2.resize(im,(640,480),interpolation=cv2.INTER_AREA);w.send(np.ascontiguousarray(im).tobytes())
    w.close()
def look(eye,to,f):
    eye,to=np.array(eye,float),np.array(to,float);z=to-eye;z/=np.linalg.norm(z);x=np.cross(z,[0,0,1.]);x/=np.linalg.norm(x);return (np.array([x,np.cross(z,x),z]),eye,f,0.,0.,0)
NOVEL=look([-.10,-.40,.36],[.235,-.005,.015],560.)
def quad(c,h=.03):
    V,T=G.subdiv(np.array(c,float),[(0,1,2),(0,2,3)],h);return V,T
def novel_static(cam,sc):
    """floor plates, wall and wooden table"""
    S=G.Scene(640*sc,480*sc,np.full((480*sc,640*sc,3),(188,200,206),np.uint8));zf=G.ZF;bw=lambda q:np.asarray(q)@G.BOARD.T
    def put(c,col,lab,lit=1.,h=.03):
        V,T=quad(c,h);S.add(bw(V),T,lab,np.repeat((np.array(col)*lit)[None],len(V),0),cam,sc)
    yl,yr,xt,xs,xw,yc=G.YL,G.YR,G.XT,G.XS,G.XW,G.YC
    r=np.random.default_rng(1);y=-1.0
    while y<1.1:                                      # table: planks
        d=.06;put([[-.7,y,zf-.004],[xw+.5,y,zf-.004],[xw+.5,y+d,zf-.004],[-.7,y+d,zf-.004]],(150,190,214),4,r.uniform(.9,1.04),.08);y+=d
    for a,b in ((xt,xs),(xs,xw)):
        for c,d in ((yl,yc),(yc,yr)): put([[a+.0008,c+.0006,zf],[b-.0008,c+.0006,zf],[b-.0008,d-.0006,zf],[a+.0008,d-.0006,zf]],(62,54,44),5,1.0 if a==xt else .9)
    put([[xt,yl,zf-.002],[xw,yl,zf-.002],[xw,yr,zf-.002],[xt,yr,zf-.002]],(20,18,15),5)
    zt=zf+.20
    for c,d in ((yl,yc-.0008),(yc+.0008,yr)): put([[xw,c,zf],[xw,d,zf],[xw,d,zt],[xw,c,zt]],(44,38,32),6)
    return S
def novel(path,Xs,rob,cam=NOVEL):
    w=writer(path);st=novel_static(cam,SS);L=G.LIGHT
    for i,X in enumerate(Xs):
        j,g=G.robot_at(rob,i);S=G.Scene(640*SS,480*SS);S.z[:]=st.z;S.i[:]=st.i;S.c[:]=st.c
        # planar shadow on the floor
        sh=G.Scene(640*SS,480*SS);z=G.ZF+.0004;F=G.link_frames(j,g);pr=lambda V:np.c_[V[:,:2]-(V[:,2:]-z)/L[2]*L[None,:2],np.full(len(V),z)]
        V,T=P.surface(X);sh.add(pr(V),T,1,None,cam,SS)
        for m in G._A: R,p=F[m.link];sh.add(pr(m.V@R.T+p),m.T,1,None,cam,SS)
        for m in G._P: sh.add(pr(m.V),m.T,1,None,cam,SS)
        scene(S,X,j,g,cam,SS);im=S.rgb().astype(np.float32);l=S.label();s=cv2.GaussianBlur((sh.label()>0).astype(np.float32),(0,0),3*SS/2);k=np.where((l==4)|(l==5),1-.45*s,1.)
        im=cv2.resize(im*k[...,None],(640,480),interpolation=cv2.INTER_AREA);w.send(np.ascontiguousarray(np.clip(im,0,255).astype(np.uint8)).tobytes())
    w.close()
