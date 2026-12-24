"""CPU z-buffer painter. All textures come from IN/first.png at run time."""
import numpy as np, cv2
from kin import *
from geo import polys, hull
W_,H_=640,480
class Cam:
    def __init__(s,R,c,f,k1=0.,scale=1):
        s.R,s.c,s.f,s.k1,s.s=R,np.asarray(c,float),f,k1,scale
        w,h=W_*scale,H_*scale;u,v=np.meshgrid((np.arange(w)+.5)/scale-.5,(np.arange(h)+.5)/scale-.5)
        x=(u-320)/f;y=(v-240)/f;x0,y0=x,y
        for _ in range(5):
            r=x*x+y*y;x=x0/(1+k1*r);y=y0/(1+k1*r)
        s.ray=np.stack([x,y,np.ones_like(x)],-1).astype(np.float32);s.wray=(s.ray@R.astype(np.float32))
    def cam(s,X):return (np.atleast_2d(X)-s.c)@s.R.T
    def px(s,Y):
        x=Y[:,:2]/Y[:,2:];r=(x**2).sum(1,keepdims=True);return (x*(1+s.k1*r)*s.f+[320,240])
def nearclip(X,Y,z=.03):
    if (Y[:,2]>z).all():return X,Y
    o=[];q=[]
    for i in range(len(Y)):
        j=(i+1)%len(Y);a,b=Y[i,2]-z,Y[j,2]-z
        if a>0:o.append(X[i]);q.append(Y[i])
        if a*b<0:t=a/(a-b);o.append(X[i]+t*(X[j]-X[i]));q.append(Y[i]+t*(Y[j]-Y[i]))
    return np.array(o),np.array(q)
class Tex:
    """texture on plane origin o, axes a,b (unit) with extents la,lb; stored as image [b,a]"""
    def __init__(s,im,la,lb):s.im,s.la,s.lb=im,la,lb
class Painter:
    def __init__(s,cam,bg,ids=False):
        s.c=cam;s.im=bg.astype(np.float32).copy();s.z=np.full(bg.shape[:2],1e9,np.float32);s.id=np.zeros(bg.shape[:2],np.uint8);s.ids=ids
    def poly(s,X,col,frame=None,tex=None,id=0,bias=0.):
        """X (n,3) planar polygon in world; frame=(o,a,b) world for textures"""
        X=np.asarray(X,float);Y=s.c.cam(X);X,Y=nearclip(X,Y)
        if len(Y)<3:return
        n=np.cross(Y[1]-Y[0],Y[2]-Y[0]);ln=np.linalg.norm(n)
        if ln<1e-14:return
        n/=ln;d=n@Y[0]
        if abs(d)<.0015:return
        U=s.c.px(Y)*s.c.s;sh=8
        if not np.isfinite(U).all() or np.abs(U).max()>2e4:U=np.clip(U,-2e4,2e4)
        h,w=s.z.shape;x0,y0=np.floor(U.min(0)).astype(int);x1,y1=np.ceil(U.max(0)).astype(int)+1
        x0,y0=max(x0,0),max(y0,0);x1,y1=min(x1+1,w),min(y1+1,h)
        if x0>=x1 or y0>=y1:return
        m=np.zeros((y1-y0,x1-x0),np.uint8);cv2.fillPoly(m,[np.round((U-[x0,y0])*2**sh).astype(np.int32)],1,cv2.LINE_8,sh)
        den=s.c.ray[y0:y1,x0:x1]@n.astype(np.float32);den=np.where(np.abs(den)<1e-6,1e-6,den);z=np.clip(d/den,Y[:,2].min(),Y[:,2].max())-bias
        Z=s.z[y0:y1,x0:x1];m=(m>0)&(z>0)&(z<Z)
        if not m.any():return
        Z[m]=z[m];s.id[y0:y1,x0:x1][m]=id
        if s.ids:return
        if tex is not None:
            o,a,b=frame;P=s.c.wray[y0:y1,x0:x1][m]*(z[m][:,None]+bias)+s.c.c-o
            th,tw=tex.im.shape[:2];u=(P@a)/tex.la*(tw-1);v=(P@b)/tex.lb*(th-1)
            k=len(u);q=-k%1000;rs=lambda a:np.pad(a.astype(np.float32),(0,q)).reshape(-1,1000)
            c=cv2.remap(tex.im,rs(u),rs(v),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101).reshape(-1,3)[:k]
            s.im[y0:y1,x0:x1][m]=c*np.float32(col if np.ndim(col)==0 else 1)
        else:s.im[y0:y1,x0:x1][m]=col
    def prism(s,A,B,col,id=0,L=np.array([.25,.65,.72])):
        """convex prism between corresponding outlines A and B (n,3)"""
        c=(A.mean(0)+B.mean(0))/2;n=len(A)
        F=[A,B]+[np.array([A[i],A[(i+1)%n],B[(i+1)%n],B[i]]) for i in range(n)]
        for f in F:
            N=np.cross(f[1]-f[0],f[2]-f[0]);q=np.linalg.norm(N)
            if q<1e-14:continue
            N=N/q;N=N*np.sign(N@(f.mean(0)-c)+1e-12)
            if N@(s.c.c-f.mean(0))<=0:continue
            s.poly(f,np.asarray(col)*(.62+.5*max(0,N@L)),id=id)
    def box(s,T,lo,hi,col,id=0):
        R,o=T;x0,y0,z0=lo;x1,y1,z1=hi
        q=np.array([[x0,z0],[x1,z0],[x1,z1],[x0,z1]])
        s.prism(o+np.c_[q[:,0],[y0]*4,q[:,1]]@R.T,o+np.c_[q[:,0],[y1]*4,q[:,1]]@R.T,col,id)
OR=np.array([28,72,205.]);BK=np.array([33,30,29.]);SV=np.array([205,205,205.]);WD=np.array([150,178,205.]);CB=np.array([60,76,108.]);ST=np.array([222,226,228.])
# outlines of the printed gripper parts in first.png of the standard rest pose, as local (x,z) metres are derived in gripshape.npz
import os,json
SH=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'gripshape.json')))
def disc(s,T,c,r,col,nrm=1,n=14):
    R,o=T;a=np.arange(n)*2*np.pi/n;s.poly(o+np.c_[c[0]+r*np.cos(a),np.full(n,c[1]),c[2]+r*np.sin(a)]@R.T,col,id=9)
def robot(s,p,q,g,grip_only=False):
    F=frames(p,q,g)
    def ex(T,O,y0,y1,col,id,tap=None):
        O=np.array(O);R,o=T;y0=np.broadcast_to(y0,len(O));y1=np.broadcast_to(y1,len(O))
        s.prism(o+np.c_[O[:,0],y0,O[:,1]]@R.T,o+np.c_[O[:,0],y1,O[:,1]]@R.T,col,id)
    for part in SH:
        ex(F[part['frame']],part['xz'],part['y0'],part['y1'],np.array(part['col'],float),8)
    if grip_only:return
    dS,dE,dW=p['dS'],p['dE'],p['dW'];L2=p['L2'];w=.038;pl=.004
    # wrist: motor block in frame H, black bracket plates
    H=F['H'];s.box(H,(-.012,dW-.003,-.011),(.036,dW-.0005,.011),BK,9);s.box(H,(-.012,dW-w,-.011),(.036,dW-w+.003,.011),BK,9)
    s.box(H,(.028,dW-w,-.011),(.033,dW,.011),BK,9);s.box(H,(.033,dW-w+.004,.014),(.062,dW-.008,.052),BK*1.15,9)
    T=F['L2'];s.box(T,(L2-.036,dW-w,-.016),(L2+.010,dW-.003,.014),BK,9);s.box(T,(L2-.040,dW-w-.001,-.017),(L2-.033,dW-.001,.015),BK*.8,9)
    s.box(T,(-.011,dE-.003,-.012),(L2-.036,dE,.012),BK*1.1,9);s.box(T,(-.011,dE-w,-.012),(L2-.036,dE-w+.003,.012),BK*1.1,9);s.box(T,(.030,dE-w,-.012),(.034,dE,.012),BK*.8,9)
    T=F['L1'];s.box(T,(L1-.036,dE-w,-.013),(L1+.010,dE-.003,.016),BK,9);s.box(T,(L1-.040,dE-w-.001,-.014),(L1-.033,dE-.001,.017),BK*.8,9)
    s.box(T,(-.011,dS-.003,-.012),(L1-.036,dS,.012),BK*1.1,9);s.box(T,(-.011,dS-w,-.012),(L1-.036,dS-w+.003,.012),BK*1.1,9);s.box(T,(.030,dS-w,-.012),(.034,dS,.012),BK*.8,9)
    for T,y,x in((F['L1'],dS,0),(F['L2'],dE,0),(F['H'],dW,0)):
        disc(s,T,(x-.002,y+.0004,0),.0095,SV);disc(s,T,(x,y+.0008,0),.0028,BK*1.5)
        for a in(-1.2,0,1.2):disc(s,T,(x+.0075*np.cos(a),y+.0008,.0075*np.sin(a)),.002,SV*.8,n=8)
    for T,x in((F['L1'],.055),(F['L2'],.058)):
        for y in (dE+.0004,):disc(s,T,(x,y,0),.0042,SV*.95,n=8)
    for T,x in((F['L1'],L1-.017),(F['L2'],L2-.017)):s.poly(T[1]+np.array([[x-.007,dE-.0024,-.006],[x+.006,dE-.0024,-.006],[x+.006,dE-.0024,.006],[x-.007,dE-.0024,.006]])@T[0].T,[60,150,190],id=9)
    # shoulder: turns with the pan joint
    B=F['B'];r=p['r0'];s.box(B,(r-.011,dS-w,-.040),(r+.013,dS-.003,.010),BK,9);s.box(B,(r+.013,dS-w,-.036),(r+.024,dS-.012,.009),BK,9);s.box(B,(r-.013,dS-w-.002,-.044),(r+.026,dS,-.034),BK*.85,9)
    s.poly(B[1]+np.array([[r-.006,dS-.0024,-.03],[r+.007,dS-.0024,-.03],[r+.007,dS-.0024,-.012],[r-.006,dS-.0024,-.012]])@B[0].T,[60,150,190],id=9)
def base(s,p,q0):
    z=p['ztab'];r=p['r0'];a=p['a1']-.5
    T=(rz(0.),np.zeros(3))
    for lo,hi in (((.018,-.032,z),(.074,.020,-.045)),((.078,-.030,z),(.087,.018,-.055)),((-.012,-.030,z),(.018,.0,-.066)),((-.032,-.030,z),(-.012,.015,-.056))):s.box(T,lo,hi,BK*1.25,10)
# ---- box
def boxmodel(p,D,tex):
    return dict(p=p,D=D,tex=tex)
def quadtex(img,p,world,o,a,b,la,lb,res=1500,mask=None):
    """sample first.png on a rectangle in space"""
    nw,nh=max(4,int(la*res)),max(4,int(lb*res));u,v=np.meshgrid(np.linspace(0,la,nw),np.linspace(0,lb,nh))
    P=o+u[...,None]*a+v[...,None]*b;U=proj(p,P.reshape(-1,3)).reshape(nh,nw,2).astype(np.float32)
    t=cv2.remap(img,U[...,0],U[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    if mask is not None:
        m=cv2.remap(mask,U[...,0],U[...,1],cv2.INTER_NEAREST,borderValue=255);t=cv2.inpaint(t,((m>0)*255).astype(np.uint8),4,cv2.INPAINT_TELEA)
    return t.astype(np.float32)
def ribbon(s,P,wd,ydir,col,id,t=.0022):
    P=np.array(P);h=ydir*wd/2;N=[]
    for i in range(len(P)-1):
        n=np.cross(P[i+1]-P[i],ydir);N.append(n/(np.linalg.norm(n)+1e-9))
    V=[N[0]]+[(N[i]+N[i+1])/(np.linalg.norm(N[i]+N[i+1])+1e-9) for i in range(len(N)-1)]+[N[-1]]
    for i in range(len(P)-1):
        q=np.array([P[i]-V[i]*t/2,P[i+1]-V[i+1]*t/2,P[i+1]+V[i+1]*t/2,P[i]+V[i]*t/2]);s.prism(q-h,q+h,np.asarray(col)*1.05,id)
def teabox(s,p,D,st,tex,strap=None):
    """st: dict(bR,bx,o,strap)"""
    R,x=st['bR'],st['bx'];W,H=p['W'],p['H'];y0,y1=-W/2,W/2;w=lambda v:x+np.asarray(v,float)@R.T
    ax,ay,az=R.T
    t0=p['mN'];t1=p['mF']
    # near side (textured), other outer faces
    def q(v,col,**k):s.poly(w(v),col,bias=-.014 if k.get('id')==5 else 0.,**k)
    s.poly(w([[0,y0,0],[-D,y0,0],[-D,y0,H],[0,y0,H]]),1.,frame=(w([0,y0,H]),-ax,-az),tex=tex['side'],id=2)
    q([[0,y1,0],[-D,y1,0],[-D,y1,H],[0,y1,H]],WD*.7,id=2);q([[-D,y0,0],[-D,y1,0],[-D,y1,H],[-D,y0,H]],WD*.6,id=2)
    s.poly(w([[0,y0,H],[0,y1,H],[-D,y1,H],[-D,y0,H]]),1.08,frame=(w([0,y0,H]),-ax,ay),tex=tex['side'],id=2)
    q([[0,y0,0],[0,y1,0],[-D,y1,0],[-D,y0,0]],WD*.35,id=2)
    # front frame: strips around the openings
    zs,zd=p['zS'],p['zDt'];zb0,zb1=p['zBb'],p['zBt'];yb0,yb1=y0+p['mB']*.7,y1-p['mB']*.7;yd0,yd1=y0+t0,y1-t1
    fr=(w([0,y0,H]),ay,-az)
    for v in ([[0,y0,0],[0,y1,0],[0,y1,zb0],[0,y0,zb0]],[[0,y0,zb0],[0,yb0,zb0],[0,yb0,zb1],[0,y0,zb1]],[[0,yb1,zb0],[0,y1,zb0],[0,y1,zb1],[0,yb1,zb1]],
              [[0,y0,zb1],[0,y1,zb1],[0,y1,zs],[0,y0,zs]],[[0,y0,zs],[0,yd0,zs],[0,yd0,H],[0,y0,H]],[[0,yd1,zs],[0,y1,zs],[0,y1,H],[0,yd1,H]],[[0,yd0,zd+.001],[0,yd1,zd+.001],[0,yd1,H],[0,yd0,H]]):
        s.poly(w(v),1.,frame=fr,tex=tex['front'],id=3)
    s.poly(w([[-.001,yb0,zb0],[-.001,yb1,zb0],[-.001,yb1,zb1],[-.001,yb0,zb1]]),1.,frame=fr,tex=tex['front'],id=4)
    # opening interior
    DK=np.array([38,46,58.]);d=.08
    q([[0,yd0,zs],[0,yd1,zs],[-d,yd1,zs],[-d,yd0,zs]],DK*1.3,id=5);q([[0,yd0,H-.007],[0,yd1,H-.007],[-d,yd1,H-.007],[-d,yd0,H-.007]],DK*1.4,id=5)
    q([[0,yd1,zs],[-d,yd1,zs],[-d,yd1,H],[0,yd1,H]],DK*1.2,id=5);q([[-d,yd0,zs],[-d,yd1,zs],[-d,yd1,H],[-d,yd0,H]],DK,id=5);q([[0,yd0,zs],[-d,yd0,zs],[-d,yd0,H],[0,yd0,H]],DK,id=5)
    # door
    h=np.array([-p['hx'],0,p['zDb']+p['hz']]);Rd=ry(st['o']);dw=lambda v:w(h+(np.asarray(v,float)-h)@Rd.T)
    i,th=p['ins'],max(p['th'],.006);z0,z1=p['zDb'],p['zDt'];a=R@Rd
    s.poly(dw([[-i,yd0,z0],[-i,yd1,z0],[-i,yd1,z1],[-i,yd0,z1]]),1.-.12*np.sin(st['o']),frame=(dw([-i,yd0,z1]),a[:,1],-a[:,2]),tex=tex['door'],id=1)
    s.poly(dw([[-i-th,yd0,z0],[-i-th,yd1,z0],[-i-th,yd1,z1],[-i-th,yd0,z1]]),CB*.9,id=1)
    s.poly(dw([[-i,yd0,z0],[-i-th,yd0,z0],[-i-th,yd0,z1],[-i,yd0,z1]]),CB,id=1);s.poly(dw([[-i,yd1,z0],[-i-th,yd1,z0],[-i-th,yd1,z1],[-i,yd1,z1]]),CB,id=1)
    s.poly(dw([[-i,yd0,z1],[-i-th,yd0,z1],[-i-th,yd1,z1],[-i,yd1,z1]]),WD*.95,id=1);s.poly(dw([[-i,yd0,z0],[-i-th,yd0,z0],[-i-th,yd1,z0],[-i,yd1,z0]]),WD*.5,id=1)
    if st['o']>.03: # cardboard sector panels
        r=z1-z0-.012;ph=np.linspace(0,min(st['o']+.02,1.05),10)
        for yy,sh in((yd0+.004,1.),((yd0*2+yd1)/3,.85),((yd0+yd1*2)/3,.8),(yd1-.004,.75)):
            v=[[-i-th,yy,z0+.004]]+[[-i-th-r*np.sin(b),yy,z0+.004+r*np.cos(b)] for b in ph]
            s.poly(dw(v),CB*1.12*sh,id=6)
    # straps
    S=st['strap'];yd=a[:,1];up=a[:,0]*0+np.cross(yd,(S[-1]-S[0])/np.linalg.norm(S[-1]-S[0]))
    n=len(S);b=np.array([0,.0035,.0055,.005,.0])[:n]
    ribbon(s,S+b[:,None]*up,.010,yd,ST,7);ribbon(s,S-b[:,None]*up,.010,yd,ST*.93,7)
    c=np.array([[0,-.003,zb1-.003],[.010,-.003,zb1+.001],[.022,-.003,zb1+.001],[.031,-.003,zb1-.004],[.022,-.003,zb1-.009],[.010,-.003,zb1-.008],[0,-.003,zb1-.005]])
    ribbon(s,w(c),.010,ay,ST,7)
