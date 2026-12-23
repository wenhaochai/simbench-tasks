"""SO-100 forward kinematics, visual geometry (hand-made prisms) and a small software rasteriser."""
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot
_q=lambda w,x,y,z: Rot.from_quat([x,y,z,w]).as_matrix()
H=.5**.5
CH=[((0,-.0452,.0165),_q(H,H,0,0),(0,1,0)),((0,.1025,.0306),_q(H,H,0,0),(1,0,0)),
    ((0,.11257,.028),_q(H,-H,0,0),(1,0,0)),((0,.0052,.1349),_q(H,-H,0,0),(1,0,0)),
    ((0,-.0601,0),_q(H,0,H,0),(0,1,0))]
SIGN=np.array([-1,-1,1,1,-1.])
PIV=np.array([-.0202,-.0244,0.])           # jaw pivot in the fixed-jaw frame, axis z
def fk(Q,jaw):
    """Q (5,) model radians, jaw angle rad (0 = finger straight, + = open) -> 7 poses (R,p): base,pan,upper,lower,wrist,fixed jaw,moving jaw"""
    R=np.eye(3);p=np.zeros(3);out=[(R,p)]
    for (o,q0,a),v in zip(CH,Q):
        p=p+R@np.array(o);R=R@q0@Rot.from_rotvec(v*np.array(a)).as_matrix();out.append((R,p))
    c,s=np.cos(-jaw),np.sin(-jaw)
    out.append((R@np.array([[c,-s,0],[s,c,0],[0,0,1]]),p+R@PIV));return out
def tri(P):
    P=np.asarray(P,float);idx=list(range(len(P)));x,y=P.T
    if np.sum(x*np.roll(y,-1)-y*np.roll(x,-1))<0: idx=idx[::-1]
    cr=lambda a,b,c:(P[b][0]-P[a][0])*(P[c][1]-P[a][1])-(P[b][1]-P[a][1])*(P[c][0]-P[a][0])
    T=[]
    while len(idx)>3:
        for i in range(len(idx)):
            a,b,c=idx[i-1],idx[i],idx[(i+1)%len(idx)]
            if cr(a,b,c)<=0: continue
            if any(cr(a,b,k)>=0 and cr(b,c,k)>=0 and cr(c,a,k)>=0 for k in idx if k not in(a,b,c)): continue
            T.append((a,b,c));idx.pop(i);break
        else: break
    T.append(tuple(idx[:3]));return T
def prism(P,lo,hi,ax,top=None):
    """extrude polygon P (mm) in plane ax[0],ax[1] along ax[2] from lo to hi; lo/hi scalars or per-vertex lists"""
    n=len(P);V=np.zeros((2*n,3));V[:n,ax[0]]=V[n:,ax[0]]=[p[0] for p in P];V[:n,ax[1]]=V[n:,ax[1]]=[p[1] for p in P]
    V[:n,ax[2]]=lo;V[n:,ax[2]]=hi;F=[]
    for a,b,c in tri(P): F+=[(a,b,c),(a+n,b+n,c+n)]
    for i in range(n): j=(i+1)%n;F+=[(i,j,j+n),(i,j+n,i+n)]
    F=np.array(F);c=V.mean(0)
    # orient outward with a parity-free test on the extrusion: caps by axis, sides by polygon winding
    N=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])
    x=np.array([p[0] for p in P]);y=np.array([p[1] for p in P]);w=np.sign(np.sum(x*np.roll(y,-1)-y*np.roll(x,-1)))
    k=2*(n-2)
    for f in range(len(F)):
        if f<k: want=np.zeros(3);want[ax[2]]=-1 if f%2==0 else 1
        else:
            i=(f-k)//2;j=(i+1)%n;want=np.zeros(3);want[ax[0]]=w*(y[j]-y[i]);want[ax[1]]=-w*(x[j]-x[i])
        if N[f]@want<0: F[f]=F[f][::-1]
    return V/1000,F
def circ(cx,cy,r,n=14): a=np.arange(n)*2*np.pi/n;return [(cx+r*np.cos(t),cy+r*np.sin(t)) for t in a]
RED=(14,10,172);BLUE=(135,52,12);BLK=(17,18,18);DRED=(8,4,90);GRY=(150,165,175);DBL=(110,35,8)
XY=(0,1,2);YZ=(1,2,0)
def parts(zc=0.,dx=0.,dy=0.,hw=6.5):
    """zc: finger centre along the jaw axis, dx,dy: shift of the jaw outlines (mm), hw: finger half width"""
    B=lambda y0,y1,z0,z1:[(y0,z0),(y1,z0),(y1,z1),(y0,z1)]
    L=[]
    a=lambda b,col,*g,**k: L.append((b,col,*prism(*g,**k)))
    # base (base frame, yz-plane, x extrusion)
    a(0,RED,B(-75,25,0,8),-45,45,YZ);a(0,RED,B(-70,-20,8,55),-24,24,YZ);a(0,BLK,B(-15,20,8,40),-30,30,YZ)
    # pan body: frame y is world up
    a(1,BLUE,B(35,60,-28,28),-26,26,YZ);a(1,RED,B(60,125,8,52),-28,28,YZ);a(1,BLK,B(82,122,12,48),-36,-28,YZ)
    # upper arm
    a(2,RED,circ(0,0,24),-26,26,YZ);a(2,RED,B(0,112,8,34),-20,20,YZ);a(2,BLUE,B(12,100,34,42),-24,24,YZ);a(2,RED,circ(112,28,23),-26,26,YZ)
    # lower arm
    a(3,RED,circ(0,2,19),-24,24,YZ);a(3,RED,B(-7,12,0,93),-22,22,YZ);a(3,BLUE,B(12,17,8,93),-22,22,YZ)
    a(3,BLUE,B(-10,24,93,102),-26,26,YZ);a(3,RED,[(-10,102),(23,102),(24,127),(20,142),(16,150),(8,153),(-4,153),(-12,148),(-13,128)],-24,24,YZ)
    a(3,BLK,[(-6,152),(18,146),(16,157),(8,162),(-5,161)],-20,20,YZ);a(3,BLUE,[(-9,152),(8,158),(9,164),(0,166),(-8,162)],2,22,YZ)
    for t in range(4): a(3,DRED,circ(2+9*np.cos(t*np.pi/2+.4),134+9*np.sin(t*np.pi/2+.4),1.5,6),-24.6,-24,YZ)
    # wrist
    a(4,RED,[(-59,-18),(-20,-17),(-13,-8),(-13,14),(-20,18),(-58,18)],-22,22,YZ);a(4,BLK,B(-56,-20,-15,9),-22.6,-22,YZ);a(4,BLK,B(-66,-58,-8,12),-14,14,YZ)
    a(4,BLUE,[(-57,18),(-22,18),(-28,22),(-38,26),(-50,26)],-16,18,YZ)
    # fixed jaw
    S=lambda P:[(x+dx,y+dy) for x,y in P]
    a(5,BLUE,S([(-5,-3),(20,-4),(20,-38),(5,-38),(-5,-34)]),zc-13,zc+15,XY)
    a(5,BLUE,S([(5,-37),(20,-37),(16,-55),(16,-88),(12,-100),(9,-103),(6,-101),(4,-95),(5,-70)]),zc-hw,zc+hw,XY)
    a(5,RED,S([(20,-4),(33,-4),(36,-33),(34,-42),(25,-68),(16,-88),(16,-55),(20,-38)]),zc-12,zc+12,XY)
    a(5,BLK,S(B(-34,4.5,-37,-9)),zc-12.4,zc+22,XY);a(5,BLUE,S([(-38,-12),(-38,-7),(-14,-4),(-4,-4),(-4,-10)]),zc-20,zc+18,XY)
    # moving jaw, own frame: finger along -y, inner side +x
    a(6,RED,[*[(10*np.cos(t),10*np.sin(t)) for t in np.linspace(0,np.pi,8)],(-10,-20),(9,-21)],zc-23,zc-17,XY)
    a(6,RED,[*[(10*np.cos(t),10*np.sin(t)) for t in np.linspace(0,np.pi,8)],(-13,-20),(9,-21)],zc+20,zc+24,XY)
    a(6,RED,[(9,-18),(8,-22),(4,-24),(3,-62),(3,-80),(-1,-82),(-12,-58),(-15,-22),(-13,-16)],[zc+t for t in(-22,-22,-18,-hw,-hw,-hw,-hw-1,-18,-22)],[zc+t for t in(22,22,18,hw,hw,hw,hw+1,18,22)],XY)
    a(6,BLUE,[(3,-62),(5,-63),(6,-80),(3,-81)],zc-hw+.5,zc+hw-.5,XY)
    for i in range(4): t=np.pi/4+i*np.pi/2;a(6,GRY,circ(7.5*np.cos(t),7.5*np.sin(t),1.5,6),zc-23.6,zc-23,XY)
    return L
class Cam:
    def __init__(s,M,t,f,W=640,H=480): s.M=M;s.t=t;s.f=f;s.W=W;s.H=H
    def px(s,X):
        c=X@s.M.T+s.t;z=np.maximum(c[...,2],1e-3);return np.stack([c[...,0]/z*s.f+s.W/2,c[...,1]/z*s.f+s.H/2,c[...,2]],-1)
LIGHT=np.array([-.45,-.35,.82]);LIGHT/=np.linalg.norm(LIGHT)
def raster(cam,items,ss=1,shade=True):
    """items: (colour BGR, world verts, faces, id). returns colour float image, id image, depth"""
    W,Hh=cam.W*ss,cam.H*ss;zb=np.zeros((Hh,W),np.float32);im=np.zeros((Hh,W,3),np.float32);ids=np.zeros((Hh,W),np.uint8)
    cp=-cam.M.T@cam.t
    for col,V,F,i in items:
        P=cam.px(V)
        if (P[:,2]<.02).all(): continue
        p=P[:,:2]*ss+(ss-1)/2;A=V[F];N=np.cross(A[:,1]-A[:,0],A[:,2]-A[:,0]);ln=np.linalg.norm(N,axis=1)
        face=((cp-A[:,0])*N).sum(1)>0
        L=.42+.62*np.clip(N@LIGHT/np.maximum(ln,1e-12),0,1)+.12*np.clip(-N[:,0]/np.maximum(ln,1e-12),0,1)
        for k in np.nonzero(face&(ln>1e-12))[0]:
            f=F[k]
            if (P[f,2]<.02).any(): continue
            (x0,y0),(x1,y1),(x2,y2)=p[f];iz=1/P[f,2]
            a,b=int(max(0,np.ceil(min(x0,x1,x2)))),int(min(W-1,np.floor(max(x0,x1,x2))));c,d=int(max(0,np.ceil(min(y0,y1,y2)))),int(min(Hh-1,np.floor(max(y0,y1,y2))))
            if a>b or c>d: continue
            den=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
            if abs(den)<1e-9: continue
            X=np.arange(a,b+1,dtype=np.float32)-x2;Y=(np.arange(c,d+1,dtype=np.float32)-y2)[:,None]
            w0=((y1-y2)*X+(x2-x1)*Y)/den;w1=((y2-y0)*X+(x0-x2)*Y)/den;w2=1-w0-w1
            z=w0*iz[0]+w1*iz[1]+w2*iz[2];zz=zb[c:d+1,a:b+1];m=(w0>=0)&(w1>=0)&(w2>=0)&(z>zz)
            if not m.any(): continue
            zz[m]=z[m];im[c:d+1,a:b+1][m]=np.array(col)*(L[k] if shade else 1);ids[c:d+1,a:b+1][m]=i
    return im,ids,zb
