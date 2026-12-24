"""CPU silhouettes: rope and bead drawn with depth, the arm removes what it covers (exact ray casting on convex parts)."""
import numpy as np,cv2
from scipy.spatial import ConvexHull
from scene import project,rays,EYE,Rwb,twb,CHAIN,quat2mat
from physics import FIX_F,MOV_F,finger
W,H=640,480
def rotm(a,ax):
    c,s=np.cos(a),np.sin(a); return np.array([[[1,0,0],[0,c,-s],[0,s,c]],[[c,0,s],[0,1,0],[-s,0,c]],[[c,-s,0],[s,c,0],[0,0,1]]][ax])
def fk(q):
    R,p=Rwb,twb; out={'Base':(R,p)}
    for (n,t,u,a),x in zip(CHAIN,q): p=p+R@np.array(t); R=R@quat2mat(u)@rotm(x,a); out[n]=(R,p)
    return out
def box(c,h,R=None):
    v=np.array([[i,j,k] for i in (-1,1) for j in (-1,1) for k in (-1,1)])*np.array(h); return (v if R is None else v@R.T)+np.array(c)
# convex parts that can hide the rope: (body, vertices)
PARTS=[('Fixed_Jaw',finger(FIX_F,0)),('Moving_Jaw',finger(MOV_F,0)),('Fixed_Jaw',box([.021,-.027,0],[.0125,.027,.0155])),('Fixed_Jaw',box([-.012,-.018,0],[.022,.016,.013])),('Moving_Jaw',box([-.001,-.012,.013],[.0095,.022,.0035]))]
class Convex:
    def __init__(s,V):
        h=ConvexHull(V); s.V=V; e=np.unique(h.equations.round(6),axis=0); s.N,s.D=e[:,:3],e[:,3]
    def enter(s,R,p,D):
        """ray parameter where rays EYE+t*D enter the part (inf: miss)"""
        o=(EYE-p)@R; d=D@R; a=d@s.N.T; b=-(s.N@o+s.D); t=b/np.where(np.abs(a)<1e-12,1e-12,a); lo=np.where(a<0,t,-np.inf).max(1); hi=np.where(a>0,t,np.inf).min(1); return np.where((lo<hi)&(hi>0),lo,np.inf)
def section_radii(K,P): return np.array([{'t':P['v_tuft'],'k':P['v_knot'],'l':P['v_rope'],'m':P['v_rope']}[k] for k in K])
CIRC=np.stack([np.cos(np.arange(16)*np.pi/8),np.sin(np.arange(16)*np.pi/8)],1)
def bead_vertices(P): t=np.arange(6)*np.pi/3+np.pi/6; r=P['bead_ro']/np.cos(np.pi/6)*P['v_bead']; return np.array([[x,r*np.cos(a),r*np.sin(a)] for x in (-P['bead_w'],P['bead_w']) for a in t])
class Masker:
    def __init__(s,P,K): s.P=P; s.K=K; s.r=section_radii(K,P); s.parts=[(b,Convex(np.asarray(v))) for b,v in PARTS]; s.bv=bead_vertices(P); g=np.mgrid[0:H,0:W]; s.dir=rays(np.stack([g[1].ravel(),g[0].ravel()],1)).reshape(H,W,3)
    def __call__(s,X,B,q):
        Z=np.full((H,W),np.inf,np.float32); u,z=project(X); f=518.; items=[]
        for i in range(len(X)-1):
            a,b=u[i],u[i+1]; za=(z[i]+z[i+1])/2; ka=s.r[i]*f/max(z[i],.03); kb=s.r[i]*f/max(z[i+1],.03)
            if s.K[i]=='k': m=(a+b)/2; a=m+(a-m)*.5; b=m+(b-m)*.5
            items.append((za-s.r[i],np.vstack([a+CIRC*ka,b+CIRC*kb])))
        V=s.bv@quat2mat(B[3:]).T+B[:3]; v,zb=project(V); items.append((zb.mean()-.004,v))
        for d,p in sorted(items,key=lambda a:-a[0]):
            if np.isfinite(p).all() and np.abs(p).max()<5000: cv2.fillConvexPoly(Z,cv2.convexHull((p*16+0).astype(np.float32)).round().astype(np.int32),float(d),cv2.LINE_8,4)
        M=np.isfinite(Z)
        if M.any():
            ys,xs=np.nonzero(M); D=s.dir[ys,xs]; T=np.full(len(ys),np.inf); k=fk(q)
            for b,c in s.parts: T=np.minimum(T,c.enter(k[b][0],k[b][1],D))
            hid=T<Z[ys,xs]; M[ys[hid],xs[hid]]=False
        return M
