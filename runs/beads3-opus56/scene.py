"""Calibrated geometry: camera, two Piper arms (forward kinematics), brushes. World = base of the left arm, z=0 table."""
import numpy as np
from scipy.spatial.transform import Rotation as Ro, Slerp
from scipy.interpolate import CubicSpline
CAL=np.array([142.16162,-2.44205,2.4553,-0.62804,-0.28052,0.20254,0.36397,-0.04913,-0.00307,0.28878,0.06261,-0.00403,
 0.27659,-0.04131,0.0015,0.2499,0.05569,0.00093,0.24171,-0.04089,0.00237,0.21655,0.05457,-0.00039,0.21094,-0.02425,0.01286,0.28925,
 0.07477,0.00588,0.27538,-0.03176,0.00467,0.25228,0.06363,-0.00077,0.24579,-0.03759,-0.0003,0.2278,0.05753,-0.00205,0.2178,
 0.00341,-0.59368,0.00005,0.00438,0.,-1.12097,0.28094,0.07774,-0.04197,-0.00836,-0.00644,-0.07046,1.63293,-1.36374])
F=CAL[0];ASP=np.exp(CAL[49]);K1,K2=CAL[50],CAL[54];CXY=112+CAL[55:57]
CR=Ro.from_rotvec(CAL[1:4]).as_matrix();CT=CAL[4:7]
BR={'left':np.eye(3),'right':Ro.from_euler('zyx',[CAL[46],CAL[53],CAL[52]]).as_matrix()}
BT={'left':np.zeros(3),'right':CAL[43:46]}
LAG={'left':CAL[48],'right':CAL[48]+CAL[51]}        # frames, video against robot log
BRUSH={'left':CAL[7:25].reshape(6,3),'right':CAL[25:43].reshape(6,3)}  # A0 A1 tip, B0 B1 bristle root, C0 C1 wood shoulder; hand frame
class Cam:
    def __init__(s,R=CR,T=CT,f=F,asp=ASP,k1=K1,k2=K2,c=CXY,size=224): s.R,s.T,s.f,s.asp,s.k1,s.k2,s.c,s.size=R,T,f,asp,k1,k2,c,size
    def proj(s,X,ss=1):
        Y=X@s.R.T+s.T;z=Y[:,2];q=Y[:,:2]/np.maximum(z,.03)[:,None];r=np.minimum((q**2).sum(1),3.)[:,None]
        u=q*(1+s.k1*r+s.k2*r*r)*s.f*np.array([1,s.asp])+s.c
        return np.c_[(u+.5)*ss-.5,z]
    def unproj(s,uv,h):
        d=(uv-s.c)/s.f/np.array([1,s.asp]);q=d.copy()
        for _ in range(15): r=(q**2).sum(1,keepdims=True);q=d/(1+s.k1*r+s.k2*r*r)
        d=np.c_[q,np.ones(len(q))]@s.R;o=-s.T@s.R
        return o+d*((h-o[2])/d[:,2])[:,None]
_a=[0,0,.28503,-.02198,0,0];_al=np.radians([0,-90,0,90,-90,90]);_th=np.radians([0,-172.22,-102.78,0,0,0]);_d=[.123,0,0,.25075,0,.091]
def fk(q,side):
    T=np.eye(4);T[:3,:3]=BR[side];T[:3,3]=BT[side];out=[T]
    for i in range(6):
        t=q[i]+_th[i];c,s,ca,sa=np.cos(t),np.sin(t),np.cos(_al[i]),np.sin(_al[i])
        T=T@np.array([[c,-s,0,_a[i]],[s*ca,c*ca,-sa,-sa*_d[i]],[s*sa,c*sa,ca,ca*_d[i]],[0,0,0,1]]);out.append(T)
    return out
class Motion:
    """hand pose (world) and joints of one arm at video-frame times"""
    def __init__(s,npz,side,dlag=0.):
        s.lag=LAG[side]+dlag;h=npz['hand_'+side];n=len(h);t=np.arange(n);s.n=n;s.side=side
        s.p=CubicSpline(t,h) if n>3 else (lambda x:h[np.round(x).astype(int)])
        s.r=Slerp(t,Ro.from_matrix(npz['hand_rot_'+side]));s.j=npz['joints_'+side]
    def pose(s,fr):
        t=np.clip(np.atleast_1d(fr)+s.lag,0,s.n-1);B=BR[s.side]
        return s.p(t)@B.T+BT[s.side],np.einsum('ij,njk->nik',B,s.r(t).as_matrix())
    def joints(s,fr):
        t=np.clip(fr+s.lag,0,s.n-1);i=min(int(t),s.n-2);w=t-i;return s.j[i]*(1-w)+s.j[i+1]*w
# ---------------- meshes: lists of (V, F, colour, id) ----------------
def box(lo,hi,col,taper=None):
    V=np.array([[x,y,z] for z in(0,1) for y in(0,1) for x in(0,1)],float);lo,hi=np.array(lo,float),np.array(hi,float)
    c=(lo+hi)/2;W=lo+V*(hi-lo)
    if taper: W[4:,:2]=c[:2]+(W[4:,:2]-c[:2])*np.array(taper)
    f=np.array([[0,2,1],[1,2,3],[4,5,6],[5,7,6],[0,1,4],[1,5,4],[2,6,3],[3,6,7],[0,4,2],[2,4,6],[1,3,5],[3,7,5]]);return W,f,np.array(col,float)
def tube(p,q,r0,r1,col,n=14):
    p,q=np.array(p,float),np.array(q,float);d=q-p;d/=np.linalg.norm(d);a=np.cross(d,[1,0,0] if abs(d[0])<.8 else [0,1,0]);a/=np.linalg.norm(a);b=np.cross(d,a)
    t=np.linspace(0,2*np.pi,n,endpoint=False);c=np.cos(t)[:,None]*a+np.sin(t)[:,None]*b
    V=np.r_[p+r0*c,q+r1*c,[p],[q]];f=[]
    for i in range(n): j=(i+1)%n;f+=[[i,j,n+i],[j,n+j,n+i],[2*n,j,i],[2*n+1,n+i,n+j]]
    return V,np.array(f),np.array(col,float)
def loft(C,n,hs,hw,col):
    """slab through centre line points C (m,3), half widths hw along w (m,3 vec), half thickness hs along n"""
    V=[];f=[];m=len(C)
    for i in range(m): V+=[C[i]-hw[i]-n*hs[i],C[i]+hw[i]-n*hs[i],C[i]+hw[i]+n*hs[i],C[i]-hw[i]+n*hs[i]]
    for i in range(m-1):
        for k in range(4): a,b=4*i+k,4*i+(k+1)%4;f+=[[a,b,a+4],[b,b+4,a+4]]
    f+=[[0,2,1],[0,3,2],[4*m-4,4*m-3,4*m-2],[4*m-4,4*m-2,4*m-1]];return np.array(V),np.array(f),np.array(col,float)
def brush_frame(side):
    P=BRUSH[side];A,B,C=(P[0]+P[1])/2,(P[2]+P[3])/2,(P[4]+P[5])/2;w=(P[3]-P[2]);w=w/np.linalg.norm(w);n=np.cross(w,A-B);n/=np.linalg.norm(n);return A,B,C,w,n
def brush_mesh(side):
    P=BRUSH[side];A,B,C,w,n=brush_frame(side);hwB=np.linalg.norm(P[3]-P[2])/2;hwC=np.linalg.norm(P[5]-P[4])/2
    up=(C-B)/np.linalg.norm(C-B);wood=(255,243,226);fer=(158,186,205) if side=='left' else (180,184,208)
    out=[loft([C-up*0,B],n,[.0085,.0085],[w*hwC*.99,w*hwB*.99],fer)]
    # coloured stripes on the ferrule
    for a,b,c in((.12,.2,(250,253,255)),(.38,.46,(250,253,255)),(.66,.74,(120,120,170))): out.append(loft([C+(B-C)*a,C+(B-C)*b],n,[.009]*2,[w*hwB]*2,c))
    neck=np.array([0,0,.150]);L=np.linalg.norm(neck-C);u=(neck-C)/L;g=[0,.10,.22,.38,.6,1.];wd=[1.,.93,.68,.42,.29,.24]
    out.append(loft([C+u*L*a for a in g],n,[.007]*6,[w*hwC*b for b in wd],wood));return out
BLK=(26,27,32);YEL=(255,232,45)
def hand_mesh(side):
    return [tube([0,0,.095],[0,0,.152],.027,.018,YEL),
      box([-.030,-.030,.0],[.030,.030,.062],BLK),box([-.017,-.078,.050],[.017,.082,.072],(34,35,40)),box([-.018,-.03,.07],[.018,.03,.120],BLK),
      box([-.020,-.086,.044],[.020,-.074,.080],(42,43,48)),box([-.020,.080,.044],[.020,.092,.080],(42,43,48)),
      tube([0,0,-.09],[0,0,.005],.034,.034,BLK),tube([-.092,.006,.050],[-.040,-.002,.056],.0145,.0145,(228,228,226)),tube([-.098,.006,.049],[-.092,.006,.050],.012,.012,(40,40,50)),
      box([-.060,-.012,.030],[-.025,.012,.045],BLK)]
def arm_mesh(T):
    """links in world coordinates from forward kinematics"""
    o=[t[:3,3] for t in T];e=o[3];w=o[5];m=[]
    m.append(tube(o[0],o[2],.038,.038,BLK));m.append(tube(o[2],e,.036,.034,(30,31,36)));m.append(tube(e,w,.036,.034,BLK))
    d=(w-e)/np.linalg.norm(w-e);m.append(tube(e+(w-e)*.60,e+(w-e)*.68,.0365,.0360,(205,165,70)))
    z=T[5][:3,2];m.append(tube(w-z*.036,w+z*.036,.034,.034,BLK));return m
