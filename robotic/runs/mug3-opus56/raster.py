"""Small z-buffer rasteriser (numpy) with a pinhole camera."""
import numpy as np
class Cam:
    def __init__(s,R,t,f,W=640,H=360,ss=1): s.R=R;s.t=t;s.f=f*ss;s.W=W*ss;s.H=H*ss;s.cx=W*ss/2;s.cy=H*ss/2;s.pos=-R.T@t
    def cam(s,X): return X@s.R.T+s.t
    def pix(s,Y): return np.stack([Y[:,0]/Y[:,2]*s.f+s.cx,Y[:,1]/Y[:,2]*s.f+s.cy],1)
def lookat(pos,tgt):
    pos=np.array(pos,float);z=np.array(tgt,float)-pos;z/=np.linalg.norm(z);x=np.cross(z,[0,0,1.]);x/=np.linalg.norm(x);y=np.cross(z,x)
    R=np.stack([x,y,z]);return R,-R@pos
def draw(cam,parts,zb,ids=None,img=None,light=None,cull=True,window=None):
    """parts: (V_world, tris, colour, id). zb holds 1/z (0 = far). window: x0,y0,x1,y1"""
    X0,Y0,X1,Y1=window or (0,0,cam.W,cam.H)
    for V,T,col,pid in parts:
        Y=cam.cam(V);z=Y[:,2]
        if (z<.06).all(): continue
        ok=z[T].min(1)>.06
        p=np.zeros((len(V),2));g=z>.06;p[g]=cam.pix(Y[g]);T=T[ok]
        if not len(T):continue
        P=p[T];d1=P[:,1]-P[:,0];d2=P[:,2]-P[:,0];ar=d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0]
        lo=np.ceil(P.min(1)-.5).astype(int);hi=np.floor(P.max(1)-.5).astype(int)
        lo=np.maximum(lo,[X0,Y0]);hi=np.minimum(hi,[X1-1,Y1-1])
        k=(np.abs(ar)>1e-9)&(lo<=hi).all(1)
        if cull:k&=ar<0
        if img is not None:
            n=np.cross(V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]]);n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-12
            sh=.76+.30*np.clip(n@light,-1,1)
        iz=1/np.where(g,z,1)[T]
        for i in np.nonzero(k)[0]:
            (x0,y0),(x1,y1)=lo[i],hi[i];a,b,c=P[i];A=ar[i]
            xs=np.arange(x0,x1+1)+.5-a[0];ys=(np.arange(y0,y1+1)+.5-a[1])[:,None]
            u=(xs*d2[i,1]-ys*d2[i,0])/A;v=(ys*d1[i,0]-xs*d1[i,1])/A
            q=iz[i,0]+u*(iz[i,1]-iz[i,0])+v*(iz[i,2]-iz[i,0])
            s=np.s_[y0:y1+1,x0:x1+1];m=(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&(q>zb[s])
            if not m.any():continue
            zb[s][m]=q[m]
            if ids is not None:ids[s][m]=pid
            if img is not None:img[s][m]=np.array(col)*sh[i]
