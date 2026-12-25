"""Small software renderer (numpy z-buffer), so that no OpenGL is needed."""
import numpy as np
class Cam:
    def __init__(s,f,r,cx,cy,R,pos,W=224,H=224): s.f,s.r,s.cx,s.cy,s.R,s.pos,s.W,s.H=f,r,cx,cy,np.array(R),np.array(pos),W,H
    def proj(s,X):
        q=(np.asarray(X)-s.pos)@s.R.T; z=np.maximum(q[...,2],1e-6)
        return np.stack([s.f*q[...,0]/z+s.cx,s.f*s.r*q[...,1]/z+s.cy],-1),q[...,2]
def look(pos,tgt,f,W=224,H=224):
    z=np.subtract(tgt,pos); z=z/np.linalg.norm(z); x=np.cross(z,[0,0,1]); x/=np.linalg.norm(x); y=np.cross(z,x)
    return Cam(f,1,(W-1)/2,(H-1)/2,np.stack([x,y,z]),pos,W,H)
def raster(cam,V,F,ss=1,box=None):
    """V verts, F triangles -> (depth, face index, barycentrics) images at ss x resolution. box=(x0,y0,x1,y1) px."""
    x0,y0,x1,y1=box or (0,0,cam.W,cam.H); W,H=(x1-x0)*ss,(y1-y0)*ss
    p,z=cam.proj(V); p=(p+.5-[x0,y0])*ss-.5
    A,B,C=p[F[:,0]],p[F[:,1]],p[F[:,2]]; zf=z[F]
    ok=(zf>.05).all(1)
    lo=np.ceil(np.minimum(np.minimum(A,B),C)); hi=np.floor(np.maximum(np.maximum(A,B),C))
    lo=np.maximum(lo,0); hi=np.minimum(hi,[W-1,H-1]); n=hi-lo+1; ok&=(n>0).all(1)
    ar=(B[:,0]-A[:,0])*(C[:,1]-A[:,1])-(B[:,1]-A[:,1])*(C[:,0]-A[:,0]); ok&=np.abs(ar)>1e-9
    D=np.full(H*W,np.inf); I=np.full(H*W,-1); Bc=np.zeros((H*W,3)); idx=np.nonzero(ok)[0]
    if len(idx)==0: return D.reshape(H,W),I.reshape(H,W),Bc.reshape(H,W,3)
    lo=lo[idx].astype(int); n=n[idx].astype(int); cnt=n[:,0]*n[:,1]
    # process in chunks to bound memory
    cs=np.cumsum(cnt); st=0
    while st<len(idx):
        en=max(st+1,np.searchsorted(cs,(cs[st-1] if st else 0)+3000000)); sl=slice(st,en); st=en
        c=cnt[sl]; rep=np.repeat(np.arange(len(c)),c); off=np.arange(c.sum())-np.repeat(np.cumsum(c)-c,c)
        nx=n[sl][rep,0]; px=lo[sl][rep,0]+off%nx; py=lo[sl][rep,1]+off//nx; t=idx[sl][rep]
        a,b,cc=A[t],B[t],C[t]
        w1=((px-a[:,0])*(cc[:,1]-a[:,1])-(py-a[:,1])*(cc[:,0]-a[:,0]))/ar[t]
        w2=((b[:,0]-a[:,0])*(py-a[:,1])-(b[:,1]-a[:,1])*(px-a[:,0]))/ar[t]
        k=(w1>=-1e-7)&(w2>=-1e-7)&(w1+w2<=1+1e-7)
        w1,w2,px,py,t=w1[k],w2[k],px[k],py[k],t[k]; w0=1-w1-w2
        iz=np.stack([w0,w1,w2],1)/zf[t]; d=1/iz.sum(1); pix=py*W+px
        o=np.lexsort((d,pix)); pix=pix[o]; first=np.r_[True,pix[1:]!=pix[:-1]] if len(pix) else np.zeros(0,bool)
        o=o[first]; pix=pix[first]; m=d[o]<D[pix]; o,pix=o[m],pix[m]
        D[pix]=d[o]; I[pix]=t[o]; Bc[pix]=iz[o]*d[o][:,None]
    return D.reshape(H,W),I.reshape(H,W),Bc.reshape(H,W,3)
class Mesh:
    def __init__(s): s.V=[];s.F=[];s.M=[];s.S=[];s.n=0
    def add(s,V,F,mat,smooth=None):
        V=np.asarray(V,float); F=np.asarray(F,int); s.V.append(V); s.F.append(F+s.n); s.M+= [mat]*len(F); s.n+=len(V); return s
    def done(s): s.V=np.concatenate(s.V); s.F=np.concatenate(s.F); s.M=np.array(s.M); return s
def strip(a,b,closed=True):
    n=len(a); i=np.arange(n if closed else n-1); j=(i+1)%n
    return np.r_[a,b],np.r_[np.c_[i,j,j+n],np.c_[i,j+n,i+n]]
def lathe(prof,n=48):
    th=np.linspace(0,2*np.pi,n,endpoint=False); c=np.c_[np.cos(th),np.sin(th)]; prof=np.array(prof,float); k=len(prof)
    V=np.concatenate([np.c_[c*r,np.full(n,z)] for r,z in prof]); F=[]
    i=np.arange(n); j=(i+1)%n
    for q in range(k-1): F+=[np.c_[q*n+i,q*n+j,(q+1)*n+j],np.c_[q*n+i,(q+1)*n+j,(q+1)*n+i]]
    return V,np.concatenate(F)
def fan(ring): n=len(ring); i=np.arange(n); return np.r_[ring,[ring.mean(0)]],np.c_[i,(i+1)%n,np.full(n,n)]
def hexa(v):  # 8 corners, index bits x,y,z
    return np.asarray(v,float),np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
def box(c,h): 
    s=np.array([[a,b,d] for a in (-1,1) for b in (-1,1) for d in (-1,1)]); return hexa(np.asarray(c)+s*np.asarray(h))
