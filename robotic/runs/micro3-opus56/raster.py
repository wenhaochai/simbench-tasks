"""Small z-buffer triangle rasteriser in numpy (no OpenGL needed)."""
import numpy as np,cv2
def hull_mesh(V):
    from scipy.spatial import ConvexHull
    h=ConvexHull(V,qhull_options='QJ');f=h.simplices.copy();n=np.cross(V[f[:,1]]-V[f[:,0]],V[f[:,2]]-V[f[:,0]]);fl=(n*h.equations[:,:3]).sum(1)<0;f[fl]=f[fl][:,::-1];return f,h.equations[:,:3]
def raster(tri,z,W,H,zbuf=None,cull=True):
    """tri (T,3,2) pixels, z (T,3) depth. Returns pixel index, triangle index, barycentrics, depth of the visible fragments."""
    a,b,c=tri[:,0],tri[:,1],tri[:,2];ar=(b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])
    lo=np.maximum(np.floor(tri.min(1)),0).astype(np.int64);hi=np.minimum(np.ceil(tri.max(1)),[W-1,H-1]).astype(np.int64)
    ok=(z.min(1)>.03)&(np.abs(ar)>1e-9)&(hi>=lo).all(1)
    if cull:ok&=ar<0
    T=np.nonzero(ok)[0];P=[];K=[];B=[];Z=[]
    if len(T)==0:return np.zeros(0,int),np.zeros(0,int),np.zeros((0,3)),np.zeros(0)
    # rows of every triangle, then the exact pixel span of each row from the three edge functions
    nr=hi[T,1]-lo[T,1]+1;t=np.repeat(T,nr);y=np.arange(len(t))-np.repeat(np.cumsum(nr)-nr,nr)+lo[t,1];A=ar[t];x0=lo[t,0].astype(float);x1=hi[t,0].astype(float);co=[]
    for p,q in((b,c),(c,a),(a,b)):  # weight of the opposite corner = g*x+h along the row
        px,py,qx,qy=p[t,0],p[t,1],q[t,0],q[t,1];g=(py-qy)/A;h=(px*(qy-y)-(py-y)*qx)/A
        with np.errstate(divide='ignore',invalid='ignore'):r=(-1e-6-h)/g
        x0=np.where(g>1e-12,np.maximum(x0,r),x0);x1=np.where(g<-1e-12,np.minimum(x1,r),x1);x1=np.where((np.abs(g)<=1e-12)&(h<-1e-6),-1,x1);co.append((g,h))
    x0=np.ceil(x0).astype(np.int64);x1=np.floor(x1).astype(np.int64);k=x1>=x0;t,y,x0,x1=t[k],y[k],x0[k],x1[k];co=[(g[k],h[k]) for g,h in co];n=x1-x0+1;e=np.r_[0,np.cumsum(n)];iza=1/z;s=0
    while s<len(t):
        q=max(s+1,np.searchsorted(e,e[s]+2000000,'right')-1);r=np.repeat(np.arange(s,q),n[s:q]);x=np.arange(len(r))-(e[r]-e[s])+x0[r];i=t[r]
        bc=np.stack([g[r]*x+h[r] for g,h in co],1)*iza[i];iz=bc.sum(1);zz=1/iz;pp=y[r]*W+x
        if zbuf is not None:
            m=zz<zbuf[pp];pp,i,bc,zz,iz=pp[m],i[m],bc[m],zz[m],iz[m]
        P.append(pp);K.append(i);B.append(bc/iz[:,None]);Z.append(zz);s=q
    if not P:return np.zeros(0,int),np.zeros(0,int),np.zeros((0,3)),np.zeros(0)
    P,K,B,Z=np.concatenate(P),np.concatenate(K),np.concatenate(B),np.concatenate(Z)
    best=np.full(W*H,np.inf);np.minimum.at(best,P,Z);m=Z<=best[P];P,K,B,Z=P[m],K[m],B[m],Z[m];_,u=np.unique(P,return_index=True);return P[u],K[u],B[u],Z[u]
