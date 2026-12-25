"""Small z-buffer rasteriser (numpy only): returns per pixel the triangle index and barycentric weights."""
import numpy as np
class Raster:
    def __init__(s, w=640, h=480): s.w, s.h = w, h
    def draw(s, P, F):
        """P (n,3): pixel x, y and depth; F (m,3). -> tri (h,w) int (-1 = empty), inv depth, b (h,w,2)"""
        w,h=s.w,s.h; T=P[F]; tri=np.full((h,w),-1,np.int32); iz=np.zeros((h,w)); b=np.zeros((h,w,2),np.float32)
        x,y,z=T[...,0],T[...,1],T[...,2]
        ok=(z>.02).all(1); x0=np.maximum(np.ceil(x.min(1)),0); x1=np.minimum(np.floor(x.max(1)),w-1); y0=np.maximum(np.ceil(y.min(1)),0); y1=np.minimum(np.floor(y.max(1)),h-1)
        ok&=(x1>=x0)&(y1>=y0); den=(y[:,1]-y[:,2])*(x[:,0]-x[:,2])+(x[:,2]-x[:,1])*(y[:,0]-y[:,2]); ok&=np.abs(den)>1e-9
        i=np.nonzero(ok)[0]
        if not len(i): return tri,iz,b
        area=(x1-x0+1)*(y1-y0+1); small=i[area[i]<=64]; big=i[area[i]>64]
        if len(small):       # small triangles together
            n=int(max((x1-x0)[small].max(),0))+1; m=int(max((y1-y0)[small].max(),0))+1
            gx=x0[small][:,None,None]+np.arange(n)[None,None]; gy=y0[small][:,None,None]+np.arange(m)[None,:,None]
            gx,gy=np.broadcast_arrays(gx,gy); X=x[small][:,:,None,None]; Y=y[small][:,:,None,None]; dd=den[small][:,None,None]
            a=((Y[:,1]-Y[:,2])*(gx-X[:,2])+(X[:,2]-X[:,1])*(gy-Y[:,2]))/dd; c=((Y[:,2]-Y[:,0])*(gx-X[:,2])+(X[:,0]-X[:,2])*(gy-Y[:,2]))/dd
            q=(a>=-1e-6)&(c>=-1e-6)&(a+c<=1+1e-6)&(gx<w)&(gy<h); k,_,_=np.nonzero(q); a=a[q];c=c[q]; Z=1/z[small][k]
            v=a*Z[:,0]+c*Z[:,1]+(1-a-c)*Z[:,2]; px=gx[q].astype(int); py=gy[q].astype(int); o=np.argsort(v,kind='stable'); k,a,c,v,px,py=k[o],a[o],c[o],v[o],px[o],py[o]
            tri[py,px]=small[k]; iz[py,px]=v; b[py,px,0]=a; b[py,px,1]=c
        for t in big:
            X,Y=x[t],y[t]; a0,a1,b0,b1=int(x0[t]),int(x1[t]),int(y0[t]),int(y1[t])
            gx=np.arange(a0,a1+1)[None]; gy=np.arange(b0,b1+1)[:,None]
            a=((Y[1]-Y[2])*(gx-X[2])+(X[2]-X[1])*(gy-Y[2]))/den[t]; c=((Y[2]-Y[0])*(gx-X[2])+(X[0]-X[2])*(gy-Y[2]))/den[t]
            v=a/z[t,0]+c/z[t,1]+(1-a-c)/z[t,2]; I=iz[b0:b1+1,a0:a1+1]; q=(a>=-1e-6)&(c>=-1e-6)&(a+c<=1+1e-6)&(v>I)
            if q.any(): I[q]=v[q]; tri[b0:b1+1,a0:a1+1][q]=t; B=b[b0:b1+1,a0:a1+1]; B[q,0]=a[q]; B[q,1]=c[q]
        return tri,iz,b
