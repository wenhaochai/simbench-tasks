"""Start state of the box from the first frame: x, y, yaw (and which side is up) that make its silhouette match mask_box.png."""
import numpy as np, cv2
from camera import SG, fill
def outline(cam,dims,x,y,a,zt):
    h=np.asarray(dims)/2; c,s=np.cos(a),np.sin(a); X=SG*h; X=np.c_[X[:,0]*c-X[:,1]*s+x,X[:,0]*s+X[:,1]*c+y,X[:,2]+zt+h[2]]; q,_=cam.project(X); return cv2.convexHull(q.astype(np.float32))[:,0].astype(float)
def sdist(P,H):
    """signed distance of points P to the convex polygon H (negative inside)"""
    A=H; B=np.roll(H,-1,0); d=B-A; L=np.linalg.norm(d,axis=1)+1e-9; n=np.stack([d[:,1],-d[:,0]],1)/L[:,None]
    if ((H.mean(0)-A)*n).sum(1).mean()>0: n=-n
    r=P[:,None]-A; t=np.clip((r*d).sum(2)/L**2,0,1); dist=np.linalg.norm(r-t[...,None]*d,axis=2).min(1); ins=((r*n).sum(2)<=0).all(1); return np.where(ins,-dist,dist)
def solve(f,x,n,fs=1.5,h=(1e-3,1e-3,2e-3)):
    """small robust least-squares solver (soft L1 loss, Levenberg-Marquardt)"""
    x=np.array(x,float); r=f(x); C=lambda r:(np.sqrt(1+(r/fs)**2)-1).sum(); c=C(r); lam=1e-2
    for _ in range(n):
        J=np.stack([(f(x+np.eye(3)[i]*h[i])-r)/h[i] for i in range(3)],1); w=1/np.sqrt(1+(r/fs)**2); A=J.T@(J*w[:,None]); g=J.T@(w*r); ok=False
        for _ in range(6):
            dx=np.linalg.solve(A+lam*np.diag(np.diag(A)+1e-9),-g); r2=f(x+dx); c2=C(r2)
            if c2<c: ok=True; break
            lam*=5
        if not ok: break
        small=np.abs(dx/np.array([1e-5,1e-5,1e-4])).max()<1; x=x+dx; r=r2; c=c2; lam=max(lam/5,1e-7)
        if small: break
    return x,c
def fit(cam,mask,box,zt):
    M=(mask>0).astype(np.uint8); cs,_=cv2.findContours(M,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); C=max(cs,key=cv2.contourArea)[:,0].astype(float); b=(C[:,0]>0)&(C[:,1]>0)&(C[:,0]<cam.w-1)&(C[:,1]<cam.h-1); C=C[b] if b.sum()>30 else C; C=C[::max(1,len(C)//160)]  # not where the image cuts the box
    m=cv2.moments(M,True); ctr=np.array([m['m10']/m['m00'],m['m01']/m['m00']]); L,W,H=box; best=None; S=[]
    up=(((L,W,H),np.eye(3)),((L,H,W),np.array([[1,0,0],[0,0,-1],[0,1,0.]])),((H,W,L),np.array([[0,0,-1],[0,1,0],[1,0,0.]])))
    # the contour runs through pixel centres, half a pixel inside the edge
    F=lambda dims,P:(lambda v:sdist(P,outline(cam,dims,v[0],v[1],v[2],zt))+.5)
    for k,(dims,Rb) in enumerate(up):
        d=cam.rays(ctr[None])[0]; t=(zt+dims[2]/2-cam.C[2])/d[2]; p=cam.C+t*d
        for a0 in np.arange(0,np.pi,np.pi/12): r=F(dims,C[::3])([p[0],p[1],a0]); r=r-np.median(r); S.append((np.abs(r).mean(),k,[p[0],p[1],a0]))
    S.sort(key=lambda s:s[0]); G=S[:7]+[next(s for s in S if s[1]==k) for k in range(3)]; S=[]
    for _,k,x0 in G: x,c=solve(F(up[k][0],C[::3]),x0,7); S.append((c,k,x))
    S.sort(key=lambda s:s[0]); T=S[:3]
    for c,k,x in T:
        dims,Rb=up[k]; x,c=solve(F(dims,C),x,25); hull=outline(cam,dims,*x,zt); T_=fill(hull,cam.h,cam.w); iou=(T_&M).sum()/max((T_|M).sum(),1); sc=iou-(.01 if k else 0)  # nearly equal sides: prefer the usual pose
        if best is None or sc>best[0]: best=(sc,iou,x,dims,Rb,k)
    return best
