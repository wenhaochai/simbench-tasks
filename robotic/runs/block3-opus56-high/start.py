"""Pose of the resting block from first.png: analysis by synthesis with the calibrated camera."""
import numpy as np, cv2
from view import REC,hex_tris
SIG=.6; SS=8
def _cover(shape,p,x0,y0):
    h,w=shape; im=np.zeros((h*SS,w*SS),np.uint8); q=(p-[x0,y0]+.5)*SS-.5
    cv2.fillConvexPoly(im,np.round(q*16).astype(np.int32),255,cv2.LINE_8,4)
    return cv2.resize(im.astype(np.float32)/255,(w,h),interpolation=cv2.INTER_AREA)
def _residual(q,Y,W,x0,y0,HV,z0):
    """image minus best linear mix of the drawn faces, their reflection and a smooth background"""
    c,s=np.cos(q[2]),np.sin(q[2]); V=HV@np.array([[c,s,0],[-s,c,0],[0,0,1]])+[q[0],q[1],z0-HV[0,2]]
    sh=Y.shape[:2]; pj=lambda X:REC.project(X)[:,:2]; B=[_cover(sh,pj(V[6:]),x0,y0)]; rf=0
    for j in range(6):
        k=(j+1)%6; n=np.cross(V[k]-V[j],[0,0,1.])
        if n@(REC.pos-V[j])>0:
            Q=V[[j,k,k+6,j+6]]; B.append(_cover(sh,pj(Q),x0,y0)); M=Q.copy(); M[:,2]=2*z0-M[:,2]; rf=rf+_cover(sh,pj(M),x0,y0)
    v,u=np.mgrid[0:sh[0],0:sh[1]]
    B=[cv2.GaussianBlur(m,(0,0),SIG) for m in B+[rf,rf*(v-28)/10.]]+[np.ones(sh),(u-15)/15.,(v-20)/20.]
    A=np.array(B).reshape(len(B),-1).T; w=W.ravel()[:,None]; y=Y.reshape(-1,Y.shape[2])
    co=np.linalg.solve((A*w).T@A+np.eye(len(B))*1e-2,(A*w).T@y); r=(A@co-y)*w
    return (np.sign(r)*np.minimum(np.abs(r),40)).ravel()
def _lm(f,p,step,it=14):
    p=np.array(p,float); step=np.array(step); r=f(p); c=r@r; lam=1e-2
    for _ in range(it):
        J=np.stack([(f(p+step*e)-f(p-step*e))/2 for e in np.eye(len(p))],1); g=J.T@r; H=J.T@J
        for _ in range(7):
            q=p+np.clip(-np.linalg.solve(H+lam*np.diag(np.diag(H)+1e-9),g),-15,15)*step; rq=f(q); cq=rq@rq
            if cq<c: break
            lam*=4
        else: break
        done=c-cq<1e-6*c; p,r,c=q,rq,cq; lam=max(lam/6,1e-6)
        if done: break
    return p,c
def block_start(img,mask,P,HV):
    """img BGR first frame, mask bool -> (x,y,yaw) of the block standing on the table"""
    n,lab,st,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8)); 
    if n>1: mask=lab==1+np.argmax(st[1:,4])
    ys,xs=np.nonzero(mask); x0=int(np.clip((xs.min()+xs.max())/2-15,0,224-31)); y0=int(np.clip(ys.min()-8,0,224-41)); sh=(41,31)
    I=img[y0:y0+sh[0],x0:x0+sh[1]].astype(float); Y=np.stack([I@[.114,.587,.299],I[...,2]*.15],-1)
    # leave out blue tape and white robot parts next to the block
    bad=((I[...,0]>I[...,2]+25)|(I.min(2)>150)).astype(np.uint8); W=1.-cv2.dilate(bad,np.ones((3,3)))
    near=cv2.dilate(mask[y0:y0+sh[0],x0:x0+sh[1]].astype(np.uint8),np.ones((9,9))); W*=.25+.75*near
    uc=(xs.min()+xs.max())/2; vt=ys.min(); cand=[]
    f=lambda q:_residual(q,Y,W,x0,y0,HV,P['z0'])
    top=REC.on_plane(uc,vt,P['z0']+P['h'])          # back edge of the top face
    for ya in np.arange(-.5,.5,.21):
        for dy in (.012,.018,.024): q=np.array([top[0],top[1]-dy,ya]); r=f(q); cand.append((r@r,tuple(q)))
    cand.sort(); best=min((_lm(f,q,[3e-4,7e-4,.04]) for _,q in cand[:4]),key=lambda a:a[1])
    return best[0]
