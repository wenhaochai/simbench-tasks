import cv2,numpy as np
from model import project,unproject,rot,phys
from scipy.optimize import least_squares

def holes(im):
    # Local contrast of dark spots within the blue plastic of the rim.
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f')
    a=cv2.GaussianBlur(gray,(5,5),.9);m=cv2.GaussianBlur(gray,(15,15),3.3)-a
    y,x=np.where((m==cv2.dilate(m,np.ones((7,7),np.uint8)))&(m>5))
    mask=(x>=7)&(y>=7)&(x<633)&(y<473);x=x[mask];y=y[mask]
    b,g,r=cv2.split(im.astype('f'));color=cv2.blur(b-r,(11,11))[y,x];lum=cv2.blur(b,(11,11))[y,x]
    dr=np.rint(4.5*np.exp(1j*np.arange(16)*np.pi/8));ring=a[y[:,None]+dr.imag.astype(int),x[:,None]+dr.real.astype(int)]-a[y,x,None]
    weights=(np.sort(ring,axis=1)[:,:6].mean(1)*.6+ring.mean(1)*.4)*np.clip((color-15)/25,.02,1)*np.clip((lum-90)/75,.1,1)
    ok=weights>5;x=x[ok];y=y[ok];weights=weights[ok]
    if len(x) == 0:
        return np.empty((0,2)), weights
    dx,dy=np.mgrid[-3:4,-3:4].reshape(2,-1);ii=(m[y[:,None]+dy,x[:,None]+dx]-.28*m[y,x,None]).clip(0);ii/=ii.sum(1,keepdims=True)
    return unproject(np.array([x+ii@dx,y+ii@dy]).T,20)[:,:2],weights

def racket(im):
    # Consensus over all assignments of a detected dark spot to one of nine screws.
    pts,w=holes(im);inds=np.argsort(-w)[:55];pts=pts[inds];w=w[inds]
    theta=np.deg2rad(np.arange(-100,260,40))
    def offsets(yaw):
        a=theta-np.deg2rad(yaw)[...,None];return 101*np.stack([np.cos(a),-np.sin(a)],-1)
    p=np.array([-112.,621.,4.])
    if len(pts)<3:return p
    ang=np.arange(-16,25,1);o=offsets(ang);P=pts[None,:,None,:]-o[:,None,:,:]
    sel=np.where((abs(P[...,0]+110)<102)&(abs(P[...,1]-620)<88));P=P[sel];aa=ang[sel[0]]
    if len(P)==0:return p
    pred=P[:,None]+offsets(aa);d2=np.sum((pred[:,:,None]-pts)**2,axis=-1)
    qual=np.clip(w/33.,.1,1)
    score=(qual/(1+d2/12)).max(2).sum(1)-.0007*(aa-5)**2
    i=score.argmax();p=np.r_[P[i],aa[i]]
    for _ in range(3):
        pred=p[:2]+offsets(p[2]);d2=np.sum((pred[:,None]-pts)**2,axis=-1);best=(d2/qual).argmin(1);ok=d2[np.arange(9),best]<20
        if ok.sum()<3:break
        p=least_squares(lambda v:(v[:2]+offsets(v[2])[ok]-pts[best[ok]]).ravel(),p,loss='soft_l1').x
    # ambiguity modulo 40 degrees, use colour of the shaft
    yaw=p[2]+np.array([-40,0,40]);ang=np.deg2rad(yaw);xy=p[:2]+np.arange(-192,-119,3)[None,:,None]*np.stack([np.cos(ang),np.sin(ang)],1)[:,None,:]
    uv=project(np.dstack([xy,np.full(xy.shape[:2],15)]));s=cv2.remap(im,uv.astype('f'),None,cv2.INTER_LINEAR).astype(float)
    quality=(s[:,:,0]-s[:,:,2]).clip(0,75).mean(1)-.075*(yaw-4)**2;p[2]=yaw[quality.argmax()]
    return p

def initial(im,mask):
    rad=phys['ballRadius'];uv=np.argwhere(mask>0).mean(0)[::-1]
    pos=unproject(uv,rad)[0]
    xy=racket(im)
    return np.r_[pos,xy[:2],11.6,rot([0,.89,xy[2]]).T.flatten(),np.zeros(6)]
