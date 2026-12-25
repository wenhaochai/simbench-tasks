import cv2 as cv
import numpy as np
from scipy.sparse import bmat,diags
from scipy.sparse.linalg import spsolve


def complete_band(mask,first):
    """Continue both outlines across the part of the loop hidden by the arm."""
    blue,green,red=first.astype(float).transpose(2,0,1)
    purple=((blue-green>35)&(blue-red>30)&(blue>104)).astype('uint8')
    purple=cv.dilate(purple,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))
    arm=np.zeros(mask.shape,np.uint8)
    for c in cv.findContours(purple,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        if cv.contourArea(c)>45:
            cv.drawContours(arm,[cv.convexHull(c)],0,1,-1)
    boundary=cv.dilate(arm,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))
    if not np.any(boundary.astype(bool)&(mask>0)):
        return mask
    yy,xx=np.nonzero(mask)
    xy=np.stack([xx,yy],1)
    center=(xy.min(0)+xy.max(0))/2
    num=360
    phi=np.arange(num)*2*np.pi/num
    dirs=np.stack([np.cos(phi),np.sin(phi)],1)
    q=xy-center
    r=np.linalg.norm(q,axis=1)
    idx=np.rint(np.arctan2(q[:,1],q[:,0])*num/(2*np.pi)).astype(int)%num
    low=np.full(num,np.inf)
    high=np.zeros(num)
    np.minimum.at(low,idx,r)
    np.maximum.at(high,idx,r)
    ok=high>0
    low[~ok]=0
    def visible(rad):
        uv=np.rint(center+rad[:,None]*dirs).astype(int)
        return ok & (boundary[uv[:,1].clip(0,mask.shape[0]-1),uv[:,0].clip(0,mask.shape[1]-1)]==0)
    # Coupled periodic smoothing splines. A first derivative cost on the
    # radial width stabilises the continuation if only one edge can be seen.
    d2=diags([np.ones(num-1),np.full(num,-2),np.ones(num-1),[1.],[1.]],[-1,0,1,1-num,num-1],shape=(num,num),format='csc')
    curv=20*(d2.T@d2)
    width=-2.2*d2
    kl=visible(low).astype(float)
    kh=visible(high).astype(float)
    if min(kl.sum(), kh.sum()) < 6 or not np.any((kl != 0) & (kh != 0)):
        return mask
    system=bmat([[curv+width+diags(kl),-width],[-width,curv+width+diags(kh)]],format='csc')
    edge=spsolve(system,np.r_[kl*low,kh*high]).reshape(2,num)
    inner,outer=edge
    # Continue the boundary tangents through a substantial occlusion. A
    # quadratic arc is well conditioned when the two tangents intersect.
    known=kl.astype(bool)&kh.astype(bool)
    positions=center+dirs*((inner+outer)*.5)[:,None]
    for i in np.where(known & ~np.roll(known,-1))[0]:
        k=1
        while k<num and not known[(i+k)%num]:
            k+=1
        if k<6 or k>num*.34:
            continue
        j=(i+k)%num
        ids=(i+np.arange(k+1))%num
        if not np.any(boundary[np.rint(positions[ids,1]).astype(int).clip(0,mask.shape[0]-1),np.rint(positions[ids,0]).astype(int).clip(0,mask.shape[1]-1)]):
            continue
        pa,pb=positions[[i,j]]
        a=pa-positions[(i-8)%num]
        b=positions[(j+8)%num]-pb
        chord=np.linalg.norm(pb-pa)
        a/=max(.0001,np.linalg.norm(a))
        b/=max(.0001,np.linalg.norm(b))
        slopes=np.stack([a,b],axis=1)
        if abs(np.linalg.det(slopes))<.04:
            continue
        da,db=np.linalg.solve(slopes,pb-pa)
        if min(da,db)<0 or max(da,db)>1.7*chord:
            continue
        control=pa+da*a
        t=np.linspace(0,1,3*k+1)[:,None]
        arc=((1-t)**2*pa+5*(1-t)*t*control+t*t*pb)/((1-t)**2+5*(1-t)*t+t*t)
        delta=arc-center
        angle=np.unwrap(np.arctan2(delta[:,1],delta[:,0]))
        angle-=angle[0]
        q=np.arange(k+1)*2*np.pi/num
        mid=np.interp(q,angle,np.linalg.norm(delta,axis=1))
        thickness=np.linspace(outer[i]-inner[i],outer[j]-inner[j],k+1)
        inner[ids]=mid-.5*thickness
        outer[ids]=mid+.5*thickness
    shape=np.zeros(mask.shape,'uint8')
    rad=lambda r:np.rint(center+r[:,None]*dirs).astype('int32')
    cv.fillPoly(shape,[rad(outer+.5)],1)
    cv.fillPoly(shape,[rad(inner-.5)],0)
    return (mask>0) | ((shape>0)&(arm>0))
