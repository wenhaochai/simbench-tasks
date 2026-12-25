import numpy as np
import cv2
from scipy.optimize import least_squares
from model import lift, project, rz, unpack
from scipy.spatial import ConvexHull
from itertools import product

corners=np.array(list(product([-1.,1.],repeat=3)))

def boundary(mask):
    return np.vstack([np.argwhere(mask[:,1:]!=mask[:,:-1])[:,::-1]+[.5,0],
                      np.argwhere(mask[1:]!=mask[:-1])[:,::-1]+[0,.5]])

def distances(edge,parts):
    # Discrepancy between the observed contour and the projected union of convex pieces.
    out=np.full(len(edge),np.inf)
    for part in parts:
        eq=ConvexHull(part).equations
        d=np.max(edge@eq[:,:2].T+eq[:,2],axis=1)
        out=np.minimum(out,d)
    return out

def fit_mug(scene,mask):
    e=boundary(mask)
    a=np.arange(64)*(2*np.pi/64)
    circle=np.array([np.cos(a),np.sin(a),np.zeros_like(a)]).T
    h=scene.height
    z=scene.floorZ+h
    cup=np.vstack([circle*scene.top,circle*scene.bottom+[0,0,4-h],circle*(scene.bottom-3)+[0,0,-h]])
    parts=[cup]
    for bar in scene.handle():
        p,r=unpack(bar);parts.append((corners*bar[12:])@r.T+p)
    dirs=circle[:,:2].T
    ext=(e@dirs).max(0)
    guess=lift(np.argwhere(mask).mean(0)[::-1],z-h*.5)[:2]
    def cost(mug):
        x,y,yaw=mug
        q=rz(yaw);p=[x,y,z]
        pix=[project(pts@q.T+p) for pts in parts]
        return np.r_[distances(e,pix),((np.vstack(pix)@dirs).max(0)-ext)*.95]
    # Multiple initial guesses for the azimuth of the handle.
    cand=[np.r_[guess,np.pi+a] for a in [-.55,0,.55,-1.25,1.25,2.,-2.,3.14]]
    fits=[least_squares(cost,k,loss='soft_l1',f_scale=.8,max_nfev=27) for k in cand]
    return min(fits,key=lambda f:f.cost).x

def fit_stand(scene,image):
    b,g,r=image.astype(float).transpose(2,0,1)
    wood=((r>162)&(r>b+24)&(g>b+9)&(g>135)&(r>g-3)).astype('uint8')
    wood=cv2.morphologyEx(wood,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,labels,stats,centers=cv2.connectedComponentsWithStats(wood)
    valid=(stats[:,2]<220)&(stats[:,3]>32)&(centers[:,1]<275)
    k=1+np.argmax((stats[:,4]*valid)[1:]);mask=labels==k
    y,u=np.where(mask);lo=y.max();v=u[y>lo-44]
    x0=(v.min()+v.max())*.5
    guess=lift([x0,lo-33],scene.floorZ+scene.baseH)
    e=boundary(mask);e=e[e[:,1]>lo-54]
    # Fit the square foot and its azimuth. Color threshold mostly picks out the top face.
    w=scene.baseW/2
    box=corners*[w,w,2]+[0,0,scene.baseH-2]
    def residual(p):
        x,y,a=p
        return np.r_[distances(e,[project(box@rz(a).T+[x,y,scene.floorZ])]), a/.018]
    return least_squares(residual,[*guess[:2],0],loss='cauchy',f_scale=1.6).x
