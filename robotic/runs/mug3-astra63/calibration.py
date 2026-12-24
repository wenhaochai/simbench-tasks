"""Single-view fitting on the first image. World frame = nominal UR base, mm."""
import numpy as np
import cv2
from scipy.optimize import least_squares, minimize_scalar
from scipy.ndimage import map_coordinates
from mechanics import yaw, handle_lines


class Camera:
    def __init__(self,angles=(56.8467,54.5465,-6.6103),
                 pos=(-927.743,-713.583,702.465),f=370.197,uv=(318.06,173.686),k=.0308):
        a,b,roll=np.radians(angles)
        forward=np.array([np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),-np.sin(b)])
        right=np.array([np.sin(a),-np.cos(a),0.])
        self.R=yaw(roll)@np.stack([right,np.cross(forward,right),forward])
        self.pos=np.array(pos)
        self.f=f
        self.uv=np.array(uv)
        self.k=k

    def project(self,p):
        q=(p-self.pos)@self.R.T
        x=q[...,:2]/q[...,2:]
        return self.uv+self.f*x*(1+self.k*np.sum(x*x,axis=-1,keepdims=True))

    def plane(self,uv,z):
        x0=(uv-self.uv)/self.f
        x=x0.copy()
        for i in range(4):x=x0/(1+self.k*np.sum(x*x,axis=-1,keepdims=True))
        v=x@self.R[:2]+self.R[2]
        return self.pos+v*((z-self.pos[2])/v[...,2:])


C=Camera()


def fit_mug(s,first,mask):
    """Recover translation from the rim highlight, yaw from the handle contour."""
    y,x=np.where(mask)
    z=s.table+s.height
    a=np.arange(144)*(2*np.pi/144)
    circle=np.stack([np.cos(a),np.sin(a),np.zeros_like(a)],axis=1)
    normal=circle[:,:2].T
    radius=s.rt-1.25
    q=C.plane([x.max()-21., y.min()+17.],z)
    gray=first[:,:,1].astype(float)
    # If the handle points up or right in the image, the bounding box may
    # put the entire rim outside the local search band. Check its position
    # by voting for projected circles near the mask centroid first.
    guess=C.plane([x.mean()+2.,y.mean()-11.],z)
    gx,gy=np.mgrid[-25:25.1:2.5,-25:25.1:2.5]
    candidates=guess+np.column_stack((gx.ravel(),gy.ravel(),np.zeros(gx.size)))
    high=(gray-cv2.GaussianBlur(gray,(9,9),2.5)).clip(0,50)
    high=cv2.GaussianBlur(high.astype('f'),(5,5),.85)
    test=C.project(candidates[:,None]+radius*circle[None])
    votes=cv2.remap(high,test.astype('f'),None,cv2.INTER_LINEAR).mean(axis=1)
    coarse=candidates[votes.argmax()]
    if np.linalg.norm(C.project(q)-C.project(coarse))>4.5:
        q=coarse.copy()
    # Look for local maxima along radial lines rather than relying on a
    # segmented outer edge, which includes the thickness of the handle.
    for step in [6.,3.5,2.5,2.5]:
        uv=C.project(q+radius*circle)
        d=uv-uv.mean(0)
        d/=np.linalg.norm(d,axis=1,keepdims=True)
        offsets=np.linspace(-step,step,49)
        pixels=uv[None]+d[None]*offsets[:,None,None]
        b=map_coordinates(gray,pixels.transpose(2,0,1)[::-1],order=3)
        off=offsets[np.argmax(b,axis=0)]
        keep=(np.abs(off)<step)&(b.max(axis=0)>201)
        if keep.sum()<28:continue
        world=C.plane((uv+off[:,None]*d)[keep],z)
        res=least_squares(lambda p: np.linalg.norm(world[:,:2]-p[:2],axis=1)-p[2],
                          np.r_[q[:2],radius],loss='soft_l1',f_scale=.65)
        q[:2]=res.x[:2]
        radius=np.clip(res.x[2],s.rt-3,s.rt+1)

    # Fit the support function of the silhouette. Include the convex
    # envelope of the bottom and the two edges of the strap.
    center=q-[0,0,s.height/2]
    outline=handle_lines(s)[0]
    shape=np.array([[u,v,w] for u,w in outline for v in (-s.handle_width/2,s.handle_width/2)])
    boundary=np.vstack([q+circle*s.rt,q+circle*s.rb-[0,0,s.height-3]])
    body=(C.project(boundary)@normal).max(0)
    hull=cv2.convexHull(np.column_stack((x,y)).astype('f')).reshape(-1,2)
    obs=(hull@normal).max(0)+.45
    def score(angle):
        grip=C.project(center+shape@yaw(angle).T)
        residual=obs-np.maximum(body,(grip@normal).max(0)+s.band*.19)
        return (residual**2).mean()
    aa=np.arange(36)*np.pi/18
    start=aa[np.argmin([score(a) for a in aa])]
    angle=minimize_scalar(score,bounds=[start-.24,start+.24],method='bounded').x
    return np.r_[center[:2],angle]


def fit_stand(s,first):
    """Use the four edges of the light square plinth for position and yaw."""
    b,g,r=first.astype(np.int16).transpose(2,0,1)
    # Keep the top face isolated from adjacent post or background highlights.
    for threshold in (187,201,215,173):
        light=(g>threshold)&(r>threshold+3)&(r-b>20)&(r>g-10)
        n,l,stats,_=cv2.connectedComponentsWithStats(light.astype('uint8'))
        if n==1:continue
        quality=stats[:,4]/(1+np.abs(stats[:,2]*.74-stats[:,3])*.015)
        quality[0]=0
        k=quality.argmax()
        y,x=np.where(l==k)
        w,h,area=stats[k,2:]
        if 700<area<5500 and .45*w<h<1.1*w:break
    else:
        # A less chromatic view may lose the pale interior; use the outer
        # boundary of the largest warm shape in the table region instead.
        light=(r>165)&(r-b>15)&(r>=g)&(g>146)
        light[:30]=False;light[210:]=False
        contours,_=cv2.findContours(light.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        x,y=max(contours,key=cv2.contourArea)[:,0,:].T
    z=s.table+s.base
    pts=C.plane(np.column_stack([x,y]),z)[:,:2]
    rect=cv2.minAreaRect(pts.astype('f'))
    angle=np.radians((rect[2]+45)%90-45)
    # A square has pi/2 symmetry. Refine using robust support distances
    # so post and peg pixels inside the footprint don't bias the fit.
    a=np.arange(72)*np.pi/36
    dirs=np.stack([np.cos(a),np.sin(a)])
    extent=(pts@dirs).max(axis=0)+1.5
    def residual(p):
        t=a-p[2]
        curve=(p[3]-6.)*(np.abs(np.cos(t))+np.abs(np.sin(t)))+6.
        return np.r_[curve+p[:2]@dirs-extent,(p[3]-s.block)*2.]
    fit=least_squares(residual,np.r_[rect[0],angle,s.block],loss='soft_l1')
    return fit.x[:3]
