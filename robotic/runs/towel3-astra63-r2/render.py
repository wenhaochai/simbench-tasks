"""Construct a textured mesh in camera coordinates, then render both views."""
import ctypes
import numpy as np
import cv2
from scene import Camera
from solver import library
from robot import unit


def camera_plate(first,mask):
    # Remove dynamic objects from the first frame to recover a clean table.
    y,x=np.indices(mask.shape,dtype='f')
    seam=313.2+.0545*y
    clean=first.copy()
    erase=cv2.dilate(mask.astype('uint8'),np.ones((19,19),np.uint8)).astype(bool)
    erase|=(y>=181)&((x<155)|(x>497))
    erase|=(y>=340)&((x<221)|(x>470))
    erase|=(y>=382)&(x>=185)&(x<=300)
    erase|=(y>=450)
    # Fit smooth variation of table color and gain from the unobscured regions.
    glare=np.exp(-((x-391)**2+(y-294)**2)/(2*40**2))
    backglare=np.exp(-((x-359)**2+(y-55)**2)/(2*23**2))
    A=np.stack([x*0+1,x/640,y/480,x*y/(480*640),(x/640)**2,(y/480)**2,glare,backglare],axis=-1)
    use=(~erase)&(first[:,:,0]>76)&(np.abs(x-seam)>5)&(y<400)
    train=A[::4,::4][use[::4,::4]];val=first[::4,::4][use[::4,::4]]
    weights=np.linalg.lstsq(train,val,rcond=None)[0]
    plate=(A@weights).clip(104,255)
    plate-=np.exp(-((x-seam)/1.12)**2)[:,:,None]*57.
    # Diffuse the low frequency residual into the occluded regions; feather
    # out toward the known surface. Do not bake the arms' shadows into it.
    blur=lambda a:cv2.GaussianBlur(a,(0,0),sigmaX=6.,sigmaY=6.)
    known=cv2.resize((~erase).astype('f'),(160,120),interpolation=cv2.INTER_AREA)
    diff=cv2.resize((clean-plate)*(~erase)[:,:,None],(160,120),interpolation=cv2.INTER_AREA)
    diff=blur(diff)/(blur(known)[:,:,None]+.042)
    plate+=cv2.resize(diff,(640,480),interpolation=cv2.INTER_CUBIC)
    plate+=np.random.default_rng(352).normal(0,.92,(480,640,1))
    blend=np.minimum(1.,cv2.distanceTransform((~erase).astype('uint8'),cv2.DIST_L2,3)/30.)[:,:,None]
    # Keep small static objects at the far edge of the table.
    blend[(y<100)&(x>510)]=1.
    return np.uint8(np.clip(plate*(1-blend)+clean*blend,0,255))


def reverse_plate(grid):
    # Table surface in the opposite camera (incl. its seam and a light reflection).
    x,y=grid[:,:,0],grid[:,:,1]; h,w=x.shape
    gain=179.+.016*y-.00003*x*x+55.*np.exp(-((x+349.)**2+(y-401.)**2)/17500.)
    gain-=42.*np.exp(-((x+.081*y-6.)/2.3)**2)
    gain+=np.random.default_rng(584).normal(0,1.05,(h,w))
    tex=np.stack((gain,gain+.8,gain+2.2),axis=2)
    outside=(y<-247)|(np.abs(x)>1050)
    gy,gx=np.indices((h,w),dtype='f')
    wall=84.-gy*.08+np.exp(-((gx-90)**2+(gy-100)**2)/72000.)*29.-15.*np.exp(-((gx-480)**2)/21000.)
    tex[outside]=wall[outside,None]+[-8.,-2.,4.]
    return np.uint8(np.clip(tex,0,255))


def surface_grid(ny,nx):
    i=np.arange(ny*nx,dtype=np.int32).reshape(ny,nx)[:-1,:-1].ravel()
    return np.vstack([np.stack([i,i+1,i+nx],1),np.stack([i+nx,i+1,i+nx+1],1)])


def cptr(a):
    if a is None:return None
    assert a.flags.c_contiguous
    return ctypes.c_void_p(a.ctypes.data)


class View:
    def __init__(self,novel=False,render=False,first=None,mask=None):
        self.cam=cam=Camera(novel)
        self.novel=novel
        self.cfg=np.ascontiguousarray(np.r_[cam.eye,cam.R.ravel(),cam.f,cam.principal,cam.k],np.float32)
        self.grid=self.plate=None
        if render:
            y,x=np.indices((480,640));self.grid=np.ascontiguousarray(cam.at_height(np.stack([x,y],-1)),np.float32)
            self.plate=reverse_plate(self.grid) if novel else camera_plate(first,mask)


class Renderer:
    def __init__(self,first,mask,initial,render):
        self.lib=library('draw'); self.lib.render.restype=self.lib.shadow.restype=None
        self.views=[View(False,render,first,mask)]
        if render:self.views.append(View(True,True))
        self.tri=surface_grid(*initial.shape[:2]);self.shade=render
        self.texture=self.uv=self.shadow=None
        if render:
            # Project the initial material coordinates into the image and
            # extend the image texture a little under the seam.
            uv=self.views[0].cam.project(initial).reshape(-1,2)
            self.uv=np.ascontiguousarray(np.c_[uv,np.zeros(len(uv))],np.float32)
            self.texture=first.copy()
            border=cv2.dilate(mask.astype('uint8'),np.ones((13,13),np.uint8))>0
            self.texture[border & (~mask.astype(bool))]=np.median(first[mask>0],axis=0)
            self.shadow=np.empty((1024,1024),np.float32)
        self.labels=np.empty((480,640),np.uint8)
        self.out=np.empty((480,640,3),np.uint8)
        self.light=np.empty((480,640),np.float32)
        self.depth=np.empty_like(self.light)

    def draw(self,towel,rig):
        verts,faces,colors=rig
        xyz=np.ascontiguousarray(np.vstack([towel.reshape(-1,3),verts]),np.float32)
        tris=np.ascontiguousarray(np.vstack([self.tri,faces+towel.size//3]),np.int32)
        normals=None
        if self.shade:
            grad0,grad1=np.gradient(towel,axis=(0,1))
            normals=np.ascontiguousarray(unit(np.cross(grad1,grad0)),np.float32)
            self.lib.shadow(len(xyz),len(tris),*map(cptr,(xyz,tris,self.shadow)))
        pictures=[]
        for i,v in enumerate(self.views):
            self.lib.render(640,480,len(xyz),len(tris),len(self.tri),*map(cptr,(v.cfg,xyz,tris,colors,normals,self.uv,self.labels)),int(self.shade),*map(cptr,(self.texture,v.plate,v.grid,self.shadow,self.out,self.light,self.depth)))
            if not i:
                mask=self.labels==1
            if self.shade:
                # Filter visibility and use local z-buffer relief as a coarse
                # ambient occlusion term in the recesses of the towel.
                vis=cv2.GaussianBlur(self.light,(7,7),1.45)
                soft=cv2.resize(cv2.GaussianBlur(cv2.resize(vis,(160,120),interpolation=cv2.INTER_AREA),(13,13),2.5),(640,480))
                # Penumbra on the table gets broader away from contact.
                vis+=np.where(self.labels==0,.58,.13).astype('f')*(soft-vis)
                dark=np.zeros_like(vis)
                for size in (3,7,13):
                    d=self.depth-cv2.blur(self.depth,(size,size))
                    dark+=np.clip(np.minimum(d,35.-d)*.0055,0.,.07)
                gain=vis*(1.-cv2.GaussianBlur(dark,(5,5),1.1))
                pic=np.uint8((self.out*gain[:,:,None]).clip(0,255))
                pictures.append(cv2.GaussianBlur(pic,(3,3),.64))
        return mask,pictures
