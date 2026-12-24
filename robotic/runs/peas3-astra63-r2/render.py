"""Depth rendering and optical footprint of the granular material."""
import numpy as np
import cv2
from ctypes import CDLL,c_void_p,c_int
from scene import HERE,Camera
from meshes import Models

class Renderer:
    def __init__(self,s):
        self.s=s;self.mesh=Models(s)
        self.cam=s.cam
        self.novel=Camera.look_at([612,773,601],[255,60,110],691)
        self.fn=CDLL(str(HERE/'raster.so')).raster
        self.fn.argtypes=[c_void_p,c_int,c_int,c_void_p,c_int,c_void_p,c_int,c_void_p,c_void_p,c_void_p,c_void_p,c_void_p]
        self.fn.restype=None
        rng=np.random.default_rng(48)
        self.radii=np.ascontiguousarray(s.radius,dtype=np.float32)
        # Dried yellow peas: a spread of albedos, associated with grains, not pixels.
        n=len(s.radius)
        self.color=(np.array([103,149,206.])+rng.normal(size=(n,1))*[20,17,15]+rng.normal(size=(n,3))*[7,4,4]).astype(np.float32)
        self.plate=None

    def background(self):
        # Keep the static clutter, red tray and plywood from the input photograph.
        # Erase the tool and its shadow; inside walls and the bed are rendered in 3D.
        a=self.s.im.copy()
        # The arm and scoop start on the left, above the box. Continue the
        # horizontal rail from an unobscured section in this same image.
        a[:37,20:125]=a[:37,254:359]
        # Fill the part of the tabletop hidden by the tool's initial shadow.
        rng=np.random.default_rng(210)
        board=np.median(a[64:72,333:382],axis=(0,1))
        h,w=87,294
        patch=cv2.resize(rng.normal(0,2,(6,32)).astype('float32'),(w,h),interpolation=cv2.INTER_CUBIC)
        patch=np.clip(patch[...,None]+board+np.linspace(-3.,3.,h)[:,None,None],0,255)
        alpha=np.zeros(a.shape[:2],np.float32)
        cv2.fillPoly(alpha,[np.int32([[47,39],[309,39],[299,70],[245,88],[180,94],[150,70],[17,86]])],1.)
        alpha=cv2.GaussianBlur(alpha,(13,13),2.5)
        sl=np.s_[37:37+h,18:18+w]
        alpha=alpha[sl][...,None];a[sl]=np.uint8(alpha*patch+(1-alpha)*a[sl])
        # The entire inside of the box is subsequently drawn by the renderer.
        cv2.fillConvexPoly(a,np.int32([[49,56],[164,59],[113,221],[-12,216],[-2,152]]),(99,115,127))
        return np.ascontiguousarray(a)

    def frame(self,i,photo=True,rgb=False,S=1):
        cam=self.cam if photo else self.novel
        s=self.s
        C=np.float32([*cam.eye,*cam.R.ravel(),cam.f,*cam.c,cam.k]);tri=self.mesh.triangles(i,photo)
        p=s.pos[i]
        labels=np.empty((480*S,640*S),np.uint8)
        out=np.empty((480*S,640*S,3),np.uint8) if rgb else None
        if rgb and self.plate is None:self.plate=self.background()
        self.fn(C.ctypes.data,S,int(photo),self.plate.ctypes.data if rgb else None,
                len(tri),tri.ctypes.data,len(p),p.ctypes.data,self.radii.ctypes.data,self.color.ctypes.data,
                labels.ctypes.data,out.ctypes.data if rgb else None)
        if rgb:
            if S>1:out=cv2.resize(out,(640,480),interpolation=cv2.INTER_AREA)
            out=cv2.GaussianBlur(out,(3,3),.57 if photo else .44)
        return labels,out

    def silhouette(self,labels):
        # The reference masks describe whole patches of material, including tiny
        # inter-grain gaps, but exclude most isolated specks. Model a finite PSF.
        p=(labels==1).astype(np.uint8)*255
        a=cv2.GaussianBlur(p,(17,17),2.6)
        w=np.uint8(a>75)
        w=cv2.morphologyEx(w,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
        w=cv2.morphologyEx(w,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        return w.astype(bool)&self.s.region

    def masks(self):
        out=np.empty((len(self.s.t),480,640),bool)
        for i in range(len(out)):
            lab,_=self.frame(i)
            out[i]=self.silhouette(lab)
        return out
