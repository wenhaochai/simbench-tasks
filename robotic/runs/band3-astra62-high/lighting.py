import ctypes
import cv2 as cv
import numpy as np
from geometry import A, B, UP, BASE, WIDTH, LENGTH, CAP_LEN, CAP_RADIUS, STEM_RADIUS, PEGS, normalize
from mesh import triangles, _lib
from render import cylinder, boxmesh


class DirectionalLight:
    size = 768
    pixels_per_metre = 900.

    def __init__(self):
        self.eye = np.array([-.20, -.27, .72])
        target = np.array([.19, .00, .03])
        forward = normalize(target-self.eye)
        right = normalize(np.cross(forward, UP))
        self.rot = np.stack([right, np.cross(forward,right), forward])

    def view(self, vertices):
        return (vertices-self.eye) @ self.rot.T

    def project(self, vertices):
        return self.view(vertices)[...,:2]*self.pixels_per_metre + self.size/2


class Shadows:
    def __init__(self, cameras):
        self.light = light = DirectionalLight()
        self.fixed = np.full((light.size,light.size),100.,np.float32)
        self.ids = np.zeros(self.fixed.shape,np.uint8)
        axes = np.stack([A,B,UP],axis=1)
        objects = [boxmesh(BASE+A*.003+UP*.116,axes,[.003,WIDTH/2,.116],[0,0,0]),
                   boxmesh(BASE-A*.15-UP*.003,axes,[.15,WIDTH/2,.003],[0,0,0])]
        for p in PEGS:
            objects.extend([cylinder(p,-A,STEM_RADIUS,LENGTH,[0,0,0]),
                            cylinder(p-A*(LENGTH-CAP_LEN),-A,CAP_RADIUS,CAP_LEN,[0,0,0])])
        for v,f,c in objects:
            triangles(light,self.fixed,self.ids,None,1,v,f)
        y,x=np.indices((480,640))
        pixels=np.stack([x,y],axis=-1)
        self.coefficients=[]
        for cam in cameras:
            dirs=cam.rays(pixels)@light.rot.T
            dirs[:,:,:2]*=light.pixels_per_metre
            origin=light.view(cam.eye)
            origin[:2]=light.project(cam.eye)
            self.coefficients.append((origin.astype('float32'),dirs.astype('float32')))

    def update(self,v,f,ribbon,rf):
        self.depth=self.fixed.copy()
        triangles(self.light,self.depth,self.ids,None,1,v,f)
        triangles(self.light,self.depth,self.ids,None,1,ribbon,rf)

    def apply(self,i,depth,image):
        origin,dirs=self.coefficients[i]
        mask=np.zeros(depth.shape,np.float32)
        def ptr(a):
            return ctypes.c_void_p(a.ctypes.data)
        _lib.shadow_mask(depth.size,self.light.size,ptr(depth),ptr(dirs),ptr(origin),ptr(self.depth),ptr(mask))
        mask=cv.GaussianBlur(mask,(0,0),3.0 if i==0 else 2.1)
        shade=1-(.13 if i==0 else .24)*mask
        image[:]=np.uint8(image*shade[:,:,None])
