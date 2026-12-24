"""Visible silhouette and common depth-buffer renderer."""
import ctypes as ct
import cv2
import numpy as np
from mechanics import native
from calibration import C
from geometry import cup_mesh,stand_mesh,tool_meshes,place,place_tool
from arm import Arm,fk

_raster=native('raster')
_draw=_raster.draw
_draw.argtypes=[ct.c_int]*4+[ct.c_void_p]*6
_draw.restype=None
_ao=_raster.occlusion
_ao.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_float]
_ao.restype=None


class Canvas:
    def __init__(self,camera,scale=1,region=(0,0,640,360),rgb=False):
        self.s=scale
        x,y,w,h=region
        self.width=w*scale;self.height=h*scale
        self.view=np.array([*camera.pos,*camera.R.ravel(),camera.f*scale,
                      *((camera.uv-[x,y]+.5)*scale-.5),camera.k],dtype='f')
        self.ids=np.zeros((self.height,self.width),dtype=np.uint8)
        self.depth=np.zeros(self.ids.shape,dtype='f')
        self.img=np.zeros((*self.ids.shape,3),dtype=np.uint8) if rgb else None

    def draw(self,mesh,shaded=True):
        v,f=mesh
        _draw(self.width,self.height,len(v),len(f),v.ctypes.data,f.ctypes.data,
            self.view.ctypes.data,self.depth.ctypes.data,self.ids.ctypes.data,
            self.img.ctypes.data if self.img is not None and shaded else None)

    def ao(self):
        _ao(self.width,self.height,self.depth.ctypes.data,self.ids.ctypes.data,
            self.img.ctypes.data,self.view[12])


class Masks:
    def __init__(self,s,tree):
        self.mug=cup_mesh(s)
        self.tree=stand_mesh(s,tree)
        self.gripper=tool_meshes(s,False)
        self.links=Arm().meshes

    def one(self,pose,hand,joints=None):
        cup=place(self.mug,pose[3:12].reshape(3,3).T,pose[:3])
        uv=C.project(cup[0][:,:3])
        x,y=np.maximum(np.floor(uv.min(0)-4).astype(int),0)
        X,Y=np.minimum(np.ceil(uv.max(0)+5).astype(int),[640,360])
        m=np.zeros((360,640),bool)
        if X<=x or Y<=y:return m
        buf=Canvas(C,3,(x,y,X-x,Y-y))
        buf.draw(cup)
        buf.draw(self.tree)
        for part in place_tool(self.gripper,hand):buf.draw(part)
        if joints is not None:
            # Other links rarely enter this crop but may occlude the cup
            # for a different robot path or a displaced cup.
            positions,rotations=fk(joints)
            for mesh,R,p in zip(self.links,rotations,positions):
                buf.draw(place(mesh,R,p))
        # Model the smooth, hole-filled outer contours in the annotations.
        # The fingers still cut open notches in the outline.
        visible=(buf.ids==1).astype(np.uint8)*255
        coverage=cv2.resize(visible,(X-x,Y-y),interpolation=cv2.INTER_AREA)
        a=(cv2.GaussianBlur(coverage,(3,3),.58)>127).astype(np.uint8)
        contours,_=cv2.findContours(a,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(a,contours,-1,1,-1)
        m[y:Y,x:X]=a
        return m

    def sequence(self,poses,hands,joints):
        masks=np.empty((len(poses),360,640),dtype=bool)
        for i,(pose,hand,q) in enumerate(zip(poses,hands,joints)):
            masks[i]=self.one(pose,hand,q)
        return masks
