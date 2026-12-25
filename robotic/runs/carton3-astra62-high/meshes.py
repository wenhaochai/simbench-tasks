import ctypes as ct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_LIBRARY = ct.CDLL(str(ROOT/'raster.so'))
_draw = _LIBRARY.render
I, P, F = ct.c_int, ct.c_void_p, ct.c_float
_draw.argtypes = [I,I,P,P,P,I,P,I,P,I,P,P,P,I,I,F,F,P,P,I,I,I]
_draw.restype = None


def matrix(rotation, position):
    return np.ascontiguousarray(np.column_stack((rotation,position)),np.float64)


def mesh(vertices, normals, faces, color, uv=None):
    vertices = np.asarray(vertices)
    if uv is None:
        uv = np.zeros((len(vertices),2))
    packed = np.column_stack([vertices,normals,np.broadcast_to(color,vertices.shape),uv])
    return np.ascontiguousarray(packed,np.float32),np.ascontiguousarray(faces,np.int32)


def combine(parts):
    vertices, faces = [], []
    offset = 0
    for v,f in parts:
        vertices.append(v)
        faces.append(f+offset)
        offset += len(v)
    return np.ascontiguousarray(np.vstack(vertices),np.float32),np.ascontiguousarray(np.vstack(faces),np.int32)


def place(shape, position=(0,0,0), rotation=None):
    v,faces = shape
    v = v.copy()
    if rotation is not None:
        v[:,:3] = v[:,:3] @ rotation.T
        v[:,3:6] = v[:,3:6] @ rotation.T
    v[:,:3] += position
    return v, faces


def grid_faces(rows, columns):
    start = np.arange((rows-1)*columns).reshape(rows-1,columns)[:,:-1].ravel()
    a = np.stack([start,start+columns,start+1],axis=1)
    b = np.stack([start+1,start+columns,start+columns+1],axis=1)
    return np.vstack([a,b])


def rounded(size, color, bevel=.002):
    half = np.array(size)
    radius = min(bevel,.75*min(half))
    faces = []
    for axis in range(3):
        j,k = (axis+1)%3,(axis+2)%3
        for sign in (-1,1):
            lines = [np.array([-v,-v+.47*radius,-v+radius,v-radius,v-.47*radius,v]) for v in half[[j,k]]]
            uv = np.array(np.meshgrid(*lines,indexing='ij')).reshape(2,-1)
            raw = np.zeros((uv.shape[1],3))
            raw[:,axis] = half[axis]*sign
            raw[:,[j,k]] = uv.T
            center = raw.clip(-half+radius,half-radius)
            normal = raw-center
            normal /= np.linalg.norm(normal,axis=1,keepdims=True)
            faces.append(mesh(center+radius*normal,normal,grid_faces(6,6),color))
    return combine(faces)


def ellipsoid(size, color):
    half = np.array(size)
    pitch,yaw = np.meshgrid(np.linspace(-np.pi/2,np.pi/2,13),np.linspace(0,2*np.pi,21),indexing='ij')
    unit = np.stack([np.cos(pitch)*np.cos(yaw),np.cos(pitch)*np.sin(yaw),np.sin(pitch)],axis=-1).reshape(-1,3)
    normal = unit/half
    normal /= np.linalg.norm(normal,axis=1,keepdims=True)
    return mesh(unit*half,normal,grid_faces(13,21),color)


def shaft(radius, half, color, bevel=.001):
    b = min(bevel,.4*half,.4*radius)
    r = np.array([0,radius-b,radius-.3*b,radius,radius,radius-.3*b,radius-b,0])
    z = np.array([-half,-half,-half+.3*b,-half+b,half-b,half-.3*b,half,half])
    nz = np.array([-1,-1,-.7071,0,0,.7071,1,1])
    angle = np.linspace(0,2*np.pi,33)
    def rings(rad, height):
        x = rad[:,None]*np.cos(angle)
        y = rad[:,None]*np.sin(angle)
        return np.stack(np.broadcast_arrays(x,y,height[:,None]),axis=-1).reshape(-1,3)
    return mesh(rings(r,z),rings(np.sqrt(1-nz**2),nz),grid_faces(len(r),len(angle)),color)


def tube(path, radius, color):
    path = np.array(path)
    direction = np.gradient(path,axis=0)
    direction /= np.linalg.norm(direction,axis=1,keepdims=True)
    ref = np.eye(3)[np.argmin(abs(direction.mean(0)))]
    right = np.cross(direction,ref)
    right /= np.maximum(np.linalg.norm(right,axis=1,keepdims=True),1e-9)
    up = np.cross(direction,right)
    a = np.linspace(0,2*np.pi,9)
    normal = right[:,None,:]*np.cos(a)[None,:,None]+up[:,None,:]*np.sin(a)[None,:,None]
    vertices = path[:,None]+radius*normal
    return mesh(vertices.reshape(-1,3),normal.reshape(-1,3),grid_faces(len(path),len(a)),color)


class Canvas:
    def __init__(self, cam, bg=None, shape=(480,640)):
        self.shadow = None
        self.image = None if bg is None else bg.copy()
        self.depth = np.zeros(shape,np.float32)
        self.ids = np.zeros(shape,np.uint8)
        self.h,self.w = shape
        transform = matrix(cam.rot,-cam.rot @ cam.center)
        self.cam = np.ascontiguousarray(np.r_[transform.ravel(),cam.f,cam.principal],np.float64)

    def draw(self, shape, rotation, position, idx, tex=None, shine=0, level=1, material=0):
        vertices,faces = shape
        transform = matrix(rotation,position)
        sh = self.shadow
        _draw(self.h,self.w,None if self.image is None else self.image.ctypes.data,
              self.depth.ctypes.data,self.ids.ctypes.data,idx,vertices.ctypes.data,len(vertices),
              faces.ctypes.data,len(faces),transform.ctypes.data,self.cam.ctypes.data,
              None if tex is None else tex.ctypes.data,0 if tex is None else tex.shape[0],
              0 if tex is None else tex.shape[1],shine,level,
              None if sh is None else sh.cam.ctypes.data,None if sh is None else sh.depth.ctypes.data,
              0 if sh is None else sh.w,0 if sh is None else sh.h,material)
