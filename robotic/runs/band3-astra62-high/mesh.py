from pathlib import Path
import ctypes
import numpy as np
_lib=ctypes.CDLL(str(Path(__file__).with_name('draw.so')))

def triangles(cam,depth,ids,image,obj,vertices,faces,colors=None):
    uv=cam.project(vertices)
    eye=cam.view(vertices)
    p=np.ascontiguousarray(np.column_stack([uv,eye[:,2]]),np.float32)
    faces=np.ascontiguousarray(faces,np.int32)
    args=[np.ascontiguousarray(c,np.float32) if c is not None else None for c in [colors]]
    c=args[0]
    ptr=lambda a:None if a is None else ctypes.c_void_p(a.ctypes.data)
    _lib.draw(depth.shape[1],depth.shape[0],ptr(depth),ptr(ids),ptr(image),obj,len(faces),ptr(faces),ptr(p),ptr(c))

def quadmesh(n,m,loop=False):
    ix=np.arange(n*m).reshape(n,m)
    a=ix[:,:-1].ravel()
    b=ix[:,1:].ravel()
    c=np.roll(ix,-1,axis=0)[:,1:].ravel()
    d=np.roll(ix,-1,axis=0)[:,:-1].ravel()
    if not loop:
        a,b,c,d=[q[:(n-1)*(m-1)] for q in (a,b,c,d)]
    return np.concatenate([np.stack([a,b,c],1),np.stack([a,c,d],1)]).astype(np.int32)

