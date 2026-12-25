"""Project 3D triangles into shared depth, instance and optional color buffers."""
import ctypes
from pathlib import Path
import numpy as np

LIB = ctypes.CDLL(str(Path(__file__).with_name('raster.so')))
LIB.raster.restype = None
LIB.raster.argtypes = ([ctypes.c_int]*2 + [ctypes.c_void_p]*5 +
                       [ctypes.c_int,ctypes.c_void_p,ctypes.c_int])


def raster(cam, vertices, faces, colors, frame, label):
    ids,depth,image = frame
    uv,z = cam.project(vertices,True)
    height,width = ids.shape
    scale = width/640
    points = np.ascontiguousarray(np.c_[uv*scale+.5*(scale-1),z],np.float32)
    colors = np.ascontiguousarray(colors,np.float32) if image is not None else None
    faces = np.ascontiguousarray(faces,np.int32)
    def ptr(a):
        return a.ctypes.data if a is not None else None
    LIB.raster(width,height,ptr(depth),ptr(ids),ptr(image),ptr(points),ptr(colors),
               len(faces),ptr(faces),label)


def frame_buffers(scale=1,color=False):
    shape = round(480*scale),round(640*scale)
    image = np.zeros((*shape,3),np.uint8) if color else None
    return np.zeros(shape,np.uint8),np.full(shape,1e6,'float32'),image
