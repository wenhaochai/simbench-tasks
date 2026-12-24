"""Shared camera/mesh rasterization and visibility."""
import ctypes as C
from pathlib import Path
import numpy as np
from camera import CAMERA, W, H

_raster = C.CDLL(str(Path(__file__).resolve().with_name('raster.so'))).raster
_f = np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
_i = np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
_b = np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
_raster.argtypes = [C.c_int]*4 + [_f,C.c_int,_i,_f,_f,_f,_b,_b,C.c_int]
_raster.restype = None


def draw(mesh, camera=CAMERA, ss=1, rgb=False):
    v,f,items = mesh
    w,h = W*ss,H*ss
    z = np.zeros((h,w),'f')
    ids = np.zeros((h,w),'uint8')
    pixels = np.zeros((h,w,3) if rgb else (1,), 'uint8')
    _raster(w,h,ss,len(v),v,len(f),f,camera.coefficients().astype('f'),items,z,ids,pixels,int(rgb))
    return ids,pixels


def visible_mask(mesh):
    ids,_ = draw(mesh)
    return (ids>0)&(ids<=3)
