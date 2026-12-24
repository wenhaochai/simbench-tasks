"""Projection of the simulated shapes and writing the two camera streams."""
import numpy as np
import cv2
from ctypes import c_int,c_void_p
from dynamics import getlib
from geometry import Models, join
from model import CAM,Camera

NOVEL=Camera.look([1.265,.437,.51],[.628,.046,.104],713)
lib=getlib('render')
lib.draw.argtypes=[c_int,c_int,c_void_p,c_int,c_void_p,c_int,c_void_p,c_void_p,c_void_p,c_void_p,c_void_p,c_int]
lib.draw.restype=None


def raster(mesh,camera,s,detail=False,scale=1,z0=None):
    w,h=camera.width*scale,camera.height*scale
    cam=np.r_[camera.eye,camera.R.ravel(),camera.f*scale,(camera.c+.5)*scale-.5,camera.k].astype('f')
    if z0 is not None:z=z0.copy()
    else:z=np.zeros((h,w),np.float32)
    obj=np.zeros((h,w),'uint8');im=np.empty((h,w,3) if detail else (0,),np.float32)
    v,f=mesh;assert v.shape[1]==13 and v.flags.c_contiguous and f.flags.c_contiguous
    assert v.dtype==np.float32 and f.dtype==np.int32
    ext=np.r_[s[:6],s[12:15]].astype('f')
    lib.draw(w,h,cam.ctypes.data,len(v),v.ctypes.data,len(f),f.ctypes.data,z.ctypes.data,
             obj.ctypes.data,im.ctypes.data,ext.ctypes.data,int(detail))
    return obj,z,im


def silhouettes(states,models):
    """Single-sample object-ID pass of the same geometry used for RGB."""
    masks=np.zeros((len(states),480,640),bool)
    for i,state in enumerate(states):
        obj,_,_=raster(models.frame(state,i),CAM,state)
        masks[i]=obj==1
    return masks


def encoder(path,w,h):
    import imageio_ffmpeg as ff
    stream=ff.write_frames(str(path),(w,h),pix_fmt_in='bgr24',pix_fmt_out='yuv420p',fps=10,
                           codec='libx264',quality=None,ffmpeg_log_level='error',
                           output_params=['-crf','16','-preset','veryfast','-threads','1','-movflags','+faststart'])
    stream.send(None)
    return stream


def movies(path,states,models,im,mask):
    from backdrop import Background
    from contextlib import ExitStack,closing
    with ExitStack() as stack:
        scenes=[]
        for camera,name in [(CAM,'camera'),(NOVEL,'novel')]:
            bg=Background(camera,im,mask,states[0],name=='novel')
            stream=stack.enter_context(closing(encoder(path/(name+'.mp4'),camera.width,camera.height)))
            scenes.append((bg,stream))
        for i,s in enumerate(states):
            mesh=models.frame(s,i)
            for bg,stream in scenes:
                frame=bg.render(s,mesh)
                stream.send(np.ascontiguousarray(frame,dtype=np.uint8))
