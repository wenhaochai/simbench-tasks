"""Render the moving triangle meshes, including the occlusion-only pass."""
import ctypes as ct
from pathlib import Path
import cv2
import numpy as np
import imageio_ffmpeg
from meshes import MATERIAL, FOAM, arm_parts, foam_mesh, move, table_mesh
from model import CAM, NOVEL

lib = ct.CDLL(str(Path(__file__).with_name('raster.so')))
P = ct.c_void_p
lib.raster.argtypes = [P,ct.c_int,P,ct.c_int,ct.c_int,ct.c_int,P,P,P,P]
lib.raster.restype = None


def texture():
    """Block-laminated wood, grain mostly along world X."""
    rng = np.random.default_rng(207)
    w,h = 1320,850
    wood = np.empty((h,w,3),np.float32)
    wood[:] = [160,178,192]
    yy,xx = np.mgrid[:h,:w].astype(np.float32)
    for y in range(0,h,51):
        x = -int(rng.uniform(0,210))
        while x<w:
            dx = int(rng.uniform(200,450))
            select = np.s_[y:y+51,max(0,x):min(w,x+dx)]
            u,v = xx[select]-x, yy[select]-y
            jitter = rng.normal(0,16)
            a = rng.uniform(.01,.12)
            phase = v+np.sin(u*.018)*1.2+a*(u-170.)**2*.002
            grain = np.sin(phase*.69)+.4*np.sin(phase*1.8)
            noise = cv2.resize(rng.normal(0,1,(46,7)).astype('f'),(u.shape[1],u.shape[0]),interpolation=cv2.INTER_CUBIC)
            lum = jitter+grain*2.3+noise*4.8+4*np.sin(phase*.14+u*.012)-4*(v<1)
            if x>0:lum[:,0]-=15
            wood[select] += lum[:,:,None]+rng.normal(0,3.1,(1,1,3))
            x += dx
    wood += rng.normal(0,3.6,(h,w,1))
    return np.clip(wood,0,255).astype(np.uint8)


def backdrop(first,novel):
    # The far curtains don't move. Retain the visible upper area of the
    # camera's first image, filling in behind the arms with procedural cloth.
    y,x = np.mgrid[0:480,0:640].astype(np.float32)
    if novel:
        u = (x+.08*y)/80
        cloth = (2.*np.sin(2*u)+3*np.cos(8*u)+1.7*np.sin(15*u+1.7)+np.sin(34*u)+4*np.cos(3.2*u))
        cloth *= .5+.5*y/320
        bg = np.array([30.,24.,14.])+cloth[...,None]*[1.75,1.4,.88]
        bg += np.exp(-((x-315)/263)**2-(y-173)**2/22500)[:,:,None]*[30.,26.,11.]
        floor = np.clip((y-.12*x-300)/55.,0,1.)
        bg += floor[...,None]*[34,12,1]
    else:
        bg = first.astype(np.float32)
        u=x+y*.05
        k=3.*np.cos(u*.043)+1.7*np.cos(u*.136)+1.45*np.cos(y*.073+x*.06)
        cloth=np.array([13,9,4])+k[...,None]*[1.,.7,.48]
        # Pools of cyan light peeking out between the rack and drape.
        cyan = np.clip(1.1-(y-180)*.002,.2,1)[...,None]**2 *np.array([249.,229.,155.])
        wall = np.where(x<300,(110-(y-180)*.25+8*np.cos(y*.056))-x,
                        x-(528+(y-180)*.36+6*np.cos(y*.045)))
        alpha = np.clip(.5-wall*.25,0,1)[...,None]
        fill = cloth*(1-alpha)+cyan*alpha
        w=np.maximum(np.clip((y-187.)*.12,0,1)*(1-np.clip((y-340)*.027,0,1)),
                     np.clip((y-185.)*.08,0,1)*(x>92)*(x<565))
        # In the static band above the worktop and below its front edge,
        # no robot or object geometry from the input is retained.
        w *= np.clip((468-y)*.25,0,1)
        bg = bg*(1-w[:,:,None])+fill*w[:,:,None]
    return np.ascontiguousarray(np.clip(bg,0,255).astype(np.uint8))


def raster(tris, cam=CAM, ss=2, wood=None, bg=None):
    xyz = np.array([*cam.R.ravel(),*cam.T,*cam.pos,cam.f,*cam.center,cam.k1,cam.k2],dtype=np.float32)
    labels = np.zeros((480*ss,640*ss), np.uint8)
    full = bg is not None
    im = bg.copy() if full else None
    triangles = np.ascontiguousarray(tris, np.float32)
    lib.raster(triangles.ctypes.data,len(triangles),xyz.ctypes.data,ss,int(full),int(cam is NOVEL),
               labels.ctypes.data,im.ctypes.data if full else None,
               wood.ctypes.data if full else None,MATERIAL.ctypes.data)
    if full:
        if ss>1:
            im = cv2.resize(im,(640,480),interpolation=cv2.INTER_AREA)
        im = cv2.GaussianBlur(im,(5,5), .64 if cam is CAM else .43)
    return labels, im


class Scene:
    def __init__(self, robot, positions, rotations, h, first, render=True, ss=2):
        self.robot, self.positions, self.rotations = robot,positions,rotations
        self.foam = foam_mesh(h)
        self.render, self.ss = render, ss
        if render:
            self.wood = texture()
            self.bg = {camera:cv2.resize(backdrop(first,camera is NOVEL), (640*ss,480*ss))
                       for camera in (CAM,NOVEL)}

    def objects(self,j):
        a = [move(self.foam,self.positions[j],self.rotations[j])]
        for s in range(2):
            a.extend(arm_parts(self.robot,j,s))
        return a

    def frame(self,j):
        pieces = self.objects(j)
        pieces.append(table_mesh())
        geom = np.concatenate(pieces)
        if self.render:
            tags, cam = raster(geom,CAM,self.ss,self.wood,self.bg[CAM])
            _,nov = raster(geom,NOVEL,self.ss,self.wood,self.bg[NOVEL])
        else:
            tags,cam = raster(geom,CAM,self.ss)
            nov=None
        m = (tags==FOAM).astype(np.uint8)*255
        if self.ss>1:
            m = cv2.resize(m,(640,480),interpolation=cv2.INTER_AREA)
        # Labels approximate the hand-annotated visible region. Close narrow
        # gaps and the small interior slots, as in the development labels.
        m = (cv2.GaussianBlur(m,(5,5),1.12) >= 120).astype(np.uint8)
        contours = cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(m,contours,-1,1,cv2.FILLED)
        return m.astype(bool),cam,nov


def encoder(path):
    it=imageio_ffmpeg.write_frames(str(path), (640,480), fps=10, codec='libx264',
                                   pix_fmt_in='bgr24',pix_fmt_out='yuv420p',quality=None,
                                   output_params=['-preset','veryfast','-crf','15','-threads','1',
                                                  '-movflags','+faststart'])
    next(it)
    return it
