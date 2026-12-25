from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from model import Mesh, METAL, DARK, LIGHT, RUBBER
from scene import CAM,Camera
import ctypes

raster=ctypes.CDLL(str(Path(__file__).with_name('raster.so')))
ptr=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
buf=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
raster.mask.argtypes=[ctypes.c_int,ctypes.c_int,ptr,ptr,buf]
raster.draw.argtypes=[ctypes.c_int]*3+[ptr,ptr,buf,buf]
raster.mask.restype=raster.draw.restype=None

def cameraInfo(c,scale=1.):
    return np.r_[c.pos,c.R.ravel(),c.f*scale,(c.center+.5)*scale-.5,c.k].astype(np.float32)

def silhouette(scene, moving):
    m=np.zeros((480,640),np.uint8)
    raster.mask(len(scene),moving,scene,cameraInfo(CAM),m)
    occluded = (m == 2)
    m[occluded] = 0
    # Annotation treats enclosed holes as part of the foam silhouette.
    contours=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(m,contours,-1,1,cv2.FILLED)
    return m.astype(bool) & ~occluded

@lru_cache(None)
def table():
    m=Mesh()
    for x in [-.5,.5]:
        for y in [-.3,.3]:
            m.box([x,y,-.35],[.055,.055,.63],METAL)
        m.box([x,0,-.075],[.06,.66,.08],DARK)
    m.box([0,-.288,-.08],[1.01,.044,.067],DARK)
    m.box([.008,0,-.021],[1.16,.734,.04],(91,116,154))
    m.box([.008,0,-.001],[1.16,.734,.002],(128,159,185,2))
    for s in [-1,1]:
        for x in [.422,.47]:
            m.box([x*s,0,.01],[.021,.729,.02],DARK)
            m.box([x*s,0,.021],[.006,.729,.002],RUBBER)
        m.box([s*.449,-.369,.036],[.038,.048,.051],METAL)
        m.rod([s*.449,-.369,.06],[s*.449,-.369,.063],.006,LIGHT)
        m.box([s*.441,0,.022],[.13,.134,.008],METAL)
        for y in [.35,-.36]:
            m.box([s*.45,y,.011],[.097,.024,.022],DARK)
            m.rod([s*.45,y,.02],[s*.45,y,.026],.007,LIGHT)
        m.tube([[s*.45,-.045,.019],[s*.45,-.13,.04],[s*.49,-.21,.042],[s*.54,-.38,.032],[s*.565,-.45,.025],[s*.585,-.38,-.17],[s*.5,-.3,-.38]],.0045,DARK)
        m.tube([[s*.46,.02,.017],[s*.56,.13,.05],[s*.49,.23,.065],[s*.61,.21,.031],[s*.638,.20,.012],[s*.63,.18,-.19],[s*.5,.3,-.43]],.0045,DARK)
        m.tube([[s*.46,0,.02],[s*.44,-.08,.04],[s*.5,-.27,.045],[s*.59,-.38,.01],[s*.654,-.46,-.018],[s*.56,-.44,-.28],[s*.51,-.3,-.46]],.012,DARK)
    for y in (.349,-.36):
        m.box([0,y,.012],[.897,.024,.024],DARK)
        for x in (-.4,-.13,.08,.4):
            m.rod([x,y,.02],[x,y,.094],.006,DARK)
            m.box([x,y,.024],[.025,.038,.008],DARK)
    m.rod([-.675,-.376,.046],[.675,-.376,.046],.013,DARK)
    m.box([0,-.378,.05],[.046,.033,.031],METAL)
    return m.mesh()

@lru_cache(None)
def woodgrain():
    rng=np.random.default_rng(823)
    a=np.empty((800,1200),np.float32)
    for y in range(0,800,40):
        for x in range(-rng.integers(0,340),1200,340):
            a[y:y+40,max(0,x):x+340]=rng.normal(0,16)
    for _ in range(17):
        x,y=rng.integers(0,1200),rng.integers(0,800)
        cv2.ellipse(a,(int(x),int(y)),(15,3),0.,0.,360.,-27.,-1)
    a=cv2.GaussianBlur(a,(5,5),1.)
    for w,h,amp in [(1200,800,3.5),(15,620,4),(18,202,5),(8,100,4),(25,19,3)]:
        a+=cv2.resize(rng.normal(0,amp,(h,w)).astype('f'),(1200,800),interpolation=cv2.INTER_CUBIC)
    return np.clip(a[:,:,None]+[140,162,180],0,255).astype(np.uint8)

def surround(im):
    # Keep only the stationary curtains and the floor outside the bench.
    background=im.copy()
    y,x=np.indices((480,640))
    for edge in [x,639-x]:
        band=(y>166)&(y<478)&(edge<182)
        t=np.clip((y-165)/30,0,1)*np.clip((472-y)/60,0,1)
        wall=np.clip((edge-81+.17*(y-230)+5*np.sin(.038*y)+3*np.cos(.12*y)+2*np.cos(.057*y))*.26,0,1)
        fill=np.array([15,10,2])+(wall*(1-.0025*(y-210)))[:,:,None]*[249,219,90]
        background[band]=(im*(1-t[:,:,None])+fill*t[:,:,None])[band].clip(0,255)
    cv2.line(background,(81,306),(52,448),(80,42,14),3,cv2.LINE_AA)
    cv2.line(background,(80,305),(124,233),(16,7,4),2,cv2.LINE_AA)
    return cv2.resize(background,(1280,960))

class Renderer:
    def __init__(self,first):
        light=np.r_[[.715,.156,1.07],np.diag([1.,-1.,-1.]).ravel(),734.,1090.,510.,0.]
        self.cams=[np.r_[cameraInfo(c,2),light].astype('f') for c in (CAM,Camera(True))]
        y,x=np.indices((960,1280))
        # Dark drapery, with indirect light below the worktop
        z=.016*x-.0009*y+.000002*(x-640)*y
        shade=23+11*np.sin(z)**4+3*np.cos(z*2.47)+3*np.sin(z*5.19)+17*y/960
        shade+=np.clip((y-540)*.23,0,54)
        background=np.clip(shade[:,:,None]*[1.57,1.08,.39],0,255).astype('uint8')
        self.bg=[surround(first),background]
    def frames(self,scene):
        geometry=scene
        for bg,cam in zip(self.bg,self.cams):
            im=bg.copy()
            raster.draw(1280,960,len(geometry),geometry,cam,im,woodgrain())
            im=cv2.resize(im,(640,480),interpolation=cv2.INTER_AREA)
            im=cv2.GaussianBlur(im,(5,5),.83)
            glow=cv2.GaussianBlur(cv2.subtract(im,(175,175,175,0)),(15,15),3.6)
            im=cv2.addWeighted(im,1.,glow,.15,0.)
            yield cv2.LUT(im,tone())

@lru_cache(None)
def tone():
    # Cool white balance of the recorded view
    u=np.arange(256)
    return np.array([np.interp(u,[0,28,180,255],k) for k in [[3,30,196,255],[0,28,185,255],[0,15,182,255]]],dtype='uint8').T.reshape(256,1,3).copy()
