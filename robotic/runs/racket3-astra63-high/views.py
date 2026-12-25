import os,ctypes,numpy as np,cv2
from geometry import Mesh,ball,racket,robot
from model import unit,project,CAM,W,F,C,D
from cloth import pattern,plate
from props import scenery

lib=ctypes.CDLL(os.path.join(os.path.dirname(__file__),'paint.so'))
ptr=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');indices=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');pic=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
lib.paint.argtypes=[ptr]+[ctypes.c_int]*4+[ptr,indices,pic,pic,ctypes.c_int];lib.paint.restype=None

def camera(scale=1,novel=False):
    if not novel:return np.r_[CAM,W.T.ravel(),F*scale,(C+.5)*scale,D[0]].astype('f')
    eye=np.array([390.,46.,525.]);z=unit([-54,557,82]-eye);x=unit(np.cross(z,[0,0,1]));y=np.cross(z,x)
    return np.r_[eye,x,y,z,scale*800.,scale*320.,scale*240.,0].astype('f')

def draw(cam,surfaces,background=None,scale=1):
    v,f=surfaces;w,h=640*scale,480*scale
    ids=np.zeros((h,w),'uint8');a=np.zeros(1,'uint8') if background is None else background.copy()
    lib.paint(cam,w,h,len(v),len(f),v,f,ids,a,int(background is not None));return ids,a

def scene(res,hands,i,detail):
    obj=Mesh();obj.put(ball(),res[i,:3]);obj.put(racket(detail),res[i,3:6],res[i,6:15].reshape(3,3).T);robot(obj,hands,i,detail)
    return obj

def novel_bg(scale):
    cam=camera(scale,True);y,x=np.indices((480,640));ang=np.stack([(x-320)*scale/cam[12],(y-240)*scale/cam[12],np.ones_like(x)],-1)
    ray=ang@cam[3:12].reshape(3,3);p=cam[:3]-ray*(cam[2]/ray[...,2:]);X,Y,Z=p.transpose(2,0,1)
    # Draped cloth, with the pattern continuing down the near faces
    dx=209-X;dy=Y-375
    height=np.minimum(dy*cam[2]/np.maximum(Y-cam[1],.01),dx*cam[2]/np.maximum(cam[0]-X,.01))
    side=(height<0)
    q=cam[:3]+ray*((height[...,None]-cam[2])/ray[...,2:])
    xx,yy,_=q.transpose(2,0,1)
    X=np.where(side,np.maximum(xx,xx-height*(abs(xx-209)<.1)),X)
    Y=np.where(side,np.minimum(yy,yy+height*(abs(yy-375)<.1)),Y)
    rgb=pattern(X,Y)[:,:,::-1]
    rgb*=np.where(side,.62+.14*np.sin(X*.037+Y*.04),1.)[...,None]
    edge=np.minimum(237-np.abs(xx+28),254-np.abs(yy-629))
    top=(X>=-265)&(X<=209)&(Y>=375)&(Y<=883)
    a=top|(side&(edge>-.01)&(height>-59))
    glow=(1-((x-275)/490)**2-((y-130)/490)**2)*.64
    bg=np.array([25,21,26])+glow[...,None]*[71,64,62]
    # Supports under the cloth, visible behind the near edge
    for cx,cy in [(-224,416),(168,416),(-224,842),(168,842)]:
        t=(cy-cam[1])/np.maximum(.01,ray[...,1])
        loc=cam[:3]+t[...,None]*ray
        leg=(abs(loc[...,0]-cx)<19)&(loc[...,2]<-36)
        leg_color=np.where(loc[...,0:1]>cx+7,39,25)+np.array([5,1,0])
        bg=np.where(leg[...,None],leg_color,bg)
    bg=np.where(a[...,None],rgb,bg)
    return cv2.resize(bg.clip(0,255).astype('uint8'),(640*scale,480*scale))

class Render:
    def __init__(self, im, mask, init, scale=2):
        self.scale = scale
        self.props = scenery(im)
        table = plate(im, mask, init)[:, :, ::-1]
        self.bg = cv2.resize(table, (640*scale, 480*scale))
        self.novel = novel_bg(scale)
        y, x = np.indices((480,640))
        self.falloff = (1.008 - .058*((x-320)/320)**2 - .022*((y-170)/320)**2)[...,None]

    def make(self, res, hands, i, exposure=False):
        s = self.scale
        def picture(objects, novel=False):
            base = self.novel if novel else self.bg
            ids, rgb = draw(camera(s, novel), objects.result(), base, s)
            # Diffuse the shadows on the photographic/procedural backdrop
            # without blurring that texture or crossing foreground edges.
            vis = (ids==0).astype('f')
            attenuation = ((rgb[:,:,1].astype('f')+2)/(base[:,:,1].astype('f')+2))*vis
            width = 2.5*s
            blurred = cv2.GaussianBlur(attenuation,(0,0),width)
            weight = cv2.GaussianBlur(vis,(0,0),width)
            soft = (blurred+.001)/(weight+.001)
            delta = (soft*vis-attenuation)*.74
            rgb = np.clip(rgb + base*delta[...,None],0,255).astype('uint8')
            return cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA)

        obj = scene(res, hands, i, True)
        rgb = picture(obj)
        # Sample the short shutter interval within this same simulation.
        if exposure and i > 0 and i+1 < len(res):
            rgb = rgb.astype('f')
            for j in (i-1,i+1):
                rgb += picture(scene(res, hands, j, True))
            rgb *= 1./3
        # The recorded camera has some highlight diffusion and light falloff.
        rgb = cv2.GaussianBlur(rgb.astype('f'),(5,5),.65)
        haze = cv2.GaussianBlur((rgb-192).clip(0), (31,31), 7)
        rgb = rgb*self.falloff + .18*haze + [2., .6, .75]
        yield rgb.clip(0,255).astype('uint8')[:,:,::-1]

        obj.put(self.props, (0,0,0))
        yield cv2.GaussianBlur(picture(obj, True),(5,5),.54)[:,:,::-1]
