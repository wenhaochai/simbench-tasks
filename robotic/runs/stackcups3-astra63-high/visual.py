from physics import params,zero,mount
from camera import Camera
from pathlib import Path
from scipy.interpolate import CubicSpline
import numpy as np
import cv2, ctypes as ct

_engine=ct.CDLL(str(Path(__file__).with_name('render.so')))
_engine.render.restype = None
ptr=lambda x:ct.c_void_p(x.ctypes.data) if x is not None else None

def scene_states(data,cups,hands):
    t=data['t']
    tj=np.linspace(t[0],t[-1],len(hands))
    q=CubicSpline(t,data['joints']+zero)(tj) if len(t)>1 else data['joints']+zero
    # Piper modified DH. The 285 mm upper arm runs from the shoulder to
    # the elbow. The hand measurement defines the distal wrist center.
    radial=np.c_[np.cos(q[:,0]),np.sin(q[:,0]),np.zeros(len(q))]
    shoulder_axis=np.c_[-np.sin(q[:,0]),np.cos(q[:,0]),np.zeros(len(q))]
    theta=q[:,1]-np.radians(172.22)
    elbow=radial*(285.03*np.cos(theta))[:,None];elbow[:,2]=123-285.03*np.sin(theta)
    wrist=hands[:,:3]-hands[:,9:12]*91
    wrist_axis=hands[:,6:9]*np.cos(q[:,5:])+hands[:,3:6]*np.sin(q[:,5:])
    constants=[params[key] for key in ('x','y','tip','height','rim','top','com')]+[mount,params['half'],params['inset']]
    return np.ascontiguousarray(np.c_[cups.reshape(len(tj),36),hands[:,:12],elbow,wrist,shoulder_axis,wrist_axis,hands[:,12],np.tile(constants,(len(tj),1))])

class Renderer:
    def __init__(self,first=None,mask=None,novel=False):
        self.cam=Camera(novel);self.novel=novel
        self.view=np.r_[self.cam.eye,self.cam.R.ravel(),self.cam.K]
        if first is not None:self.background=make_background(first,mask,self.cam,novel)
    def raster(self,state,draw=False,ss=1):
        size=(480*ss,640*ss)
        ids=np.zeros(size,np.uint8);depth=np.zeros(size,np.float32)
        rgb=None if not draw else np.empty(size+(3,),np.uint8)
        _engine.render(ptr(state),ptr(self.view),ss,ptr(ids),ptr(rgb),ptr(depth),int(self.novel),1 if state.ndim==1 else len(state))
        return ids,rgb,depth
    def render(self,state,ss=2,exposure=None):
        bg=self.background.copy()
        add_shadows(bg,state if state.ndim==1 else state[len(state)//2],self.cam,self.novel)
        if ss>1:bg=cv2.resize(bg,(640*ss,480*ss))
        total=None
        for pose in ([state] if exposure is None else exposure):
            _,rgb,z=self.raster(pose,True,ss)
            cv2.copyTo(bg,(z==0).astype(np.uint8),rgb)
            if ss>1:rgb=cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA)
            if exposure is None:total=rgb
            elif total is None:total=rgb.astype('uint16')
            else:total+=rgb
        if exposure is not None:total=cv2.convertScaleAbs(total,alpha=1./len(exposure))
        return cv2.GaussianBlur(total,(5,5),.49 if self.novel else .56)

def make_background(first,mask,cam,novel):
    yy,xx=np.indices((480,640))
    # Sample a clear patch of the mat, independent of cup placement.
    area=mask[54:275,27:530]
    space=cv2.distanceTransform((np.pad(area==0,1)).astype('uint8'),cv2.DIST_C,3)
    _,r,_,(x,y)=cv2.minMaxLoc(space)
    r=max(2,int(r)-13)
    texture=first[y+53-r:y+53+r,x+26-r:x+26+r]
    if not novel:
        fill=cv2.remap(texture,xx.astype('f'),yy.astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        alpha=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(39,39)))
        alpha=cv2.GaussianBlur(alpha,(29,29),6).astype('f')/255
        alpha[yy>=300]=mask[yy>=300]/255
        out=(first*(1-alpha[:,:,None])+fill*alpha[:,:,None]).astype(np.uint8)
        return out
    xy=cam.backproject(np.stack((xx,yy),-1),params['table'])
    x,y=xy[:,:,0],xy[:,:,1]
    cloth=cv2.remap(texture,(y*1.1).astype('f'),(x*1.1).astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    cloth=cloth.astype('f')
    u=x-.02*y;v=y+.025*x
    tape=(abs(u-476)<82)&(abs(v-6)<129)&((abs(u-476)>64)|(abs(v-6)>110))
    cloth[tape]=cloth[tape]*.34+[4,-3,-9]
    # Reproject the black tape and floor in the oblique view. The mat
    # ends on a tiled surface as seen at the right of the input image.
    edge=np.minimum.reduce([x+390,775-x,275-y,y+445])
    grout=np.minimum(np.abs((x+125)%185-92.5),np.abs((y+5)%185-92.5))
    tone=np.sin(np.floor((x+125)/185)*5.41+np.floor((y+5)/185)*3.53)
    tiles=np.array([146,152,158])+tone[:,:,None]*4
    tiles-=58*np.clip((3.3-grout)*.43,0,1)[:,:,None]
    tiles-=55*np.exp(-abs(edge)/7)[:,:,None]
    mat=np.where((edge<0)[:,:,None],tiles,cloth)
    d=((x-210)/1290)**2+((y-120)/1045)**2
    mat*= (.58+.49*np.exp(-d))[:,:,None]
    # A softly lit skirting board well behind the work area.
    far=np.clip((-x-y-1030)/4,0,1)
    h=np.maximum(0.,-x-y-1030)
    wall=np.array([110,111,111])+12*np.exp(-((h-440)/510)**2)[:,:,None]
    wall-=37*np.exp(-h/120)[:,:,None]+23*np.exp(-((h-335)/13)**2)[:,:,None]
    mat=mat*(1-far[:,:,None])+wall*far[:,:,None]
    soft=cv2.GaussianBlur(mat,(15,15),2.5)
    mix=np.clip((325-yy)/166,0,1)[:,:,None]
    return (soft*mix+mat*(1-mix)).astype('uint8')

def add_shadows(bg,state,cam,novel):
    scale=1. if novel else .55
    blobs=[]
    for i in range(3):
        p=state[i*12:i*12+3];b=p-state[i*12+9:i*12+12]*params['com']
        blobs.append((p,50,.21*scale))
        blobs.append((b,35,.25*scale))
        blobs.append((b,44,.38*scale))
    blobs.extend([(state[36:39],103,.24),(state[51:54],128,.22),(np.zeros(3),97,.25*scale)])
    for p,r,strength in blobs:
        contact=r==44
        h=max(0,p[2]-params['table']);r+=h*.18
        p=np.r_[p[:2]-h*np.array([.18,.18]),params['table']]
        center,ax,ay=cam.project(p+np.array([[0,0,0],[r,0,0],[0,r,0]]))
        M=np.stack((ax-center,ay-center),axis=1)
        D=np.linalg.inv(M);ext=2.7*np.linalg.norm(M,axis=1)
        x0,y0=np.maximum(0,(center-ext).astype(int));x1,y1=np.minimum([640,480],(center+ext).astype(int))
        if x1<=x0 or y1<=y0:continue
        x=np.arange(x0,x1,dtype='f')-float(center[0]);y=np.arange(y0,y1,dtype='f')[:,None]-float(center[1])
        d=(x*float(D[0,0])+y*float(D[0,1]))**2+(x*float(D[1,0])+y*float(D[1,1]))**2
        if contact:
            a=1-np.exp(-np.maximum(0,d-1)*4.8)*float(strength/(1+(h/10)**1.8))
        else:
            a=1-np.exp(-.5*d)*float(strength/(1+(h/r)**1.8))
        bg[y0:y1,x0:x1]=(bg[y0:y1,x0:x1]*a[:,:,None]+.5).astype('uint8')
