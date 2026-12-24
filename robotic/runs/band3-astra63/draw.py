"""Depth-tested masks and software rendering in a fixed and an oblique camera."""
from pathlib import Path
import ctypes as C
import numpy as np
import cv2
from scene import K, view, project
from scipy.ndimage import gaussian_filter1d
from meshes import Mesh,deck,arm,fabric,unit,Z

WIDTH,HEIGHT=640,480
lib=C.CDLL(str(Path(__file__).resolve().with_name('raster.so')))
fp=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
u8=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
lib.raster.argtypes=[C.c_int,C.c_int,fp,C.c_int,fp,C.c_int,ip,fp,u8,u8,u8,C.c_int]
lib.raster.restype=None


def camera(novel,scale):
    if novel:
        eye=np.array([-360.,-571.,431.]);target=np.array([203.,-7.,92.])
        f=unit(target-eye);u=unit(np.cross(f,Z));v=np.cross(f,u)
        a=np.r_[eye,u,v,f,795.,312.,237.,0.,0.]
    else:
        a=np.r_[K[:3],view.ravel(),K[6:]]
    a[12:15]*=scale
    a[13:15]+=(scale-1.)*.5
    return a.astype(np.float32)


def clean_background(folder):
    # Use only static material from this input photo as camera-view albedo.
    raw=cv2.imread(str(Path(folder)/'first.png'))
    mask=cv2.imread(str(Path(folder)/'mask_band.png'),0)
    b,g,r=cv2.split(raw.astype(np.int16))
    purple=((b-r>36)&(b-g>24)&(b>90)).astype('uint8')*255
    for c in cv2.findContours(cv2.morphologyEx(purple,cv2.MORPH_CLOSE,np.ones((11,11),np.uint8)),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c)>200:cv2.drawContours(purple,[cv2.convexHull(c)],0,255,-1)
    # Fill in the black board, including the displaced shadows of the loop.
    # Mask out the original fasteners too and draw the symmetric hole pattern.
    ink=cv2.bitwise_or(mask,purple)
    for x,y in [(192,224),(213,224),(235,224),(256,224),(412,227),(434,227),(455,227),(476,228),
                (306,10),(327,11),(348,11),(368,11)]:
        cv2.circle(ink,(x,y),6,255,-1)
    area=cv2.dilate(ink,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31)))
    smooth=cv2.medianBlur(raw,9)
    keep=(area==0)&(smooth[:,:,2]<100)&(smooth[:,:,1]<140)
    # Reconstruct low frequencies by local normalized convolution, separately
    # on the two halves of the deck to preserve the joint between them.
    y,x=np.indices(mask.shape)
    div=y<239+.013*(x-320)
    alpha=cv2.GaussianBlur(area,(0,0),4).astype(np.float32)/255.
    alpha[(g-r>50)&(g-b>40)]=0
    im=raw.astype(np.float32)
    for part in [div,~div]:
        good=(keep&part).astype(np.float32)
        buf=np.dstack([smooth*good[:,:,None],good])
        tiny=cv2.resize(buf,(80,60),interpolation=cv2.INTER_AREA)
        fil=cv2.GaussianBlur(tiny,(0,0),3.1)
        fil=cv2.resize(fil,(640,480),interpolation=cv2.INTER_CUBIC)
        mat=fil[:,:,:3]/np.maximum(fil[:,:,3:],.001)
        mat=np.clip(mat,[25,23,12],[108,92,68])
        a=(alpha*part)[:,:,None]
        im=im*(1-a)+a*mat
    im=np.clip(im,0,255).astype(np.uint8)
    cv2.line(im,(337,0),(332,415),(21,21,16),1,16)
    cv2.line(im,(122,237),(543,242),(41,41,28),1,16)
    for xc,yc in [(337,11),(224,224),(444,227)]:
        step=21 if yc<20 else 21.5
        cv2.rectangle(im,(xc-42,yc-14),(xc+42,yc+14),(49,47,30),1,16)
        for i in range(4):
            x1=int(round(xc+(i-1.5)*step));y1=yc+int(i==3)
            cv2.circle(im,(x1,y1),5,(26,24,19),-1,16)
            cv2.circle(im,(x1,y1),3,(222,211,192),-1,16)
            cv2.circle(im,(x1+1,y1+1),1,(99,117,99),-1,16)
            cv2.circle(im,(x1-1,y1-2),1,(255,255,243),-1,16)
    return cv2.cvtColor(im,cv2.COLOR_BGR2RGB)


def fabric_profile(mask,edges):
    """Estimate variations of surface loft once, in material coordinates."""
    uv=project(edges);x=uv.mean(1)
    t=unit(np.roll(x,-1,axis=0)-np.roll(x,1,axis=0))
    n=t[:,::-1]*[1,-1]
    # Apparent breadth includes the perspective offset of the two edges.
    foreshortening=np.abs(np.sum((uv[:,1]-uv[:,0])*n,axis=1))
    q=(x[:,None]+n[:,None]*np.arange(-14.,14.1,.4)[None,:,None]).astype(np.float32)
    px=cv2.remap(mask,q,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    wide=(px.astype(float).sum(1)*(.4/255)-foreshortening)/1.49
    thick=gaussian_filter1d(wide.clip(2.3,10.5),.58,mode='wrap')
    return np.interp(np.arange(len(x)*2)*.5,np.arange(len(x)),.40*(thick-3.35),period=len(x))


class Display:
    def __init__(self,folder,cfg,color=True,scale=2):
        self.color=color;self.cfg=cfg;self.ss=scale
        self.w=WIDTH*scale;self.h=HEIGHT*scale
        self.depth=np.empty((self.h,self.w),np.float32);self.obj=np.empty_like(self.depth,dtype='uint8')
        self.rgb=np.empty((self.h,self.w,3),np.uint8);self.dark=np.empty_like(self.obj)
        self.cameras=[camera(j,scale) for j in (0,1)]
        self.table=deck(cfg)
        self.profile=None
        self.mask=cv2.imread(str(Path(folder)/'mask_band.png'),0)
        if color:
            self.bg=cv2.resize(clean_background(folder),(self.w,self.h),interpolation=cv2.INTER_CUBIC)
            sky=np.linspace([184,191,193],[218,203,171],self.h)
            self.sky=sky[:,None].astype(np.uint8)

    def geometry(self,points,row):
        m=Mesh();m.append(*self.table)
        arm(m,row,self.cfg)
        if self.profile is None:
            self.profile=fabric_profile(self.mask,points)
        fabric(m,points,thickness=self.cfg.get('thickness',3.25),selvedge=self.cfg.get('welt',1.72),
               profile=self.profile*self.cfg.get('pile',1.))
        self.v,self.f=m.finish()

    def draw(self,novel=False):
        d,ids,rgb,dark=self.depth,self.obj,self.rgb,self.dark
        d.fill(0);ids.fill(0)
        if self.color:
            dark.fill(0);rgb[:]=self.sky if novel else 0
        lib.raster(self.w,self.h,self.cameras[novel],len(self.v),self.v,len(self.f),self.f,d,ids,rgb,dark,self.color)
        mask=None
        if not novel:
            band=cv2.compare(ids,1,cv2.CMP_EQ)
            mask=cv2.resize(band,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)>=96
        if not self.color:return mask,None
        if not novel:
            static=cv2.bitwise_or(cv2.compare(ids,5,cv2.CMP_GE),cv2.compare(ids,0,cv2.CMP_EQ))
            cv2.copyTo(self.bg,static,rgb)
        soft=cv2.GaussianBlur(dark,(0,0),self.ss*1.42)
        image=cv2.multiply(rgb,cv2.cvtColor(255-soft,cv2.COLOR_GRAY2RGB),scale=1./255)
        if self.ss!=1:image=cv2.resize(image,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)
        image=cv2.GaussianBlur(image,(5,5),.42 if novel else .72)
        return mask,image


def writer(where):
    import imageio_ffmpeg
    w=imageio_ffmpeg.write_frames(str(where),(WIDTH,HEIGHT),fps=10,quality=8,codec='libx264',
                    pix_fmt_in='rgb24',pix_fmt_out='yuv420p',output_params=['-threads','1','-preset','fast'])
    w.send(None)
    return w


def output(folder,out,pos,arm_states,cfg,render):
    display=Display(folder,cfg,render)
    masks=np.empty((len(pos),HEIGHT,WIDTH),bool)
    if render:
        cam=writer(out/'camera.mp4');nov=writer(out/'novel.mp4')
    try:
        for i,(p,a) in enumerate(zip(pos,arm_states)):
            display.geometry(p,a)
            masks[i],rgb=display.draw(False)
            if render:
                cam.send(rgb)
                _,side=display.draw(True)
                nov.send(side)
    finally:
        if render:
            cam.close();nov.close()
    return masks
