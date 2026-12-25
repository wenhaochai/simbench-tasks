import ctypes as ct
from pathlib import Path
import cv2
import numpy as np
from model import Geometry,robot,materials,normalize,BLACK,DARK,STEEL,COAT
from scene import Camera,camera

lib=ct.CDLL(str(Path(__file__).with_name('raster.so').absolute()))
lib.render.restype=None

def other_view():
    pos=np.array([308,1290,559])
    forward=normalize(np.array([-29,419,88])-pos)
    right=normalize(np.cross(forward,[0,0,1]));down=np.cross(forward,right)
    return Camera(566,320,261,pos,np.array([right,down,forward]).T)


def tabletop(first,mask):
    y,x=np.indices(mask.shape,dtype='f')
    hidden=(cv2.dilate(mask,np.ones((15,15),'uint8'))>0)|(((x<137)|(x>506)|(x>468)&(y>275))&(y>184))|((x<290)&(y>380))|(y>455)|((y<15)&(x>427)&(x<524))
    # Interpolate the low frequency illumination over occluded parts of the table
    a=(~hidden).astype('f')
    image=first.astype('f')
    def blur(im,r):return cv2.GaussianBlur(im,(0,0),r)
    small=cv2.resize(image*a[:,:,None],(80,60),interpolation=cv2.INTER_AREA)
    weight=cv2.resize(a,(80,60),interpolation=cv2.INTER_AREA)
    avg=blur(small,9)/(blur(weight,9)[:,:,None]+1e-5)
    for r in [6,3,1.6]:
        w=blur(weight,r)[:,:,None];avg=(blur(small,r)+avg*.18)/(.18+w)
    avg=cv2.resize(avg,(640,480),interpolation=cv2.INTER_CUBIC)
    # Table joint and front extrusion
    seam=(x-313-y*.055)
    avg-=np.exp(-seam**2/1.4)[:,:,None]*45
    w=blur(cv2.erode(a,np.ones((11,11),np.uint8)),5)[:,:,None]*a[:,:,None]
    bg=image*w+avg*(1-w)
    bg[y>451]=avg[y>451]
    # soften the edge of the specular patch at the old hem
    bg=bg*.75+blur(bg,2)*.25
    return np.clip(bg,0,255).astype('uint8')


def clean_texture(first,mask):
    # Extend the RGB at the hem to support bilinear filtering right up to it.
    a=first.copy();valid=mask.copy()
    for _ in range(9):
        dist=cv2.dilate(valid,np.ones((3,3),'uint8'));select=(dist>valid)
        blur=cv2.blur(a.astype('f')*(valid[:,:,None]>0),(3,3))
        counts=cv2.blur((valid>0).astype('f'),(3,3))
        a[select]=np.clip(blur[select]/counts[select,None],0,255).astype('uint8');valid=dist
    detail=a.astype('f')-cv2.GaussianBlur(a,(0,0),1.35)
    return np.clip(a+.67*detail,0,255).astype('uint8')


def table_mesh():
    g=Geometry()
    g.box([-7,14,12],[1880,28,26],BLACK,2)
    for y in [4,19]:g.box([-7,y,26],[1880,5,3],DARK,1)
    for x in range(-800,840,50):
        g.cyl([x,-.5,21],[0,0,1],2.7,1.5,STEEL,8)
    g.box([0,-7,10],[1880,14,19],COAT,2)
    g.wire(np.array([[-107-31*np.cos(z),10+46*np.sin(z),14+43*np.sin(z)] for z in np.linspace(-.1,3.35,23)]),3.3)
    return g.mesh()

def subdivide(p):
    # Piecewise cubic cardinal splines through the simulated material samples.
    for _ in range(2):
        a=np.empty((p.shape[0]*2-1,p.shape[1],p.shape[2]),'f')
        a[::2]=p
        tangent=np.gradient(p,axis=0)
        a[1::2]=(p[1:]+p[:-1])*.5+(tangent[:-1]-tangent[1:])*.125
        p=np.swapaxes(a,0,1)
    return p

def shell(g,cloth,uv):
    p=subdivide(cloth)
    dy,dx=np.gradient(p,axis=(0,1))
    n=normalize(np.cross(dx,dy))
    # The rendered terry pile has a small thickness on both sides.
    half=2.28
    g.sheet(p+n*half,n,1,tex=uv)
    g.sheet(p-n*half,-n,1,tex=uv)
    def perimeter(a):return np.concatenate([a[0,:-1],a[:-1,-1],a[-1,:0:-1],a[:0:-1,0]])
    edge=perimeter(p);nu=perimeter(n);t=perimeter(uv)
    outward=normalize(np.cross(np.roll(edge,-1,axis=0)-np.roll(edge,1,axis=0),nu))
    g.sheet(np.stack([edge+nu*half,edge+outward*.35,edge-nu*half]),
            normalize(np.stack([nu+.55*outward,outward,-nu+.55*outward])),1,True,t)

class Render:
    def __init__(self,arms,boxes,p0,first,mask,full=False):
        self.arms=arms;self.boxes=boxes
        self.uv=subdivide(camera.project(p0))
        self.table=table_mesh()
        if full:
            self.tex=clean_texture(first,mask)
            self.bg=tabletop(first,mask)
    def mesh(self,j,cloth):
        g=Geometry()
        shell(g,cloth,self.uv)
        robot(g,self.arms,self.boxes,j)
        g.add(*self.table)
        return g.mesh()
    def background(self,cam,ss):
        if cam is camera:return cv2.resize(self.bg,(int(640*ss),int(480*ss)))
        y,x=np.indices((int(480*ss),int(640*ss)),dtype='f');uv=np.stack([x,y],-1)/ss
        p=cam.plane(uv,0);sample=camera.project(p).astype('f')
        bg=cv2.remap(self.bg,sample,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype('f')
        # view dependent reflections fade when seen from the opposite side
        fade=np.clip(np.minimum(439-sample[:,:,1],sample[:,:,1])/90,0,1)
        base=np.array([181,181,175])
        bg=base+(bg-base)*(.49*fade[:,:,None])
        bg+=np.exp(-((p[:,:,0]+360)**2+(p[:,:,1]-240)**2)/17000)[:,:,None]*50
        bg+=np.exp(-((p[:,:,0]-300)**2+(p[:,:,1]-660)**2)/22000)[:,:,None]*61
        bg-=np.exp(-((p[:,:,0]+p[:,:,1]*.058)/1.65)**2)[:,:,None]*(51*np.clip((p[:,:,1]+940)/950,.0,1))[:,:,None]
        bg+=np.exp(-((p[:,:,0]+490)**2+(p[:,:,1]+470)**2)/280000)[:,:,None]*36
        bg-=np.clip((-p[:,:,1]-280)/1700,0,1)[:,:,None]*39
        bg-=np.minimum(34,((p[:,:,0]-100)**2+(p[:,:,1]-430)**2)*.000038)[:,:,None]
        return np.clip(bg,0,255).astype('uint8')
    def raster(self,mesh,cam=camera,base=None,ss=1):
        c=np.array([*cam.pos,*cam.R.T.ravel(),cam.f*ss,*(cam.c*ss+(ss-1)*.5)],'f')
        v,t=mesh;h=int(480*ss);w=int(640*ss)
        ids=np.empty((h,w),'uint8');rgb=None;tex=None
        if base is not None:rgb=base.copy();tex=self.tex
        def pt(a):return a.ctypes.data_as(ct.c_void_p) if a is not None else None
        lib.render(w,h,pt(c),pt(v),len(v),pt(t),len(t),pt(materials),pt(ids),pt(rgb),pt(tex))
        if base is None:return ids
        if ss>1:rgb=cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA)
        return ids,rgb
