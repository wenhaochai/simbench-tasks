"""Visibility and video rendering, with a common z-buffered mesh scene."""
import ctypes as ct
from pathlib import Path
import cv2
import numpy as np
from scene import Camera, CAM, KIN, arm
from geometry import Geometry, MATERIALS, poses

W,H=640,480
novel = Camera(angles=(-27,-45,0), f=730., center=(320.,240.),k=0.)
novel.eye = [240.,-25.,78.] - 805*novel.rot[:,1]

render = ct.CDLL(str(Path(__file__).with_name('raster.so').resolve())).renderScene
fp = np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
ip = np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
bp = np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
render.argtypes = [fp,ct.c_int,ct.c_int,fp,ct.c_int,fp,ip,ct.c_int,ip,fp,bp,bp,ct.c_int]
render.restype = None


def draw(geom, transforms, cam, scale=1, mode=0):
    intrinsics = np.r_[cam.eye, cam.rot.T.ravel(), cam.f*scale, (cam.center+.5)*scale-.5, cam.k].astype('f')
    rgb = np.zeros((H*scale,W*scale,3), np.uint8) if mode else np.empty(1,np.uint8)
    ids = np.zeros((H*scale,W*scale), np.uint8)
    render(intrinsics,W*scale,H*scale,transforms,len(geom.verts),geom.verts,geom.parts,
           len(geom.faces),geom.faces,MATERIALS,rgb,ids,mode)
    return rgb,ids


# Positions of the small printed ring marks on the table (mm).
MARKS = np.array([
    [488,86],[303,80],[417,30],[445,28],[346,30],[379,29],[287,30],[315,32],
    [254,23],[232,21],[415,-2],[446,-1],[208,17],[350,-1],[384,-1],[286,-1],
    [315,0],[260,-5],[448,-24],[415,-25],[213,-10],[235,-9],[386,-29],[289,-28],
    [317,-30],[352,-32],[452,-49],[263,-36],[415,-51],[240,-39],[213,-42],
    [382,-59],[323,-60],[354,-62],[451,-73],[294,-62],[267,-65],[416,-79],
    [242,-66],[386,-83],[216,-71],[355,-87],[297,-86],[327,-88],[244,-89],
    [267,-89],[220,-90]],float)


def board(cam):
    """Laminate with a warm reflected gradient, perpendicular wall, and marker rings."""
    alt = cam is novel
    y,x=np.mgrid[:H,:W].astype(np.float32)
    s,t=x/W,y/H
    if not alt:
        line = 310.-.027*x
        table = np.stack([106+12*s,114+12*s,124+7*s],2)
        table += ((y-300)/160.)[:,:,None]*np.array([-3,4,12],np.float32)
        table += (7*np.exp(-((s-.45)*3.6)**2) - 26*np.exp(-((s-1.14)*6)**2-((t-.67)*6)**2)+5*s)[:,:,None]
        table += np.maximum(0.,s-.5)[:,:,None]*[-4,2,9]
        table -= (6*np.exp(-((t-.71)*7)**2-((s-.60)*3)**2))[:,:,None]*[.4,.4,1.1]
        table -= (7*np.exp(-((t-1.)*5)**2-((s-.20)*4.5)**2))[:,:,None]*[1.,.14,.1]
        table += (5*np.exp(-((s-.05)*6)**2-((t-.69)*8)**2))[:,:,None]
        # Grey backdrop with falloff from the two side walls.
        wall = np.stack([153+10*s-14*t,146+7*s-9*t,150-3*s-11*t],axis=-1)
        wall += (5*np.exp(-((s-.55)*4)**2-((t-.34)*6)**2) - 24*np.exp(-((s-1.1)*5)**2-((t-.55)*3)**2) - 18*np.exp(-(s*50)**2))[:,:,None]
        wall -= (7*np.exp(-((s-.58)*3.7)**2-((t-.39)*3)**2))[:,:,None]*[0.,-.25,1.]
        line+=14*np.exp(-x/30)
        f=(.5+.5*np.tanh((y-line)/6.))[:,:,None]
        bg=wall*(1-f)+table*f
        bg-=np.exp(-x/4-((y-322)/4)**2)[:,:,None]*45
    else:
        xyz=cam.plane(np.stack([x,y],2))
        u,v=xyz[:,:,0],xyz[:,:,1]
        tablecolor=np.array([137.,155.,171.])
        f=np.clip((359-v)/9.,0.,1.)
        wall=np.array([174.,169.,163.])+np.minimum(1.,(v-350)/280)[:,:,None]*5
        bg=tablecolor*f[:,:,None]+wall*(1-f[:,:,None])
        bg+=(9.-23*((s-.65)**2+(t-.5)**2)-6*np.exp(-((v-350)/47)**2))[:,:,None]
        bg+=1.25*np.cos(.021*u+.005*v)[:,:,None]
    rng=np.random.default_rng(390)
    noise = cv2.resize(rng.standard_normal((H//12,W//12)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC)*.86
    noise += rng.standard_normal((H,W)).astype(np.float32)*.55
    bg = np.clip(bg+noise[:,:,None],0,255).astype(np.uint8)
    angle=np.arange(28)*np.pi/14
    circle=np.stack([np.cos(angle),np.sin(angle)],axis=-1)
    big=cv2.resize(bg,(W*3,H*3),interpolation=cv2.INTER_LINEAR)
    for idx,pt in enumerate(MARKS):
        for radius,col in [(3.6,(51,43,44)),(1.37,(145,150,163))]:
            ring=pt+radius*circle*(.65 if idx<2 else 1.)
            uv=cam.project(np.c_[ring,np.zeros(28)])
            cv2.fillConvexPoly(big,np.rint((uv+.5)*3-.5).astype(np.int32),col,cv2.LINE_AA)
    return cv2.resize(big,(W,H),interpolation=cv2.INTER_AREA)


def gaussian_stamp(out, center, sigma, weight):
    h,w = out.shape[:2]
    x,y=center
    sx,sy=np.maximum(1.,sigma)
    l,r=max(0,int(x-3*sx)),min(w,int(x+3*sx)+1)
    t,b=max(0,int(y-3*sy)),min(h,int(y+3*sy)+1)
    if l>=r or t>=b:return
    a=np.exp(-.5*((np.arange(l,r)-x)/sx)**2)
    c=np.exp(-.5*((np.arange(t,b)-y)/sy)**2)
    out[t:b,l:r]+=weight*(a[None,:]*c[:,None])


def shadowed(bg,cam,links,state,sizes):
    alt=cam is novel
    att=np.zeros((H,W),np.float32)
    bounce=np.zeros_like(att)
    # Diffuse arm shadows represented by projected ellipsoids along each link.
    points=[];width=[];density=[]
    for name,other,r,n,w in [('base','fore',18,4,.07),('fore','hand',15,5,.055),
                            ('hand','jaw',17,4,.073),('jaw','padR',8,4,.045),
                            ('hand','padL',12,6,.053)]:
        for j in range(n):
            f=(.5+j)/n
            a=links[name][0];b=links[other][0]
            points.append(a*(1-f)+b*f);width.append(r);density.append(w)
    points=np.asarray(points)
    h=np.maximum(0.,points[:,2:3]);ground=points-h*[.35,-.505,1.]
    uv=cam.project(ground,True);zoom=cam.f/uv[:,2]
    sigma=zoom*(np.array(width)+.137*h[:,0]);q=(.72 if alt else .245)
    for p,r,w,z in zip(uv[:,:2],sigma,density,h[:,0]):
        gaussian_stamp(att,p,[r,r*q],w*(1.1 if alt else .81)/(1+.006*z))
    if alt:
        p=links['base'][0]
        gaussian_stamp(att,cam.project([p[0]-38,0,0]),[39,31],.22)
        gaussian_stamp(att,cam.project([p[0]-34,0,0]),[29,18],.40)
    for i,size in enumerate(sizes):
        p=state[i,0];ht=max(0.,p[2]-.5*size)
        shadow,depth=cam.project(p-p[2]*np.array([.36,-.14,1]),True)[:2],cam.camera(p)[1]
        half=size*.5*cam.f/max(depth,1.)
        if half>300:continue
        sigma=(.84*half+.26*ht)
        gaussian_stamp(att,shadow,[sigma,.83*sigma if alt else .26*sigma],.33/(1+ht/18))
        contact=cam.project([p[0],p[1],0])
        gaussian_stamp(att,contact,[.88*half,(.74 if alt else .27)*half],.26/(1.+ht/3.))
        if not alt:
            gaussian_stamp(bounce if i==0 else att,contact+[0,half*.96],[.90*half,1.7*half],.15/(1+ht/17.))
    bg = bg.astype(np.float32)*(1-np.minimum(att,.65))[:,:,None]
    if not alt: bg += bounce[:,:,None]*np.array([-118,-100,54],np.float32)
    return np.clip(bg,0,255).astype(np.uint8)


class Scene:
    def __init__(self, state, sizes, q, k=KIN, stride=1):
        self.geom=Geometry(sizes,k)
        self.stride=stride
        self.state=state[::stride]
        self.sizes=sizes
        links=arm(q,k,True)
        self.joints={key:seq[::stride] for key,seq in links.items()}
        self.motion=poses(self.geom,links,state)
        self.frames=self.motion[::stride]
        self.background={}

    def masks(self):
        out=np.zeros((len(self.frames),H,W),bool)
        for i,parts in enumerate(self.frames):
            _,ids=draw(self.geom,parts,CAM)
            out[i]=ids==1
        return out

    def picture(self,i,cam=CAM,scale=2):
        if cam not in self.background:self.background[cam]=board(cam)
        alt = cam is novel
        bg=shadowed(self.background[cam],cam,{name:t[i] for name,t in self.joints.items()},self.state[i],self.sizes)
        t=i*self.stride
        # Integrate radiance over the shutter, from actual substeps of this
        # simulation. The second camera has a faster shutter to show contacts.
        duration=.22 if alt else .64
        delta=round(.5*duration*self.stride)
        lo,hi=max(t-delta,0),min(t+delta,len(self.motion)-1)
        moving=self.motion[hi]-self.motion[lo]
        travel=np.linalg.norm(moving[:,0],axis=1)+18*np.linalg.norm(moving[:,1:],axis=(1,2))
        samples=min(9 if not alt else 4, 1+int(min(16.,travel.max())/1.55))
        if samples==1:
            ticks=[t]
        else:
            ticks=np.rint(lo+(hi-lo)*(np.arange(samples)+.5)/samples).astype(int)
        image=np.zeros_like(bg,dtype=np.float32)
        alpha=np.zeros((H,W),np.float32)
        for u in ticks:
            rgb,ids=draw(self.geom,self.motion[u],cam,scale,2 if alt else 1)
            image+=cv2.resize(rgb,(W,H),interpolation=cv2.INTER_AREA)
            alpha+=cv2.resize(np.float32(ids==0),(W,H),interpolation=cv2.INTER_AREA)
        view=cv2.convertScaleAbs(image+bg*alpha[:,:,None],alpha=1./samples)
        return cv2.GaussianBlur(view,(5,5),.42 if alt else .76)
