"""Elastic loop experiment. World coordinates are millimetres, time is seconds."""
import os
for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
import argparse
import ctypes
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

cv2.setNumThreads(1)

# Board, screw-on pegs (front and back x, y/z centres, head and shaft radii)
FLOOR = -55.
PINS = np.array([300.25, 360., -87., 15., -38., 96., 54., 48., 14.8, 10.])
BIAS = [3.7, 1.6, -4.8, 2., -7.]
PAD = [-13., 8., 2.]
# Unit point mass. Stiffness divided by mass in s^-2 for linear springs.
CFG = np.array([
    FLOOR, 2.4,                         # collision radius of a rail
    700000., 22e6, 340000., 900000., 330.,  # stretch, bend, diagonal, transverse, viscosity
    .195, 1.6, 1.5e6, 7., 0., 80.,       # peg and finger friction, pad stiffness, drag, lip, damping
    12., 10., 600., .3,                # pad half sizes, pad damping, table friction
    1.2e6, .15, 6., 40e6,                 # twist, intrinsic curvature smoothing, self contact, hard bending axis
    4e5, 4., 1.5,                       # arm stiffness and x,z ratios
    .13, .64                             # axial friction on shafts, static friction on table
])
N = 48
STEPS = 760

# Calibrated radial camera, using a rotation vector relative to ideal overhead
R = Rotation.from_rotvec([-.094647758, .015725971, .020074666]).as_matrix() @ np.array([[0,1,0],[1,0,0],[0,0,-1.]])
R = Rotation.from_rotvec([-.0025,0,0]).as_matrix() @ R
C = np.array([286.5, -6.5, 406.64244])
LENS = [705., -.48526283, .05138633]
CAMERA = np.r_[C, R.ravel(), LENS]

def look_at(origin, target, focal):
    forward = np.subtract(target, origin, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0,0,1])
    right /= np.linalg.norm(right)
    return np.r_[origin, right, np.cross(forward, right), forward, focal, 0., 0.]

NOVEL = look_at([-243., -553., 364.], [181., -11., 96.], 766.)

def project(p):
    f, k, l = LENS
    d = (p-C) @ R.T
    u = d[...,:2] / d[...,2:]
    r = np.minimum(.45, (u*u).sum(-1,keepdims=True))
    return u*f*(1+k*r+l*r*r)+[320,240]

def unproject(uv, z):
    f, k, l = LENS
    p = (uv - [320,240]) / f
    u = p
    for _ in range(10):
        r = (u*u).sum(1, keepdims=True)
        u = p/(1+k*r+l*r*r)
    ray = np.c_[u,np.ones(len(u))] @ R
    return C + ray*((z-C[2])/ray[:,2])[:,None]

def sample(p, n):
    ar = np.r_[0,np.cumsum(np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1))]
    return CubicSpline(ar,np.vstack([p,p[0]]),bc_type='periodic')(ar[-1]*np.arange(n)/n)

def start(mask, n, floor):
    # Take the median point on each ray. Interpolate across the small gap
    # sometimes hidden by the wrist. Smooth and redistribute by arc length.
    pts = np.argwhere(mask)[:,::-1]
    c = pts.mean(0)
    r = np.linalg.norm(pts-c,axis=1)
    th = np.linspace(-np.pi,np.pi,360,endpoint=False)
    k = np.rint((np.arctan2(*(pts-c).T)+np.pi)*180/np.pi).astype(int)%360
    rad = np.array([np.median(r[k==i]) if i in k else np.nan for i in range(360)])
    ok = np.isfinite(rad)
    rad = np.interp(th,th[ok],rad[ok],period=2*np.pi)
    p = c+rad[:,None]*np.c_[np.sin(th),np.cos(th)]
    q = gaussian_filter1d(unproject(p,floor+6),4,axis=0,mode='wrap')
    q = sample(q,n*4)
    q = gaussian_filter1d(q,n*.072,axis=0,mode='wrap')
    return sample(q,n)

def kinematics(joints):
    """Positions and axes from five joint angles in degrees.

    D points along the fingers, Y across the pads, Z along the hinge.
    The shoulder, elbow and wrist pitch encoders give relative angles.
    """
    a,b,c,d,e = np.radians(joints).T
    c += b
    d += c
    def unit(theta):
        return np.stack([np.cos(theta)*np.cos(a),-np.cos(theta)*np.sin(a),-np.sin(theta)],axis=-1)
    D = unit(d)
    U = unit(d-np.pi/2)
    lateral = np.cross(U,D)
    Y = lateral*np.cos(e[:,None])-U*np.sin(e[:,None])
    Z = U*np.cos(e[:,None])+lateral*np.sin(e[:,None])
    shoulder = [38.8353,0,116.6]+30.3992*unit(a*0)-.1778*lateral
    elbow = shoulder+28*unit(b)+112.57*unit(b-np.pi/2)
    wrist = elbow+134.9*unit(c)+5.2*unit(c-np.pi/2)
    hand = wrist+159.227*D+11.9751767*Z-.801665*Y
    return hand, D, Y, Z, np.stack([shoulder,elbow,wrist,lateral],axis=1)

def robot(r):
    # Camera and encoder logs differ by about half a frame.
    def sync(x):
        return (x+np.concatenate([x[:1],x[:-1]]))*.5
    joints = np.asarray(r['joints'], dtype=float)
    jj = sync(joints)
    p,D,Y,Z,arm = kinematics(jj+BIAS)
    # Retain any translation of the supplied hand trajectory away from
    # nominal FK, e.g. if the hand input is displaced for a new experiment.
    p += sync(np.asarray(r['hand'], dtype=float)*1000 - kinematics(joints)[0])
    tip = p+PAD[0]*D+PAD[1]*Y+PAD[2]*Z
    # Fixed finger and rotating finger pivoted 60 mm behind the pad.
    a = np.radians(1.25*(sync(np.asarray(r['gripper'], dtype=float))-1.31))[:,None]
    A = D*np.cos(a)-Y*np.sin(a)
    B = D*np.sin(a)+Y*np.cos(a)
    fixed = np.stack([tip+Y*5.4,D,Y,Z],axis=1)
    moving = np.stack([tip-Y*5.4+(A-D)*60+(B-Y)*9,A,B,Z],axis=1)
    return np.stack([fixed,moving],axis=1),arm

def library(folder):
    module = Path(__file__).resolve().parent
    target = Path(folder)/'engine.so'
    subprocess.run(['g++','-std=c++17','-O3','-ffast-math','-march=native','-shared','-fPIC',
                    str(module/'engine.cpp'),'-o',str(target)],check=True,
                   env=dict(os.environ, TMPDIR=str(folder)))
    return ctypes.CDLL(str(target))

def solve(lib, r, mask, cfg=CFG, pins=PINS, steps=STEPS):
    """Initialize both edges and integrate once over the 10 Hz pose log."""
    jaws,arm = robot(r)
    q = start(mask,N,cfg[0])
    q[:,2] = cfg[0]+cfg[1]+3.5
    states = np.zeros((len(jaws),N,2,3))
    states[0] = q[:,None,:]+np.array([[[0,0,-3.5],[0,0,3.5]]])
    shift = np.zeros((len(jaws),3))
    lib.simulate.argtypes = [ctypes.c_int]*3+[ndpointer(dtype=float,flags='C_CONTIGUOUS')]*5
    error = lib.simulate(N,len(jaws),steps,states,jaws,cfg,pins,shift)
    if error:
        raise ArithmeticError('unstable integration at frame '+str(error))
    jaws[:,:,0] += shift[:,None]
    return states, np.concatenate([jaws[:,0],jaws[:,1],arm],axis=1)

# Vary the loft thickness around the loop to represent bunched material and
# the join. The samples stay in material coordinates during the simulation.
def sections(q, mask):
    c = project(q.mean(1))
    tang = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    normal = tang[:,::-1]*[1.,-1.]/np.linalg.norm(tang,axis=1)[:,None]
    p = np.rint(c[:,None]+normal[:,None]*np.arange(-14,15)[None,:,None]).astype(int)
    sizes = (mask[np.clip(p[...,1],0,479), np.clip(p[...,0],0,639)]>0).sum(1)
    thickness = np.clip(.48+(sizes-2)*.30, 1.25, 5.3)
    # The widest inscribed disk estimates where the fabric is joined.
    distances = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    join = np.array(np.unravel_index(distances.argmax(),mask.shape))[::-1]
    return np.r_[thickness,np.argmin(np.linalg.norm(c-join,axis=1))]

def background(first,mask):
    # Remove the starting pose from the fixed camera texture.
    b,g,r = first.astype(float).transpose(2,0,1)
    blue = (b>g+44)&(b>r+45)&(b>117)
    rm = np.zeros_like(mask)
    if blue.any():
        hull = cv2.convexHull(np.argwhere(blue)[:,::-1].astype(np.int32))
        cv2.fillConvexPoly(rm,hull,255)
    green = (g>r+46)&(g>b+25)&(g>70)
    rm[green | (mask>0)] = 255
    rm = cv2.dilate(rm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
    out = cv2.inpaint(first,rm,5,cv2.INPAINT_NS)
    out[rm>0] = cv2.GaussianBlur(out,(11,11),3)[rm>0]
    # Reconstruct the dark work mat below the old shadow of the band.
    # Use neighbouring colours on each side of the seam separately.
    yy,xx = np.mgrid[0:480,0:640]
    join = 237 + .013*(xx-188)
    region = (yy < join) & ~(((xx>=181)&(xx<=267)&(yy>=209)) |
                                   ((xx>=401)&(xx<=488)&(yy>=212)))
    inside = (xx>143)&(xx<518)&(yy>20)&(yy<327)
    blur = lambda a: cv2.GaussianBlur(a.astype('f'),(0,0),21)
    repair = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(51,51)))>0
    for section in (region,~region):
        w = (rm==0)&section&inside&(~repair)&(b<120)
        patch = blur(first*w[:,:,None])/np.maximum(blur(w)[:,:,None],1e-5)
        alpha = np.minimum(1.,blur(repair)*1.7)*section*inside
        out = (out+(patch-out)*alpha[:,:,None]).clip(0,255).astype('uint8')
    for x,y in [(192,224),(213,224),(235,224),(256,224),(411,226),(433,227),(455,228),(476,228)]:
        cv2.circle(out,(x,y),5,(32,33,24),-1)
        cv2.circle(out,(x,y),4,(239,238,222),-1)
        cv2.line(out,(x-2,y-1),(x+2,y+1),(173,174,162),2)
        cv2.circle(out,(x+1,y-2),1,(255,255,253),-1)
    # Continue the seam of the work mat behind the initial wrist.
    for j in range(318):
        u = round(337-j*.013)
        if rm[j,u] or repair[j,u]: out[j,u-2:u+2] = out[j,u-2:u+2]*.88
    cv2.rectangle(out,(296,0),(377,20),(23,21,16),1)
    for x in range(306,370,20):
        cv2.circle(out,(x,11),4,(69,68,60),-1)
        cv2.circle(out,(x,11),3,(210,205,191),-1)
        cv2.line(out,(x-2,11),(x+2,11),(100,99,85),1)
    return out

def video(path):
    import imageio_ffmpeg
    p = imageio_ffmpeg.write_frames(str(path),(640,480),pix_fmt_in='bgr24',fps=10,
             quality=8,macro_block_size=1,output_params=['-threads','1','-preset','veryfast'])
    p.send(None)
    return p

# Ray directions and a distant key light used to reproject the depth buffers.
LIGHT = look_at([-490.,-535.,1470.], [180.,0.,75.], 1470.)

def camera_rays(cam):
    y,x = np.mgrid[-240:240,-320:320].astype(np.float32)+.5
    uv = np.stack([x,y],axis=-1)/np.float32(cam[12])
    w = uv
    if cam[13]:
        for _ in range(7):
            r = (w*w).sum(-1,keepdims=True)
            w = uv/(1+float(cam[13])*r+float(cam[14])*r*r)
    return np.dstack([w,x*0+1]) @ cam[3:12].astype('f').reshape(3,3)

class Lighting:
    def __init__(self, cam, novel):
        self.novel = novel
        ray = camera_rays(cam)
        self.light_ray = ray @ LIGHT[3:12].astype('f').reshape(3,3).T
        self.offset = ((cam[:3]-LIGHT[:3]) @ LIGHT[3:12].reshape(3,3).T).astype('f')
        self.floor_dist = (FLOOR-8.-float(cam[2]))/np.minimum(-.01,ray[:,:,2])
        y,x = np.mgrid[-240:240,-320:320].astype('f')
        rng = np.random.default_rng(9531)
        self.noise = rng.normal(0,1.4,x.shape).astype('f')
        self.vignette = 1.-.1*((x/410)**2+(y/360)**2)
        if novel:
            pos = ray*self.floor_dist[:,:,None]+cam[:3].astype('f')
            u,v = pos[:,:,0],pos[:,:,1]
            z = u+np.sin(.024*v+.01*u)*1.7+np.sin(u*.02+np.cos(v*.012))*4
            grain = 2*np.cos(z*.16)+2*np.sin(z*.65)+4*np.sin(z*.09)+np.sin(z*2.42)
            grain += 6*np.sin(.04*z+.18*np.sin(.014*v))
            self.wood = np.array([166,201,222],np.float32)+grain[:,:,None]
            self.wood *= np.clip(1.08-(u-150)*.00014,.85,1.16)[:,:,None]
    def illuminate(self,rgb,ids,z,shadow):
        # Depth-map shadows, diffuse penumbra and a small contact shadow.
        h,w=shadow.shape
        dist=np.where(ids==0,self.floor_dist,z)
        p=self.light_ray*dist[:,:,None]+self.offset
        scale=(float(LIGHT[12])*w/640)/np.maximum(p[:,:,2],10)
        xx=p[:,:,0]*scale+(w*.5-.5)
        yy=p[:,:,1]*scale+(h*.5-.5)
        d=cv2.remap(shadow,xx,yy,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=1e6)
        excess=p[:,:,2]-d
        lit=np.clip((excess-3)*.25,0.,1.)
        soft=cv2.GaussianBlur(lit,(33,33),7)
        thin=cv2.GaussianBlur(lit,(7,7),1.4)
        amount=.12*thin+.20*soft
        if not self.novel:
            amount *= np.where(ids==0,.42,.84).astype('f')
        # Occlusion in narrow gaps and around the inside of the bracket.
        ao=np.zeros_like(z)
        for step in (4,10,19):
            delta=dist-cv2.erode(dist,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(step,step)))
            ao += np.clip((delta-step*.4)/7,0.,1.)*np.clip(1.-delta/75.,0.,1.)
        ao=cv2.GaussianBlur(ao,(7,7),1.5)
        gain=(1.04-amount-.102*ao)*self.vignette
        gain=np.where(ids==1,.38+.66*gain,gain)
        if not self.novel:
            gain=np.where(ids==0,1.-amount-.08*ao,gain)
        rgb*=gain[:,:,None]
        rgb+=self.noise[:,:,None]
        return cv2.GaussianBlur(np.clip(rgb,0,255).astype('uint8'),(5,5),.57 if self.novel else .72)

class Renderer:
    def __init__(self,lib,thickness,background=None):
        self.lib = lib
        self.thick = thickness
        self.bg = background
        if background is not None:
            self.views = [Lighting(CAMERA,False),Lighting(NOVEL,True)]
            self.shadow_id = np.zeros((768,1024),np.uint8)
            self.shadow = np.zeros_like(self.shadow_id,dtype='f')
        self.ids = np.empty((960,1280),np.uint8)
        self.depth = np.empty_like(self.ids,dtype=np.float32)
        self.color = np.empty((*self.ids.shape,3),np.uint8)
        p, i = ctypes.c_void_p, ctypes.c_int
        lib.render.argtypes = [i,i,p,i,i,p,p,p,ctypes.c_double,p,p,p,p]
        lib.render.restype = None

    def image(self,q,rob,novel=False,render=False):
        self.depth.fill(1e9)
        self.ids.fill(0)
        if render:
            self.color.fill(0)
        cam = NOVEL if novel else CAMERA
        self.lib.render(1280,960,cam.ctypes.data,int(novel),len(q),q.ctypes.data,
            rob.ctypes.data,PINS.ctypes.data,FLOOR,self.thick.ctypes.data,
            self.ids.ctypes.data,self.depth.ctypes.data,self.color.ctypes.data if render else None)
        size = (640,480)
        small = lambda a: cv2.resize(a,size,interpolation=cv2.INTER_AREA)
        mask = small((self.ids==1).astype('uint8')*255)>=120
        if not render:
            return mask,None
        alpha = small((self.ids!=0).astype('uint8')*255).astype(np.float32)/255.
        lighting = self.views[int(novel)]
        base = lighting.wood if novel else self.bg
        rgb = small(self.color).astype(np.float32)+(1-alpha[:,:,None])*base
        self.shadow.fill(1e6)
        self.lib.render(1024,768,LIGHT.ctypes.data,0,len(q),q.ctypes.data,
            rob.ctypes.data,PINS.ctypes.data,FLOOR,self.thick.ctypes.data,
            self.shadow_id.ctypes.data,self.shadow.ctypes.data,None)
        return mask,lighting.illuminate(rgb,self.ids[::2,::2],self.depth[::2,::2],self.shadow)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    # Keep the physics, drawing and subprocesses on the same CPU.
    if hasattr(os, 'sched_getaffinity'):
        try:
            os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        except OSError:
            pass
    args.output.mkdir(exist_ok=True,parents=True)
    r = np.load(args.input/'robot.npz')
    mask = cv2.imread(str(args.input/'mask_band.png'),0)
    with tempfile.TemporaryDirectory(dir=args.output.resolve()) as tmp:
        lib = library(tmp)
        states,arm = solve(lib,r,mask)
        backdrop = None
        if args.render:
            backdrop = background(cv2.imread(str(args.input/'first.png')),mask)
            camera = video(args.output/'camera.mp4')
            novel = video(args.output/'novel.mp4')
        renderer = Renderer(lib,sections(states[0],mask),backdrop)
        band = np.empty((len(states),480,640),bool)
        for i,(q,body) in enumerate(zip(states,arm)):
            band[i],rgb = renderer.image(q,body,False,args.render)
            if args.render:
                camera.send(rgb)
                novel.send(renderer.image(q,body,True,True)[1])
        if args.render:
            camera.close()
            novel.close()
        np.savez_compressed(args.output/'masks.npz',band=band)

if __name__=='__main__':
    main()
