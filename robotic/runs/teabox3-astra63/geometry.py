"""Mesh generation and the common RGB/instance z-buffer renderer.

Each part is built in a local frame. Triangle batches are transformed into
world coordinates before concatenation so both cameras see the same geometry.
Colors (including texture maps) are BGR, as in OpenCV.
"""
import numpy as np
import cv2
import ctypes as ct
from functools import lru_cache
from scene import (norm,frames,Camera,ry,rz,DEG,W,H,DEPTH,SIDE,PIN,TOP,BOT,THICK,FACE,ANCHOR)
from physics import lib

lib.draw.argtypes=[ct.c_int]*3+[ct.c_void_p]*5+[ct.c_int,ct.c_void_p,ct.c_int]
lib.draw.restype=None
X,Y,Z=np.eye(3)
PANEL=1
FRAME=2
INSERT=3
WEB=4
ARM=5
JAW=6
BLUE=7
METAL=8
GROUND=9
BG=10
MARBLE=11
# Each source texture occupies one square in a vertically stacked atlas
TILE=512


def raster(mesh,cam,texture=None,scale=1,back=None):
    pts,style,st=mesh
    h=480*scale;w=640*scale
    ids=np.zeros((h,w),np.uint8)
    depth=np.full((h,w),1e6,np.float32)
    vv=np.empty((len(pts),3,5),np.float32)
    vv[:,:,:3]=cam.project(pts,depth=True)
    if scale!=1:vv[:,:,:2]=scale*(vv[:,:,:2]+.5)-.5
    vv[:,:,3:]=st
    if back is not None:
        rgb=back.copy() if scale==1 else cv2.resize(back,(w,h),interpolation=cv2.INTER_LINEAR)
    elif texture is not None:
        rgb=np.zeros((h,w,3),np.uint8)
    else:
        rgb=None
    style=np.ascontiguousarray(style,dtype=np.float32)
    lib.draw(w,h,len(vv),vv.ctypes.data,style.ctypes.data,depth.ctypes.data,ids.ctypes.data,
             rgb.ctypes.data if rgb is not None else None,TILE,texture.ctypes.data if texture is not None else None,
             int(texture is not None))
    return ids,rgb,depth


@lru_cache(None)
def disc(n):
    a=2*np.pi*np.arange(n)/n
    return np.stack((np.cos(a),np.sin(a)),axis=1)


@lru_cache(None)
def strips(n,m,caps=True):
    # loft along m polygon rings, n vertices per ring
    i=np.arange(n);k=(i+1)%n
    sides=np.stack([np.c_[i,k,k+n],np.c_[k+n,i+n,i]],axis=0).reshape(-1,3)
    a=[sides+n*j for j in range(m-1)]
    if caps:
        end=np.c_[i[1:-1]*0,i[1:-1],i[2:]]
        a.extend([end[:,::-1],end+n*(m-1)])
    return np.vstack(a)


def basis(ax):
    z=norm(ax);x=norm(np.cross(z, Z if abs(z[2])<.88 else Y))
    return x,np.cross(z,x)


BOX=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float)/2
FACES=np.array([[1,2,6,5],[3,0,4,7],[0,1,5,4],[2,3,7,6],[4,5,6,7],[3,2,1,0]])
QUAD=np.array([[0,1,2],[0,2,3]])
BI=FACES[:,QUAD].reshape(-1,3)
UV=np.array([[0,1],[1,1],[1,0],[0,0]],float)


class Mesh:
    def __init__(self):
        self.pts=[];self.paint=[];self.st=[]
        self.offset=np.zeros(3);self.R=np.eye(3)
        self.group=ARM

    def frame(self,group,R=np.eye(3),T=np.zeros(3)):
        self.R=R;self.offset=T;self.group=group

    def add(self,pts,color,uv=None,tex=0):
        n=len(pts)
        self.pts.append(pts @ self.R.T+self.offset)
        style=np.empty((n,5),dtype=np.float32);style[:,:3]=color
        style[:,3]=tex;style[:,4]=self.group
        self.paint.append(style)
        if uv is None:
            self.st.append(np.zeros((n,3,2),dtype=np.float32))
        else:
            self.st.append(np.clip(uv,0.,1.)*(TILE-3)+[1,(tex-1)*TILE+1])

    def quad(self,points,col,tex=0,uv=UV):
        self.add(np.array(points)[QUAD],col,uv[QUAD] if tex else None,tex)

    def box(self,o,dims,col,axes=None,faces=None,texture=None):
        corners=BOX*dims
        if axes is not None:corners=corners@axes
        corners+=o
        if faces is None and texture is None:
            self.add(corners[BI],col)
        else:
            for k,q in enumerate(FACES):
                color=faces.get(k,col) if faces else col
                if texture and k in texture:
                    tile,uv=texture[k]
                    self.quad(corners[q],color,tile,uv)
                else:self.quad(corners[q],color)

    def slab(self,lo,hi,col,faces=None,texture=None):
        lo=np.asarray(lo);hi=np.asarray(hi)
        self.box((lo+hi)*.5,hi-lo,col,faces=faces,texture=texture)

    def loft(self,rings,col,caps=True):
        rings=np.asarray(rings)
        n,m=rings.shape[:2];tri=strips(m,n,caps)
        self.add(rings.reshape(-1,3)[tri],col)

    def cyl(self,a,b,r,col,n=12,r2=None):
        a=np.array(a);b=np.array(b)
        u,v=basis(b-a);ring=disc(n)@np.array([u,v]);
        self.loft(np.array([a+ring*r,b+ring*(r if r2 is None else r2)]),col)

    def cable(self,pts,r,col,n=7):
        pts=np.array(pts); tangent=norm(np.gradient(pts,axis=0))
        aux=Z if np.max(abs(tangent[:,2]))<.98 else Y
        t=norm(np.cross(tangent,aux));b=np.cross(tangent,t)
        rings=pts[:,None,:]+disc(n)@np.stack([t,b],axis=1)*r
        self.loft(rings,col)

    def join(self):
        return np.concatenate(self.pts),np.concatenate(self.paint),np.concatenate(self.st)


def ribbon(m,root,end,axis,width=13.,loop=4.,color=(172,170,165)):
    """A folded strip passing through the simulated free material point."""
    v=end-root
    along=norm(v);across=norm(axis-along*along.dot(axis))
    side=norm(np.cross(along,across))
    # the free end is rounded and the ribbon hangs in two layers
    d=np.linalg.norm(v);reach=max(d+10.2,1.38*d)
    theta=np.linspace(0,2*np.pi,37)
    u=.5-.5*np.cos(theta)
    path=root+np.outer(u*reach,along)+np.outer(loop*np.sin(theta)*(.45+.67*u),side)
    path[:,2]+=np.sin(u*np.pi)*1.9
    across*=width*.5
    for k,amount in enumerate([0.,1.35]):
        ctr=path+np.outer(np.cos(theta),along)*amount*.5-np.outer(np.sin(theta),side)*amount*.55
        pts=np.stack([ctr-across,ctr+across],axis=1)
        pp=pts[:-1,0],pts[1:,0],pts[1:,1],pts[:-1,1]
        m.add(np.stack(pp,axis=1)[:,QUAD].reshape(-1,3,3),color)
    for sign in [-1,1]:m.cable(path+sign*across,1.,(190,191,189),6)


def cabinet(m,state,simple=False):
    base,panel=frames(state)
    R,t=base;L,p=panel
    w=W*.5; inner=w-SIDE
    m.frame(FRAME,R,t)
    brown=(80,94,111);endgrain=(113,119,128)
    # side walls, glued bottom, central shelf and top. The side and face maps
    # are rectified once from the input camera.
    m.slab([-DEPTH,-w,0],[0,-inner,H],brown,
           faces={0:endgrain,2:(1,1,1),4:(115,133,152)},texture={2:(1,UV)})
    m.slab([-DEPTH,inner,0],[0,w,H],brown,faces={0:endgrain,2:(50,60,73)})
    m.slab([-DEPTH,-inner,H-7.8],[0,inner,H],(71,84,101),
           faces={0:(110,117,127),4:(1.26,1.26,1.26)},texture={4:(1,UV)})
    m.slab([-DEPTH,-inner,115.5],[0,inner,122.8],(47,51,58),faces={0:endgrain,4:(66,72,77)})
    if not simple:
        m.slab([-DEPTH,-inner,0],[0,inner,9],brown,faces={0:endgrain})
        m.slab([-DEPTH,-inner,5],[-DEPTH+6,inner,H-4],(27,29,37))
        m.slab([-26,-inner,5],[-9,inner,123],(19,20,22))
        m.frame(BLUE,R,t)
        m.slab([FACE-8,-inner+1,11.4],[FACE,inner-1,114.5],(80,57,29),
               faces={0:(1,1,1)},texture={0:(3,UV)})
        m.frame(FRAME,R,t)
        for height in [43.6,134.4]:
            x=-2.9
            m.cyl([x,-w-.35,height],[x,-w+1,height],2.2,(37,43,65))
            m.cyl([x,-w-.5,height],[x,-w-.38,height],1.05,(24,27,36))
        # horizontal lower pull and the cast shadow below the fitting
        m.frame(WEB)
        ribbon(m,t+R@[.8,0,111.5],t+R@[25.,0,113.5],R[:,1],13,5,(174,170,169))
    m.frame(INSERT,L,p)
    # quarter-circle bin cheeks and shallow dividers. These turn with the
    # front but are NOT part of the front panel segmentation label.
    if not simple:
        for y in (-inner+3,-inner/3,inner/3,inner-3):
            ang=np.linspace(0.,-1.24,28)
            xz=np.stack([-8.2+87*np.sin(ang),135.+87*np.cos(ang)],axis=1)
            xz=np.vstack([[-8.2,134.],xz,[-90.5,134.]])
            rr=np.stack([np.c_[xz[:,0],np.full(len(xz),y+s),xz[:,1]] for s in (-1.6,1.6)])
            m.loft(rr,(59,68,87) if y< -80 else (50,57,70))
        m.slab([-94,-inner+2,130],[-6,inner-2,135.5],(42,49,59))
        m.slab([-94,-inner+2,131],[-90,inner-2,163],(43,52,65))
    m.frame(PANEL,L,p)
    # The light facing sits just proud of the frame; the last millimeter of
    # the lower edge is a dark bevel. Use the facing for the visible label.
    front=FACE+.75
    m.slab([front-THICK,-inner+.7,BOT+1.],[front,inner-.7,TOP-.5],(66,69,84),
           faces={0:(1,1,1),2:(44,49,65),4:(105,108,119),5:(53,52,58)},texture={0:(2,UV)})
    m.frame(WEB)
    ribbon(m,L@ANCHOR+p,state[5:8],L[:,1],14.,5.2)


# Curved cheeks on the two printed fingers. Coordinates are axial distance
# from the tip, offset along the grip axis, and pad breadth.
profile=np.array([[5.2,0,1.65,2.4],[3.4,.2,3.5,4.4],[0.,0.,4.65,5.5],[-6.,.65,5.5,6.5],
                  [-17,3.5,6.9,7.2],[-33,8.1,8.1,7.6],[-48,12.1,8.3,8.8],
                  [-61,15.5,9.2,10.3],[-70,17.5,9.,12.5],[-79,18.6,7.,17.],[-84,19.2,5.5,19]])
ring2=np.array([[.63,1],[-.63,1],[-1,.60],[-1,-.60],[-.63,-1],[.63,-1],[1,-.60],[1,.60]])


def hand(m,r,simple=False):
    upper,M,D,S,fixed,U,G,_,J0,J1,J2,F,N,A,B,V,wrist,pivot=r
    m.frame(JAW)
    for i,(P,f,d,sign) in enumerate([(upper,M,D,1),(fixed,U,G,-1)]):
        g=sign*d
        col=(25,52,154) if i==0 else (22,49,145)
        rings=(P+np.outer(profile[:,0],f)+np.outer(profile[:,1],g))[:,None,:] + (ring2*profile[:,None,2:])@np.array([g,S])
        m.loft(rings,col)
        if not simple:
            # Small holes in the lateral face of each tapered finger
            for k in [2,3,4,5,6,7,8]:
                ax,da,_,h=profile[k]
                center=P+ax*f+(da+.5)*g
                for side in [-1,1]:
                    m.cyl(center+side*(h-.5)*S,center+side*(h+.22)*S,1.04,(16,24,63),7)
    axes=np.array([U,G,S])
    # the jaw pivot and yoke
    m.frame(ARM)
    case=(10,7,6);orange=(26,50,150)
    m.box(wrist+44*U+4*G,[33,52,37],case,axes)
    # Black servo drum visible between the arms of the U-shaped orange frame
    m.cyl(wrist+44*U+22*G-17*S,wrist+44*U+22*G+17*S,14.2,(11,7,5),20)
    m.frame(JAW)
    m.box(wrist+43*U-28*G,[36,8,42],orange,axes)
    for s in (-1,1):
        m.box(wrist+42*U-7*G+s*21*S,[33,35,5.5],orange,axes)
        m.box(pivot+s*S*21-3*U-2*G,[25,21,5.],orange,np.array([M,D,S]))
        m.cyl(pivot+s*S*18,pivot+s*S*24,10.5,orange,16)
        m.cyl(pivot-15*M+8*D+s*20.5*S,pivot+2*M+9*D+s*20.5*S,3.3,orange)
    m.cyl(pivot-19*M+9*D-23*S,pivot-19*M+9*D+23*S,3.2,orange,14)
    m.cyl(pivot+8*M+3*D-21*S,pivot+8*M+3*D+21*S,4.1,orange,16)
    if simple:return
    m.frame(METAL)
    for side in (1,-1):
        for angle in np.arange(0,360,90)*DEG+.17:
            p=pivot+6.8*(np.cos(angle)*D+np.sin(angle)*M)
            m.cyl(p+S*(side*23.9),p+S*(side*26.4),2.2,(113,109,103),8,1.7)
            m.cyl(p+S*(side*26.4),p+S*(side*26.7),.85,(23,20,20),6)
        for a in [32,51]:
            p=wrist+a*U-10*G
            m.cyl(p+S*side*22,p+S*side*24,2.,(20,31,70),8)
    m.frame(ARM)
    # curved signal cable from the servo
    v=np.linspace(0,1,19)[:,None]
    start=wrist+40*U+27*G-11*S
    end=wrist-6*U+4*G+2*S
    path=(1-v)*start+v*end+np.sin(v*np.pi)*(-30*U+21*G-10*S)
    m.cable(path,.85,(41,36,50))


def make_mesh(state,robot):
    from arm_mesh import robot_arm
    m=Mesh()
    cabinet(m,state)
    hand(m,robot)
    robot_arm(m,robot)
    return m.join()


def masks(states,robot):
    # Use every occluder, including the arm, even for unusual robot motions.
    out=np.zeros((len(states),480,640),bool)
    cam=Camera()
    for i,(st,r) in enumerate(zip(states,robot)):
        ids,_,_=raster(make_mesh(st,r),cam)
        out[i]=ids==PANEL
    return out
