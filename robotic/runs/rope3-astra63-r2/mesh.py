"""Procedural meshes for the robot and rope. Colours are in OpenCV BGR."""
from functools import lru_cache
import ctypes as ct
import numpy as np
from scene import fk, unit
from physics import library

X,Y,Z = np.eye(3)


@lru_cache(maxsize=500)
def grid(rows,cols):
    a=np.arange((rows-1)*cols).reshape(rows-1,cols)
    b=np.roll(a,-1,axis=1)
    return np.stack((a,b,a+cols,b,b+cols,a+cols),axis=2).reshape(-1,3)


@lru_cache(maxsize=100)
def circle(n):
    phi=2.*np.pi*np.arange(n)/n
    return np.stack((np.cos(phi),np.sin(phi)),axis=-1)


def axes(n,ref=None):
    if ref is None:
        ref=Z if abs(n[2])<.85 else Y
    x=unit(np.cross(ref,n))
    return x,np.cross(n,x)


class Mesh:
    def __init__(self,label=2):
        self.label=label
        self.nv=0
        self.points=[];self.norms=[];self.faces=[];self.colors=[]

    def add(self,p,n,f,color):
        x=np.reshape(p,(-1,3))
        self.points.append(x)
        self.norms.append(np.broadcast_to(np.reshape(n,(-1,3)),x.shape))
        self.faces.append(f+self.nv)
        self.colors.append(np.broadcast_to(np.array([*color,self.label],np.uint8),(len(f),4)))
        self.nv+=len(x)

    def finish(self):
        return (np.ascontiguousarray(np.concatenate(self.points),dtype=np.float64),
                np.ascontiguousarray(np.concatenate(self.norms),dtype=np.float64),
                np.ascontiguousarray(np.concatenate(self.faces),dtype=np.int32),
                np.ascontiguousarray(np.concatenate(self.colors),dtype=np.uint8))

    def poly(self,p,col):
        p=np.asarray(p)
        n=unit(np.cross(p[1]-p[0],p[2]-p[0]))
        self.add(p,n,fan(len(p)),col)

    def extrude(self,p,d,col):
        p=np.asarray(p);q=p+d
        m=len(p)
        norm=unit(np.cross(p[1]-p[0],p[2]-p[0]))
        self.add(np.vstack((p,q)),norm,np.vstack((fan(m),fan(m)+m)),col)
        b=np.roll(p,-1,axis=0)
        edges=np.stack((p,b,b+d,q),axis=1)
        side=unit(np.cross(p-b,d))
        self.add(edges,np.repeat(side,4,axis=0),quads(m),col)

    def box(self,o,x,y,z,col):
        # x,y,z are oriented half-lengths
        corners=o+np.array([x+y,x-y,-x-y,-x+y])-z
        self.extrude(corners,z*2,col)

    def rounded_box(self,o,x,y,z,col,bevel=2.):
        # A printed or injection-moulded housing, with a bevel around all
        # twelve edges. The face normals are interpolated over narrow strips.
        a=np.array([x,y,z]);lengths=np.linalg.norm(a,axis=1)
        basis=unit(a);bevel=min(.65*min(lengths),bevel)
        pts,ns,fs=beveled()
        v=pts*(lengths-bevel)+ns*bevel
        self.add(o+v@basis,ns@basis,fs,col)

    def cyl(self,a,b,r,col,sides=14):
        n=unit(b-a);x,y=axes(n)
        cross=circle(sides)@np.array([x,y]);ring=r*cross
        p=np.array([a+ring,b+ring])
        self.add(p,np.stack((cross,cross)),grid(2,sides),col)
        self.add(p,n,np.vstack((fan(sides),fan(sides)+sides)),col)

    def sphere(self,o,r,col,sides=10):
        pts,face=ball(sides)
        self.add(o+pts*r,pts,face,col)

    def tube(self,spine,r,col,sides=10,caps=False):
        spine=np.asarray(spine)
        t=np.empty_like(spine)
        t[1:-1]=spine[2:]-spine[:-2];t[0]=spine[1]-spine[0];t[-1]=spine[-1]-spine[-2]
        t=unit(t)
        # Discrete parallel transport, avoids discontinuities around vertical.
        u=np.empty_like(t);u[0]=axes(t[0])[0]
        for i in range(1,len(t)):
            v=u[i-1]-t[i]*np.dot(u[i-1],t[i]); u[i]=v/max(np.sqrt(v.dot(v)),1.e-9)
        v=np.cross(t,u)
        dirs=circle(sides)[None,:,:]@np.stack((u,v),axis=1)
        rad=np.asarray(r).reshape(-1,1,1)
        p=spine[:,None]+rad*dirs
        self.add(p,dirs,grid(len(t),sides),col)
        if caps:
            self.poly(p[0],col); self.poly(p[-1],col)


@lru_cache(maxsize=1)
def beveled():
    from itertools import product
    pts=[];ns=[];fs=[];index={}
    for p in product((-1.,1.),repeat=3):
        for k in range(3):
            index[p,k]=len(pts)
            pts.append(p);ns.append(np.eye(3)[k]*p[k])
        fs.append([len(pts)-3,len(pts)-2,len(pts)-1])
    def quad(a,b,c,d):
        fs.extend(((a,b,c),(c,d,a)))
    for k in range(3):
        i,j=(k+1)%3,(k+2)%3
        for sign in (-1,1):
            corners=[]
            for s,t in [(-1,-1),(1,-1),(1,1),(-1,1)]:
                p=[sign]*3;p[i]=s;p[j]=t
                corners.append(index[tuple(p),k])
                if sign==-1:
                    q=p.copy();q[k]=1
                    quad(index[tuple(p),i],index[tuple(p),j],index[tuple(q),j],index[tuple(q),i])
            quad(*corners)
    return np.array(pts),np.array(ns),np.array(fs)


@lru_cache(maxsize=100)
def quads(n):
    return (np.arange(n)[:,None]*4 + [0,1,2,0,2,3]).reshape(-1,3)


@lru_cache(maxsize=100)
def fan(n):
    return np.stack((np.zeros(n-2,dtype=int),np.arange(1,n-1),np.arange(2,n)),axis=1)


@lru_cache(maxsize=30)
def ball(n):
    theta=np.linspace(-np.pi/2,np.pi/2,n//2+2)
    ring=circle(n)
    return np.concatenate((np.cos(theta)[:,None,None]*ring,np.broadcast_to(np.sin(theta)[:,None,None],(len(theta),n,1))),axis=2),grid(len(theta),n)


def smoothed(points):
    a=points[:-1];b=points[1:]
    prev=np.vstack([a[:1],a[:-1]]);nxt=np.vstack([b[1:],b[-1:]])
    mid=(9*(a+b)-prev-nxt)/16
    return np.vstack([np.stack((a,mid),axis=1).reshape(-1,3),points[-1]])


CORD=(131,182,190);CREAM=(137,191,199); LIGHT=(150,201,205)

def rope_mesh(pos,s,detail=True):
    m=Mesh(1)
    # Continuous cord with a woven overhand loop at each knot. The loop
    # mesh and the tufts are local detail on the larger collision particles.
    spine=pos[:-1]
    m.tube(smoothed(spine),3.15,CORD,10)
    for i in (2,7,23,28):
        along=unit(spine[i+1]-spine[i-1]);u,v=axes(along)
        phi=np.linspace(0,2.35*np.pi,22)+(i*.84)
        ring=(4.82*np.cos(phi)[:,None]*u+4.82*np.sin(phi)[:,None]*v)
        turns=np.linspace(-3.3,3.3,len(phi))+1.7*np.cos(2*phi+.6)
        loop=pos[i]+turns[:,None]*along+ring
        m.tube(loop,3.08,CREAM,8,True)
        m.sphere(pos[i],5.85,CORD)
        m.sphere(loop[-1],3.14,CORD)
        m.sphere(loop[0],3.1,CREAM)
    for i,step in ((0,1),(30,-1)):
        e=unit(pos[i]-pos[i+step]);x,y=axes(e)
        m.sphere(pos[i+step]*.68+pos[i]*.32,5.65,CREAM)
        m.sphere(pos[i],6.2,LIGHT)
        if detail:
            for j,(a,b) in enumerate(circle(11)):
                offset=x*a+y*b
                p=pos[i];first=p-e*6.+offset*3.4
                last=p+e*(4.9+1.35*np.sin(4.1*j))+offset*(4.5+1.25*np.cos(1.6*j))
                m.tube([first,p+offset*5.35,last],[1.95,1.62,.74],(LIGHT,CREAM,CORD)[j%3],5)
    # Short faceted black sleeve, including bevels and the bore.
    k=int(s)
    t=unit((1.-s+k)*(pos[k+1]-pos[k-1])+(s-k)*(pos[k+2]-pos[k]))
    u,v=axes(t)
    nut=pos[-1]
    ring=circle(6)@np.array([u,v])
    def vertices(height,r):
        return nut+height*t+r*ring
    # rounded edges of the outer hexagon
    for h1,r1,h2,r2,col in [(-5.8,10.95,-4.4,12.45,(45,46,45)),
                       (-4.4,12.45,4.4,12.45,(38,39,37)),
                       (4.4,12.45,5.8,10.95,(47,48,45))]:
        p=vertices(h1,r1);q=vertices(h2,r2)
        a=np.stack([p,np.roll(p,1,axis=0),np.roll(q,1,axis=0),q],axis=1)
        n=unit(np.cross(a[:,1]-p,q-p))
        m.add(a,np.repeat(n,4,axis=0),quads(6),col)
    for side in (-1,1):
        a=vertices(5.8*side,10.95);b=vertices(5.8*side,5.55)
        m.add([a,b],t,grid(2,6),(40,40,39))
    m.add([vertices(-5.8,5.55),vertices(5.8,5.55)],[ring,ring],grid(2,6),(26,26,25))
    return m.finish()


W=(221,224,227); EDGE=(200,204,207); BLACK=(33,32,32);DARK=(51,49,51)
METAL=(135,143,154); OLIVE=(34,112,92);WIRE=(31,27,28); GARNET=(60,48,104)


def robot_mesh(j,pose,props,detail=True):
    m=Mesh(2)
    o,d,n,f,sh,el,wr,x,y,l1,u1,l2,u2,v=fk(j)
    # Working tips are tapered white wedges with a green inset on each side.
    width=props['width']
    for side in range(2):
        top,back,inward,face=pose[4*side:4*side+4]
        def pt(a,b,c):return top+a*back-b*inward+c*face
        def thick(a):return 4.5+a*.219
        outline=[(0,0),(0,2.65),(3.,thick(3)),(53.,thick(53)),(60.,15.),(61.,1.),(57.,0.)]
        m.extrude([pt(a,b,-width) for a,b in outline],face*(width*2),W)
        # The proximal mount sits slightly further out on the fixed side.
        mount=pt(76.,9.,0.)
        m.rounded_box(pt(66.,8.7,0.),back*13.,inward*8.5,face*(width+3.),W)
        m.cyl(mount-face*(width+3.),mount+face*(width+3.),9.3,W)
        if detail:
            for sign in (-1,1):
                s=sign*(width+.16)
                m.poly([pt(4.5,2.2,s),pt(54.,1.10,s),pt(52.,thick(52.)-.4,s)],OLIVE)
                for a in (70.,79.):
                    for b in (4.6,13.3):
                        c=pt(a,b,sign*(width+3.03))
                        m.cyl(c-face*sign*.4,c+face*.54*sign,2.05,METAL,9)
                        m.cyl(c+face*.55*sign,c+face*.6*sign,.94,DARK,6)
    # Servo including its printed bracket, wrist, and the roll motor.
    pivot=o-71.*d+19.*n
    m.rounded_box(o-71.*d+7.*n,15.*d,29.*n,9.65*f,BLACK,3.)
    m.rounded_box(o-74.*d-24.*n,18.2*d,10.8*n,15.*f,W,3.)
    m.rounded_box(o-89.*d+1.5*n,3.*d,35.*n,14.*f,W)
    m.rounded_box(o-112.*d,19.*d,16.*n,17.5*f,W)
    m.rounded_box(o-112.*d,16.1*d,13.*n,18.1*f,BLACK,3.)
    m.rounded_box(o-115.*d,11.*d,16.55*n,11.7*f,BLACK)
    m.cyl(o-139.*d,o-128.*d,14.,EDGE)
    m.rounded_box(o-144.*d,9.*d,18.5*n,17.*f,W)
    # Hinged wrist, structural links, side plates, pivot shafts.
    def joint(c,r,half):
        m.cyl(c-half*y,c+half*y,r,W,16)
        if detail:
            for sg in (-1,1):
                center=c+sg*half*y
                m.cyl(center,center+sg*y*2,r*.58,EDGE)
                m.cyl(center+sg*y*2,center+sg*y*2.4,r*.18,METAL)
                for ca,sa in circle(6):
                    off=(x*ca+Z*sa)*r*.65
                    m.cyl(center+off,center+off+sg*y*2.25,1.45,DARK,6)
    def link(a,b,minor):
        mid=(a+b)/2.;axis=unit(b-a);w=unit(np.cross(y,axis))
        half=np.linalg.norm(b-a)*.5
        m.box(mid,y*14.5,w*minor,axis*(half-11.),W)
        m.box(mid,y*14.76,w*(minor*.43),axis*(half-28.),EDGE)
        for sign in (-1.,1.):
            m.box(a+axis*16+sign*y*17.,axis*20,w*14.,y*3.,W)
            m.box(b-axis*17+sign*y*17.,axis*21,w*14.,y*3.,W)
        m.box(b-axis*23.,15.*y,12.*axis,(minor+1.2)*w,BLACK)
    link(el,wr,13.);link(sh,el,14.8)
    joint(el,18.8,21.);joint(wr,17.,21.)
    m.box(wr+15.*d,17.*d,13.8*y,13.7*v,EDGE)
    joint(sh,20.,22.)
    # Rotating shoulder and clamped base with cable outlets.
    foot=np.array([45.2,0.,0.])
    m.cyl(foot+43.*Z,foot+73.*Z,28.,W)
    m.cyl(foot+67.*Z,foot+76.*Z,26.,BLACK)
    m.rounded_box(foot+Z*76.+x*12.,39.*x,24.*y,12.*Z,W,3.)
    m.rounded_box(sh-Z*16.,22.*x,17.*y,23.*Z,W,3.)
    m.rounded_box(sh-13.*Z,13.*x,17.5*y,13.*Z,BLACK)
    m.rounded_box(foot+Z*8.,X*50.,Y*55.,Z*7.8,W,5.)
    m.rounded_box(foot+Z*34.,X*34.,Y*34.,Z*22.,W,5.)
    m.rounded_box(foot+Z*30.,X*15.,Y*34.6,Z*12.,BLACK,2.5)
    m.rounded_box(foot+X*47.+Z*31.,X*16.,Y*24.,Z*20.,W,2.5)
    m.rounded_box(foot+X*68.+Z*33.,X*8.,Y*18.,Z*12.,BLACK)
    m.rounded_box(foot+X*71.+Z*19.,X*5.,Y*21.,Z*4.,(83,131,62))
    if detail:
        for sg in (-1,1):
            m.cyl(o-72.*d-35.3*n+8.*f*sg,o-72.*d-35.8*n+8.*f*sg,3.2,METAL)
            m.cyl(o-73.*d-24.5*n+sg*14*f,o-73.*d-24.5*n+sg*15.4*f,5.9,(121,155,183))
            for i in range(3):
                a=foot+Z*(37.+i*4.3)+sg*24.5*Y+47*X
                m.box(a,X*12.5,Y*1.,Z*1.3,(106,153,196))
                for iz in (-1,1):
                    u=foot+(26.+i*7.5)*x+sg*24.3*y+(76.+iz*4.)*Z
                    m.cyl(u,u+y*.65*sg,1.63,(62,61,57),7)
            for i in (0,1):
                a=o-(65.+14*i)*d-23*n+sg*15*f
                m.cyl(a,a+sg*.8*f,1.9,(94,100,107),10)
        for i in (-1.,1.):
            a=foot+Y*42.*i+X*36.
            m.rounded_box(a+Z*5.,X*11.,Y*13.,Z*5.,(62,120,41))
            m.rounded_box(a+Z*10.,X*8.,Y*5.,Z*8.,(54,130,34))
            m.cyl(a+17.5*Z,a+18.*Z,2.45,METAL)
            p=foot+X*76+Y*i*11+Z*21
            m.cyl(p,p+4.*X,5.2,EDGE)
            m.cyl(p+4*X,p+4.5*X,3.6,(48,105,44))
        # Cable looms along the links, and paired signal leads to the finger.
        for disp,col in ((0,WIRE),(2.1,GARNET)):
            m.tube(smoothed(np.array([pivot-9.*n-(12+disp)*f, o-80*d+1*n-(17.+disp)*f,
                o-103.*d+18*n-(23.+disp)*f,o-126*d+16*n-(23.+disp)*f,wr+17*d-20*y,wr-14*y])),1.42,col,7)
            m.tube(smoothed(np.array([wr-19*y+8*v,(wr+el)*.5-16*y+17*u2,
                el-22*y+20*u2,el-28*y,(el+sh)*.5-23*y+17*u1,sh-22*y+8*Z,sh-32*y-16*Z,
                foot+41*X-36*Y+42*Z,foot+55*X-17*Y+32*Z])+disp*Z),1.9,col,7)
        m.tube(smoothed(np.array([foot+73*X+39*Z,foot+49*X-22*Y+54*Z,foot-11*X-65*Y+60*Z,foot-55*X-85*Y+44*Z,foot-135*X-130*Y+12*Z,foot-245*X-250*Y+4*Z,foot-550*X-250*Y+4*Z])),2.5,WIRE,8)
    return m.finish()


class Surface:
    def __init__(self,camera,scale=1,color=True):
        self.cam=camera;self.scale=scale
        self.params=np.r_[camera.C,camera.R.ravel(),camera.f*scale,(camera.c+.5)*scale-.5,camera.dist[:2]]
        self.z=np.zeros((480*scale,640*scale),dtype=np.float32)
        self.id=np.zeros(self.z.shape,dtype=np.uint8)
        self.rgb=np.zeros(self.z.shape+(3,),dtype=np.uint8)
        self.color=color
        self.function=library().draw
        self.function.restype=None
        self.function.argtypes=[ct.c_int]*4+[ct.c_void_p]*8+[ct.c_int]

    def clear(self):
        self.id.fill(0);self.z.fill(0)

    def draw(self,data):
        arr=(*data,self.params,self.z,self.id,self.rgb)
        self.function(len(data[0]),len(data[2]),self.id.shape[1],self.id.shape[0],
                      *(v.ctypes.data for v in arr),int(self.color))
