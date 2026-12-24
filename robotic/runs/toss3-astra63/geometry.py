"""Procedural joint-local meshes. Profile coordinates are in mm; colors are BGR."""
import numpy as np
from scipy.interpolate import CubicSpline
from scene import KIN

# diffuse color / specular strength and exponent / emissive fraction
RUBY, BLUE, RED, BLACK, STEEL, HOLE, CABLE, SILVER, LIGHT, CUBE, TARGET, NAVY, WHITE, GASKET, GREY = range(15)
MATERIALS = np.array([
    [4, 3, 137, 22, 38, .0], [97,34,4,35,32,0], [6,4,157,32,36,0],
    [20,20,20,23,28,.0], [101,116,125,139,24,.05], [11,9,10,3,15,0],
    [24,14,72,28,14,0], [125,132,143,118,14,0], [16,19,247,25,4,.85],
    [1,2,157,22,21,0], [11,13,15,14,18,0], [69,23,5,29,24,0],
    [167,168,174,48,23,.07], [32,34,40,12,28,0], [41,40,40,29,16,0]],np.float32)


def unit(a):
    return a / np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-10)


def orient(n):
    n = unit(np.array(n,float))
    u = unit(np.cross([0.,0.,1.] if abs(n[2])<.9 else [0.,1.,0.],n))
    return u,np.cross(n,u),n


def rectangle(w,h,r=0.,res=4):
    if not r:
        return np.array([[w,-h],[w,h],[-w,h],[-w,-h]],float)
    r=min(w*.99,h*.99,r)
    theta = (np.linspace(0,np.pi/2,res)[None,:]+np.arange(4)[:,None]*np.pi/2)
    points = r*np.stack((np.cos(theta),np.sin(theta)),axis=-1)
    points += np.array([[w-r,h-r],[-w+r,h-r],[-w+r,-h+r],[w-r,-h+r]])[:,None,:]
    return points.reshape(-1,2)


class Geometry:
    def __init__(self, sizes, k=KIN):
        self.keys = []
        self.verts = []
        self.parts = []
        self.faces = []
        self.count = 0
        self.new_part('red', 1)
        self.box([0,0,0], [sizes[0]]*3, CUBE, bevel=.38, radius=.5)
        if len(sizes)>1:
            self.new_part('black', 2)
            self.box([0,0,0], [sizes[1]]*3, TARGET, bevel=.33, radius=.4)
        self.new_part('tablebase')
        self.base()
        self.links()
        self.wrist()
        self.fingers(k)
        self.wiring()
        self.verts = np.ascontiguousarray(np.concatenate(self.verts),np.float32)
        self.faces = np.array(self.faces, np.int32)
        self.parts = np.asarray(self.parts,np.int32)

    def new_part(self, key, obj=3):
        self.keys.append(key)
        self.ID = obj
        self.part = len(self.keys)-1

    def add(self, xyz, normals):
        i=self.count
        self.verts.append(np.hstack((xyz,normals)))
        self.parts.extend([self.part]*len(xyz))
        self.count+=len(xyz)
        return i

    def strip(self,a,b,n,c):
        for i in range(n):
            j=(i+1)%n
            self.faces.append((a+i,b+i,b+j,c,self.ID))
            self.faces.append((a+i,a+j,b+j,c,self.ID))

    def panel(self, p, normal, c):
        start=self.add(p,np.broadcast_to(normal,np.shape(p)))
        for i in range(1,len(p)-1):
            self.faces.append((start,start+i,start+i+1,c,self.ID))

    def solid(self, p, axis, length, c, bevel=0., smooth=False, endcolor=None):
        # Sweep a convex planar polygon and chamfer the two rims.
        n=len(p)
        r=np.roll(p,-1,axis=0)-p
        normals=unit(np.cross(r,axis))
        if ((p-p.mean(0))*normals).sum()<0:
            normals *= -1
        pn=unit(normals+np.roll(normals,1,0))
        inset=bevel*pn/np.maximum((pn*normals).sum(1,keepdims=True),.5)
        d=axis*(length*.5)
        self.panel(p-inset-d, -axis, c if endcolor is None else endcolor)
        self.panel(p-inset+d, axis, c if endcolor is None else endcolor)
        e=axis*(length*.5-bevel)
        if smooth:
            a=self.add(p-e,pn);b=self.add(p+e,pn);self.strip(a,b,n,c)
        else:
            for i in range(n):
                j=(i+1)%n
                self.panel(np.array([p[i]-e,p[j]-e,p[j]+e,p[i]+e]), normals[i], c)
        if bevel:
            for side in (-1,1):
                a=self.add(p-inset+side*d,unit(pn*.40+side*axis))
                b=self.add(p+side*e,unit(pn+side*.40*axis))
                self.strip(a,b,n,c)

    def profile(self,xz,y,thick,c,bevel=.0):
        p=np.insert(np.array(xz,float),1,y,axis=1)
        self.solid(p,np.array([0.,1.,0.]),thick,c,bevel)

    def box(self,center,dim,c,bevel=.65,radius=1.5,ang=0.):
        x,y,z=dim
        pts=rectangle(x*.5,z*.5,radius,4 if radius>1.6 else 3)
        if ang:
            co,si=np.cos(ang),np.sin(ang)
            pts=pts@np.array([[co,si],[-si,co]])
        p=np.insert(pts,1,0,axis=1)+center
        self.solid(p,np.array([0.,1.,0.]),y,c,min(bevel,min(dim)*.21))

    def cylinder(self, center, rad, length, c, axis=(0,1,0), bevel=.3, n=18, endcolor=None):
        u,v,t=orient(axis)
        th=np.arange(n)*2*np.pi/n
        p=center+rad*(np.cos(th[:,None])*u+np.sin(th[:,None])*v)
        self.solid(p,t,length,c,min(bevel,.35*length,.32*rad),True,endcolor)

    def fastener(self,x,y,z,r=1.45,side=-1,bright=False):
        self.cylinder([x,y,z],r,.85,STEEL if bright else GASKET,bevel=.2,n=10)
        self.cylinder([x,y+side*.48,z],r*.47,.2,HOLE,bevel=0,n=6)

    def bearing(self,x,y,z,rad=13.,color=RUBY,bright=False,side=-1):
        self.cylinder([x,y,z],rad,5.7,color,bevel=1.,n=28)
        self.cylinder([x,y+side*2.9,z],rad*.83,.38,color,bevel=.12,n=22)
        for dx,dz in [(-1,-1),(-1,1),(1,-1),(1,1)]:
            self.fastener(x+.382*rad*dx,y+side*3.27,z+.382*rad*dz,1.55,side,bright)

    def tube(self, points, radius, c, segments=22, sides=7):
        # Spline tube, with a frame transported along it
        points=np.array(points,float)
        x=np.r_[0.,np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()]
        spline=CubicSpline(x,points,bc_type='natural')
        t=np.linspace(0,x[-1],segments+1)
        p=spline(t);a=unit(spline(t,1))
        norm=orient(a[0])[0]
        phase=np.arange(sides)[:,None]*(2*np.pi/sides)
        co,si=np.cos(phase),np.sin(phase)
        for j,d in enumerate(a):
            norm=unit(norm-d*(norm@d))
            N=norm*co+np.cross(d,norm)*si
            nxt=self.add(p[j]+radius*N,N)
            if j:self.strip(prev,nxt,sides,c)
            prev=nxt

    def base(self):
        self.box([42,0,4],[78,83,8],NAVY,1.2,2.)
        for x in (11,73):
            for y in (-35,35):
                self.cylinder([x,y,8],3,1.5,STEEL,(0,0,1),n=12)
                self.cylinder([x,y,9],1.45,.9,HOLE,(0,0,1),n=6)
        self.box([43.,0,20.5],[64,56,27],RUBY,2.,4.)
        self.box([42.,-28.,23],[40,3,17],BLACK,1.,2.)
        self.cylinder([45,0,38],27.,10,BLUE,(0,0,1),n=30)
        self.cylinder([45,0,45],20.,6,BLACK,(0,0,1),n=30)
        self.tube([[10,7,19],[0,7,8],[-28,12,3],[-83,5,3],[-140,-10,3],[-280,-35,3]],2.,BLACK)
        self.new_part('base')
        self.cylinder([-30.6,0,-71],25,9,RUBY,(0,0,1),n=26)
        self.profile([(-53,-72),(-7,-72),(11,-13),(-28,-13)],0,39,BLUE,1.6)
        self.box([-16,0,-18],[56,39,42],RUBY,2,6)
        self.box([-14,0,-5],[51,33,38],BLACK,2,5)
        self.cylinder([0,0,0],17,42,BLUE,bevel=1.)

    def links(self):
        self.new_part('upper')
        x,z=112.57,-28.
        ang=np.arctan2(z,x)
        self.box([x/2,0,z/2],[119,27,27],RUBY,1.5,5.,ang)
        self.box([x/2+1.,0,z/2+10],[100,29,6.4],BLUE,1.,2.,ang)
        self.box([x/2,0,z/2-9],[92,28,5.],RED,1.,2.,ang)
        for y in (-22,22):
            sign=np.sign(y)
            self.box([11,y,-2.5],[49,5.,32],RUBY,1.,11.,ang)
            self.bearing(0,y+2.7*sign,0,14,RED,False,sign)
            self.box([94,y,-24],[56,5,32],RUBY,1.,8.,ang)
            self.bearing(x,y+2*sign,z,13,RUBY,True,sign)
        self.box([101,0,-25],[51,38,35],NAVY,1.6,7,ang)
        self.box([106,0,-26],[43,40,31],BLACK,1.2,6,ang)
        self.cylinder([x,0,z],15,44,BLUE,bevel=1)
        self.box([24,0,-6],[10,42,33],BLUE,1,2,ang)
        self.new_part('fore')
        self.cylinder([0,0,0],15,27,RUBY,bevel=1.)
        self.box([46,0,1.8],[108,25,21],RED,1.5,6,.039)
        self.box([45,0,10.4],[108,26,5.8],BLUE,1,2.5,.039)
        self.box([44,0,-7.6],[96,23,4.2],RED,.9,2,.039)
        self.box([97,0,4],[11,35,34],BLUE,1.2,3,.039)
        self.box([116,0,4],[31,36,33],RUBY,1,5,.039)
        self.box([128,0,5.2],[42,37,29],BLACK,1.3,9,.039)
        self.cylinder([134.9,0,5.2],15,39,BLACK,bevel=1.3)
        self.cylinder([142.9,0,5.2],10.3,28,BLUE,bevel=1.)
        for s in (-1,1):
            self.box([112,s*17.6,4],[23,5,31],RUBY,.8,3,.039)
            for dz in (-9,9): self.fastener(108,s*20,4+dz,1.25,s)
        self.cylinder([147.2,-19.7,4.5],1.4,1.6,LIGHT,n=10)

    def wrist(self):
        self.new_part('roll')
        self.box([0,0,-40],[35,35,43],RED,1.,5.)
        self.box([0,0,-42],[26,37,34],BLACK,1.2,5.)
        self.box([-.4,-18.9,-42],[24,2,30],HOLE,.35,4.)
        self.cylinder([17.5,0,-42],15.9,6.5,BLUE,(1,0,0),1.5,26)
        self.box([0,0,-60],[35,34,5],RUBY,.9,1.)
        self.cylinder([0,0,-64],12.5,7,BLACK,(0,0,1),.5)
        for s in (-1,1):
            self.profile([(-11,1),(11,1),(10,-15),(17,-24),(-17,-24),(-10,-15)],s*18,4.,RUBY,.7)
            self.bearing(0,s*20.4,0,13.3,RED,False,s)
        self.new_part('hand')
        self.cylinder([0,0,-68],15.,6,BLUE,(0,0,1),.7)
        self.box([0,0,-80],[66,29,24],NAVY,1.6,4.)
        self.box([1,0,-70],[68,34,5.8],BLUE,.8,2.)
        self.box([15.5,0,-87.8],[40,34,27],BLACK,1.2,5.)
        self.box([-8,0,-88],[15.,34,23],NAVY,1.,3.)
        self.box([4,0,-96],[33,32,6],GASKET,.65,1.5)
        self.cylinder([21.5,0,-89.1],11.,35.5,HOLE)
        self.box([31,0,-83],[8,26,17],BLACK,1.2,3)
        for s in (-1,1):
            self.fastener(4,s*17,-93,1.7,s,True)
            self.fastener(4,s*17,-86,1.2,s)

    def fingers(self,k):
        # Red outer rib, blue stiffener, raised ridges on the inner pads.
        xl=k['center']-k['gap']*.5
        xr=k['center']+k['gap']*.5-k['jaw_pivot']
        end=k['pad_end'];bot=end-89.1
        self.profile([(-36,-68),(-18,-68),(-16,-154),(-21,-145),(-36,-102)],0,33,RUBY,1.)
        self.profile([(-20,-68),(-10,-68),(xl-1.8,-99),(xl-2.5,-end+6),
                      (xl-7,-end+5),(-18,-153),(-20,-102)],0,19,NAVY,.8)
        self.profile([(-20,-68),(-9,-68),(-9,-98),(-19,-103)],0,31,NAVY,.9)
        self.new_part('jaw')
        self.profile([(-8,5),(8,6),(14,-7),(12,-47),(6,-65),(xr+2,-bot+6),
                      (xr+1,-bot+9),(-4,-23),(-8,-16)],0,19,RED,1.)
        for s in (-1,1):
            self.profile([(-9,4),(8,5),(11,-18),(6,-26),(-6,-22),(-10,-13)],s*15.2,4.6,RUBY,.65)
            self.bearing(0,s*17.1,0,10.5,RED,s<0,s)
        self.profile([(-4,-21),(11,-21),(12,-55),(2,-bot+4),(xr+1,-bot+4)],0,20,RED,.7)
        self.box([10,0,-10],[6,29,17],RUBY,1.,2.)
        for s,name in ((1,'padL'),(-1,'padR')):
            self.new_part(name)
            H,W=k['pad_len']*.5,k['pad_width']
            c=BLUE if s==1 else RUBY
            self.profile([(s*3,H),(-s*5,H),(-s*4,-H+8),(-s*1,-H+2),(s*2,-H+1)],0,W*.74,c,1.)
            self.box([s*2.50,0,0],[2.35,W*.81,2*H-1.65],NAVY,.55,1.)
            for t in np.linspace(-H+2.8,H-2,4):
                self.box([s*3.78,0,t],[.55,W*.8,2.2],BLUE,.1,.24)

    def wiring(self):
        self.new_part('roll')
        loop=np.array([[14,-5,-17],[20,-11,-19],[41,-13,-25],[47,-15,-40],
                       [42,-19,-53],[14,-20,-68],[8.5,-20,-82],[9,-16,-93]],float)
        for d,c in [([0,-.6,1],CABLE),([0,0,0],HOLE),([0,.2,-1],WHITE)]:
            self.tube(loop+d,.87,c,30)
        self.new_part('fore')
        self.box([32,-9,-9],[7,6,4],BLACK,.5,1.)
        self.tube([[118,-9,-7],[64,-9,-10],[32,-9,-10]],1.5,CABLE,10)
        self.new_part('upper')
        self.tube([[-6,9,-8],[-1,14,-21],[66,16,-35],[92,19,-42],[108,15,-31]],1.6,BLACK,16)
        self.new_part('base')
        self.tube([[-36,0,-70],[-55,15,-48],[-45,12,-12],[-12,14,7]],1.7,BLACK,16)
        # Each ring of the lead between the elbow and the upper arm is
        # transformed by a separate frame on a curved centerline.
        self.sections=16
        th=np.arange(8)*np.pi/4
        normals=np.column_stack([np.cos(th),np.sin(th),0*th])
        for i in range(self.sections+1):
            self.new_part('lead%d'%i)
            for j,c in enumerate([CABLE,HOLE]):
                a=self.add(normals*.96+[j*1.45-.72,0.,0.],normals)
                if i:self.strip(a-16,a,8,c)


def poses(geom,arm_frames,state):
    static = np.vstack([[0.,0.,0.],np.eye(3)])
    links = dict(arm_frames,tablebase=np.broadcast_to(static,(len(state),4,3)),red=state[:,0,:4])
    if state.shape[1]>1:links['black']=state[:,1,:4]
    elbow,upper=links['fore'],links['upper']
    a=elbow[:,0]+[32,-9,-10]@elbow[:,1:]
    b=upper[:,0]+[17,-21,-6]@upper[:,1:]
    # A slack cable hangs below the forearm, ending at a shoulder connector.
    m=a+[5,-12,-55]
    n=b+[6,-11,-30]
    side=np.broadcast_to([0.,1.,0.],a.shape)
    for i,t in enumerate(np.linspace(0,1,geom.sections+1)):
        u=1-t
        center=u**3*a+3*t*u*u*m+3*u*t*t*n+t**3*b
        tangent=unit(u*u*(m-a)+2*u*t*(n-m)+t*t*(b-n))
        x=unit(np.cross(tangent,side))
        links['lead%d'%i]=np.stack([center,x,np.cross(tangent,x),tangent],axis=1)
    return np.ascontiguousarray(np.stack([links[name] for name in geom.keys],axis=1),np.float32)
