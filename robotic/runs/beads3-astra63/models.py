"""Procedural robot model. Local coordinates are in mm, colors are RGB."""
from functools import lru_cache
import numpy as np
from scene import BASE, FLOOR, FRAME, CAM, unit, Rotation

BLACK=(19,24,34)
HOUSING=(25,31,43)
RUBBER=(10,13,21)
TRIM=(36,47,63)
STEEL=(155,169,180)
WHITE=(255,255,252)
YELLOW=(255,221,25)
Z=np.array([0.,0.,1.]);X=np.array([1.,0.,0.]);Y=np.array([0.,1.,0.]);ZERO=Z*0

def frame(z,x=None):
    z=unit(np.asarray(z))
    if x is None:x=X if abs(z[0])<.85 else Y
    y=unit(np.cross(z,x))
    return np.stack([np.cross(y,z),y,z],axis=1)

@lru_cache(None)
def rings(n):
    angle=np.arange(n)*2*np.pi/n
    return np.column_stack((np.cos(angle),np.sin(angle),np.zeros(n)))

@lru_cache(None)
def strips(rows,cols):
    i=np.arange(rows*cols).reshape(rows,cols)
    l=np.roll(i,-1,axis=1)
    return np.stack([i[:-1],l[:-1],l[1:],l[1:],i[1:],i[:-1]],axis=2).reshape(-1,3)

@lru_cache(None)
def quads(n):
    return (np.arange(n)[:,None]*4+np.array([0,1,2,2,3,0])).reshape(-1,3)

class Mesh:
    def __init__(self):
        self.offset=0;self.p=[];self.faces=[]

    def add(self,p,n,faces,col,mat=1,spec=70.):
        v=np.empty((np.size(p)//3,11),'f')
        v[:,:3]=np.reshape(p,(-1,3));v[:,3:6]=np.reshape(n,(-1,3));v[:,6:9]=np.reshape(col,(-1,3));v[:,9]=spec;v[:,10]=mat
        self.faces.append(np.asarray(faces,np.int32)+self.offset);self.p.append(v);self.offset+=len(v)

    def panels(self,q,col,mat=1,spec=70.):
        q=np.reshape(q,(-1,4,3));n=unit(np.cross(q[:,1]-q[:,0],q[:,3]-q[:,0]))
        self.add(q,np.repeat(n,4,axis=0),quads(len(q)),col,mat,spec)

    def face(self,q,col,mat=1,spec=70.):
        q=np.asarray(q);n=unit(np.cross(q[1]-q[0],q[-1]-q[0]));f=np.stack([np.zeros(len(q)-2),np.arange(1,len(q)-1),np.arange(2,len(q))],1)
        self.add(q,n,f,col,mat,spec)

    def shell(self,q,col,mat=1,spec=70.,closed=True):
        q=np.asarray(q);r=np.roll(q,-1,1)
        self.panels(np.stack((q[:-1],r[:-1],r[1:],q[1:]),axis=2),col,mat,spec)
        if closed:
            self.face(q[0],col,mat,spec);self.face(q[-1],col,mat,spec)

    def box(self,center,dims,col,mat=1,spec=70.,rot=None):
        # rectangular cross section
        q=np.array([[-1,-1,-1],[-1,1,-1],[1,1,-1],[1,-1,-1],[-1,-1,1],[-1,1,1],[1,1,1],[1,-1,1]],float)*dims*.5
        if rot is not None:q=q@rot.T
        self.shell((q+center).reshape(2,4,3),col,mat,spec)

    def lathe(self,p,axis,profile,col,mat=1,spec=70.,n=20,caps=True):
        R=frame(axis);prof=np.asarray(profile);a=rings(n)@R.T;z=R[:,2]
        q=np.asarray(p)+(prof[:,0,None]*z)[:,None]+a[None]*prof[:,1,None,None]
        slope=np.gradient(prof,axis=0);norm=unit(a[None]*slope[:,0,None,None]-slope[:,1,None,None]*z)
        self.add(q,norm,strips(len(prof),n),col,mat,spec)
        if caps:
            self.face(q[0],col,mat,spec);self.face(q[-1],col,mat,spec)

    def cyl(self,p,q,r,col,mat=1,spec=70.,n=16,edge=0):
        d=np.array(q)-p;l=np.linalg.norm(d)
        if edge:
            e=min(edge,r*.5,l*.35);pr=[(0,r-e),(e,r),(l-e,r),(l,r-e)]
        else:pr=[(0,r),(l,r)]
        self.lathe(p,d,pr,col,mat,spec,n)

    def shaft(self,z0,z1,r,col=BLACK,mat=1,spec=75.,n=22,edge=.55):
        self.cyl(Z*z0,Z*z1,r,col,mat,spec,n,edge)

    def cable(self,ctrl,radius,col=RUBBER,n=8,steps=14):
        t=np.linspace(0,1,steps);u=1-t;p=np.stack([u**3,3*t*u*u,3*t*t*u,t**3],1)@np.asarray(ctrl)
        z=unit(np.gradient(p,axis=0));x=unit(np.cross(z,unit([.37,.64,.90])));y=np.cross(z,x)
        circle=rings(n);norm=x[:,None,:]*circle[None,:,0:1]+y[:,None,:]*circle[None,:,1:2]
        self.add(p[:,None,:]+norm*radius,norm,strips(steps,n),col,1,50.)

    def finish(self):
        return np.concatenate(self.p),np.concatenate(self.faces)

class Assembly:
    def __init__(self):
        self.points=[];self.faces=[];self.offset=0

    def place(self,mesh,pos=None,r=None):
        v,f=mesh
        if pos is not None:
            v=v.copy();v[:,:3]=v[:,:3]@r.T+pos;v[:,3:6]=v[:,3:6]@r.T
        self.points.append(v);self.faces.append(f+self.offset);self.offset+=len(v)

    def finish(self):
        return np.concatenate(self.points),np.concatenate(self.faces)


def finger_unit():
    m=Mesh()
    # motor at the end of the spherical wrist, with its circumferential seams
    m.lathe(ZERO,Z,[(-96,22),(-91,28),(-80,29),(-32,30),(-17,30),(-12,28),(-8,28),(-6,29),(5,29),(10,28),(25,28),(33,29),(66,30),(72,28)],BLACK,1,75.,28)
    for a,b,r,c in [(-64,-61,29.9,TRIM),(-40,-38.8,30.4,RUBBER),(-12,-10.6,28.6,RUBBER),(-1,2,30.1,TRIM),(4,6,29.7,RUBBER),(29,33,30.3,HOUSING),(70,75,29.,RUBBER),(75,79,26.,TRIM)]:m.shaft(a,b,r,c,1,72,24,.3)
    for j in range(10):
        d=rings(10)[j]
        m.cyl(d*29.-Z*24,d*30.5-Z*24,2.6,RUBBER,1,45,8)
        m.cyl(d*30.-Z*24,d*30.9-Z*24,1.6,(105,105,105),2,40,8)
        m.cyl(d*29.5+Z*17,d*30.1+Z*17,1.6,TRIM,1,66,8)
    # black transverse gripper housing, with webbed wings and narrow end plates
    m.box([0,0,74],[49,64,40],BLACK,1,49)
    m.box([0,0,93],[45,55,16],RUBBER)
    for sign in [-1,1]:
        m.box([0,sign*78,61],[27,5,27],BLACK,1,58)
        pl=np.array([[24,31,41],[44,27,34],[74,19,29],[77,19,30]])
        cross=np.array([[1,0,1],[1,0,-1],[-1,0,-1],[-1,0,1]])
        surf=cross[None,:,:]*np.stack([pl[:,1]*.5,pl[:,1]*0,pl[:,2]*.37],1)[:,None,:]+np.stack([pl[:,1]*0,sign*pl[:,0],53+pl[:,0]*.09],1)[:,None,:]
        m.shell(surf,HOUSING,1,57)
        for side in [-1,1]:
            for h in [43,60,75]:m.cyl([side*16,sign*28,h],[side*12,sign*77,60+(h-58)*.65],2.2,(75,81,94),1,120,7)
        m.box([0,sign*17,100],[35,13,23],RUBBER)
        m.box([0,sign*13,112],[23,9,19],BLACK)
        m.cyl([21,sign*20,82],[26,sign*20,82],3.6,STEEL,2,50,9)
    # camera mount, white sensor and optical ports. Local -x is above the palm in the image.
    m.box([-36,0,23],[24,34,35],TRIM)
    m.cyl([-47,0,50],[-47,0,24],14,RUBBER,1,50)
    m.box([-66,0,57],[27,30,26],WHITE,3,11)
    m.box([-78,0,49],[52,28,36],(245,246,248),3,22)
    for s in [-1,1]:m.cyl([-104,0,31],[-104,0,67],13.8,WHITE,3,18,18,2)
    m.cyl([-62,0,31],[-62,0,67],13.8,WHITE,3,18,18,2)
    m.box([-83,0,67],[55,25,2],(35,40,49))
    for xx in [-101,-87,-64]:
        m.cyl([xx,0,67],[xx,0,69],5.6,BLACK,1,106,12)
        m.cyl([xx,0,69],[xx,0,69.4],3.4,(30,49,78),2,110,12)
    for s in [-1,1]:
        m.box([-96,s*14.25,49],[5,1,36],BLACK)
        for xx in [-63,-68]:m.cyl([xx,s*13.6,43],[xx,s*14.4,43],1.65,(95,97,109),1,30,8)
    m.box([-96,0,30.9],[5,29,2.2],RUBBER)
    m.cable([[-83,2,33],[-90,9,-15],[-20,-55,-92],[-8,-26,-30]],2.25,BLACK,8,23)
    m.cable([[21,-14,-8],[35,-37,9],[38,-47,-66],[15,-23,-87]],2.05,RUBBER,8,15)
    # tape wrapping the brush grip
    m.box([0.,0.,127],[26.,16.,55.],YELLOW,3,28.)
    m.lathe(ZERO,Z,[(94,23),(100,28),(115,26),(135,23),(148,18),(157,12)],YELLOW,3,38.,18)
    for h in [103,111,118,127,139,146]:
        r=np.interp(h,[94,100,115,135,148],[23,28,26,23,18]);axis=unit([.11,.14,1.])
        m.cyl(Z*(h-2)-axis*1.5,Z*(h-2)+axis*1.5,r+.65,(246,201,21),0,57,18,.3)
    # small yellow caution label with black diagonal hatching
    m.box([-4,-29.5,-45],[23,.6,24],(231,176,61),0,14.)
    for t in range(-9,12,5):m.box([t-4,-30,-45],[1.7,.8,16],BLACK)
    return m.finish()

def paint_brush(arm):
    # Flared wooden handle and crimped metal ferrule
    v=arm.wide;w=arm.thin;h=arm.neck;t=arm.tip
    def section(z,width,thick):
        ctr=h+(t-h)*((z-h[2])/(t[2]-h[2]))
        return ctr+np.array([-1.,-1.,1.,1.])[:,None]*v*(width*.5)+np.array([1.,-1.,-1.,1.])[:,None]*w*(thick*.5)
    m=Mesh()
    sections=np.array([section(*p) for p in [(142,19,12),(155,20,14),(163,20,13),(174,23,12),(181,26,11),(189,33,10.5),(195,44,10.5),(201,59,11),(205,75,11),(207,85,11),(209,93,11),(214,94,11)]])
    # Wood is slightly warm. The metal band reflects the blue mat.
    m.shell(sections,(255,248,235),3,15.)
    for x,y,thick,col in [(211,213,12.9,(210,229,237)),(213,236,12.,(204,224,238)),(217,219,13.3,(218,236,252)),(227,229,13.3,(239,249,255)),(234,236,12.7,(172,192,209))]:
        m.shell([section(x,95,thick),section(y,95,thick)],col,2,124.)
    for sign in [-1,1]:
        for d in np.linspace(-40,40,9):
            for z0 in [214,224,231]:
                a=section(z0,95,12).mean(0)+v*d+w*(sign*6.02)
                m.cyl(a,a+w*sign*.86,1.65,(217,221,234),2,81.,7)
    return m.finish()

class Fibres:
    def __init__(self,arm):
        self.arm=arm;S=arm.brush();self.root=arm.sections([235],[94],[11.8])[:,0];self.tips=S[:,-1]
        self.n=88
        rng=np.random.default_rng(475+arm.side);self.jitter=rng.normal(size=(self.n+1,3))*[.9,.94,1.53];self.jitter[[0,-1]]=0
        self.brightness=rng.uniform(.93,1.048,(self.n,1,1))
        self.color=np.array([255,245,204] if arm.side else [255,254,255],float)
        self.t=np.linspace(0,1,self.n+1)[:,None]

    def mesh(self,k):
        r=self.root[k];t=self.tips[k];m=Mesh();brightness=self.brightness
        for s,(a,b) in enumerate([(0,3),(1,2)]):
            p0=r[a]+(r[b]-r[a])*self.t;p1=t[a]+(t[b]-t[a])*self.t+self.jitter
            p1[:,2]=np.maximum(p1[:,2],FLOOR)
            delta=p1-p0;lin=np.linspace(0.,1.,4)[None,:,None];w=lin*lin
            unbent=self.arm.r[k]@(self.arm.tip-self.arm.neck);unbent=unit(unbent)
            curve=(delta-unbent[None,:]*np.linalg.norm(delta,axis=1,keepdims=True))*.4
            p=p0[:,None,:]+delta[:,None,:]*lin+curve[:,None,:]*(w-lin)
            panel=np.stack([p[:-1,:-1],p[1:,:-1],p[1:,1:],p[:-1,1:]],axis=2)
            rgb=self.color*brightness;scaled=rgb[:,None,:,:]*np.array([.94,1.02,1.055])[None,:,None,None]
            m.panels(panel,np.repeat(scaled,4,2),3,15.)
        m.panels([r[0],r[1],t[1],t[0]],self.color*.93,3,11.)
        m.panels([r[2],r[3],t[3],t[2]],self.color*.93,3,11.)
        m.face(t,self.color*.89,3,17.)
        return m.finish()


def robot_base():
    m=Mesh()
    m.box([0,-12,-2],[184,138,8],(76,86,101),1,128.)
    m.box([0,-12,2],[168,126,1],(60,71,87),1,80.)
    for i in (-76,-34,0,34,76):
        for sign in [-1,1]:
            m.cyl([i,-12+sign*51.,2.2],[i,-12+sign*51.,4],6,RUBBER,1,75.,12)
            m.cyl([i,-12+sign*51.,4],[i,-12+sign*51.,5.4],3.6,TRIM,1,116,6)
    m.shaft(2,12,75,BLACK,1,70.,32,2.)
    for d in rings(8):
        m.cyl(d*66+Z*12,d*66+Z*17,4.,STEEL,2,50,10)
        m.cyl(d*66+Z*17,d*66+Z*17.4,2.,BLACK,1,30,6)
    m.lathe(ZERO,Z,[(11,62),(17,61),(18,60),(23,57),(68,55),(75,50),(82,49)],HOUSING,1,86.,36)
    m.shaft(14,17,62,TRIM);m.shaft(36,39,57,BLACK);m.shaft(75,80,50,RUBBER)
    for i in (-1,1):m.box([i*53,0,51],[5,12,19],TRIM)
    return m.finish()


def revolute(r,w):
    m=Mesh();m.cyl(-Y*w,Y*w,r,BLACK,1,79.,28,5.)
    for sign in (-1,1):
        d=Y*sign
        m.cyl(d*(w-3),d*(w+3),r*.90,TRIM,1,80.,26,1.)
        m.cyl(d*(w+3),d*(w+6),r*.80,HOUSING,1,60.,22,1.)
        m.cyl(d*(w+6),d*(w+6.5),r*.62,BLACK,1,74.,20)
        for pt in rings(8):
            p=np.array([pt[0],0,pt[1]])*(r*.72);m.cyl(p+d*(w+6),p+d*(w+7.2),2.5,(112,120,124),2,54.,7)
    return m.finish()


def upper():
    m=Mesh();m.lathe(ZERO,Z,[(0,43),(49,42),(64,35),(72,33),(208,31),(217,35),(230,37),(281,38)],HOUSING,1,95.,26)
    m.shaft(57,62,40.,BLACK);m.shaft(218,225,37,TRIM);m.shaft(70,74,34,TRIM)
    for s in [-1,1]:
        m.box([0,s*30.,142],[25,7,152],BLACK)
        m.box([0,s*34.,142],[18,1,110],TRIM)
        for z in [80,198]:m.cyl([0,s*33,z],[0,s*35,z],3,STEEL,2,80.,8)
    m.cable([[26,0,23],[67,0,6],[50,-1,159],[32,-5,200]],5.,BLACK,10,17)
    return m.finish()


def lower():
    m=Mesh()
    m.lathe(ZERO,Z,[(0,36),(35,36),(46,33),(56,29),(151,27),(157,26),(210,24),(232,28),(252,28)],HOUSING,1,84.,24)
    m.shaft(44,50,34,TRIM);m.shaft(135,143,28,BLACK);m.shaft(152,158,28,TRIM);m.shaft(185,203,26,BLACK)
    m.box([0,26,91],[22,9,78],BLACK)
    for a in [60,111]:m.cyl([0,28,a],[0,31,a],2.,STEEL,2,66,8)
    m.cable([[3,19,108],[36,28,125],[45,44,204],[15,15,230]],3.5,BLACK,8,15)
    return m.finish()


def project_kinematics(arm):
    # Shoulder-to-elbow vector from joint data, wrist center recovered
    # directly from the recorded flange. An orthonormal frame for each link.
    origin=np.array([*BASE[arm.side][:2],0]);shoulder=origin+Z*123.
    q=arm.joints;theta=3.005-q[:,1];t=q[:,0]
    x=np.stack([np.cos(t),np.sin(t),0*t],axis=1)@arm.base.T
    upperlink=(np.cos(theta)[:,None]*x+np.sin(theta)[:,None]*Z)
    elbow=shoulder+285.1*upperlink;wrist=arm.p-arm.r[:,:,2]*91.
    f1=np.cross(np.cross(Z,x),upperlink);f2=unit(np.cross(np.cross(Z,x),wrist-elbow))
    J=arm.r@Rotation.from_euler('z',-q[:,5:6]).as_matrix()
    shoulder_frame=np.stack([x,np.cross(Z,x),np.broadcast_to(Z,x.shape)],axis=2)
    return origin,shoulder,elbow,wrist,shoulder_frame,np.stack([f1,np.cross(Z,x),upperlink],axis=2),np.stack([f2,np.cross(Z,x),unit(wrist-elbow)],axis=2),J

class Robot:
    def __init__(self,motion):
        self.arms=motion.arms
        self.effector=finger_unit();self.brush=[paint_brush(a) for a in self.arms];self.hair=[Fibres(a) for a in self.arms]
        self.pivots=[revolute(53,53),revolute(40,43),revolute(29,30)]
        self.upper=upper();self.lower=lower();self.base=robot_base()
        self.links=[project_kinematics(a) for a in self.arms]
        self.base_triangles=len(self.base[1])*len(self.arms)

    def frame(self,k,complete=True):
        group=Assembly()
        if complete:
            for i,a in enumerate(self.arms):
                group.place(self.base,self.links[i][0],Rotation.from_rotvec([0.,0.,BASE[i][2]]).as_matrix())
        for i,a in enumerate(self.arms):
            o,s,e,w,R,B,C,J=self.links[i]
            if complete:
                group.place(self.pivots[0],s,R[k]);group.place(self.upper,s,B[k])
                group.place(self.pivots[1],e[k],R[k]);group.place(self.lower,e[k],C[k]);group.place(self.pivots[2],w[k],J[k])
            group.place(self.effector,a.p[k],a.r[k]);group.place(self.brush[i],a.p[k],a.r[k]);group.place(self.hair[i].mesh(k))
        return group.finish()
