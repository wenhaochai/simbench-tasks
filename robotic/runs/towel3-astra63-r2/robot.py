"""Procedural CAD for the two arms. Components are made in joint coordinates."""
import numpy as np
from functools import lru_cache

# Surface colors are RGB here, not OpenCV's channel order.
BLACK=(18,23,26)
RUBBER=(13,15,17)
JOINT=(16,20,23)
TRIM=(37,44,50)
WIRE=(25,28,31)
AL=(144,157,174)
STEEL=(67,78,85)
WHITE=(208,217,232)
CAP=(218,226,236)
LIGHT=(93,255,157)
I=np.eye(3)


def unit(v):
    return v / np.maximum(1.e-9,np.linalg.norm(v,axis=-1,keepdims=True))


@lru_cache(None)
def strips(l,n,cap):
    a=np.arange((l-1)*n,dtype=np.int32); b=np.where(a%n==n-1,a+1-n,a+1)
    faces=np.vstack([np.stack([a,b,a+n],1),np.stack([a+n,b,b+n],1)])
    if cap:
        a=np.arange(1,n-1,dtype=np.int32);f=np.stack([a*0,a,a+1],1)
        faces=np.vstack([faces,f[:,::-1],f+(l-1)*n])
    return faces


@lru_cache(None)
def circle(n):
    t=np.arange(n)*(np.pi*2/n)
    return np.column_stack([np.cos(t),np.sin(t)])


@lru_cache(None)
def rect(half1,half2,bevel):
    r=min(bevel,half1*.8,half2*.8)
    points=[]
    for i,(a,b) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
        for k in (0.,.5,1.) if r>1.3 else (0.,1.):
            t=np.pi/2*(k+i);points.append(((half1-r)*a+r*np.cos(t),(half2-r)*b+r*np.sin(t)))
    return np.array(points)


class Mesh:
    def __init__(self):
        self.v=[];self.f=[];self.rgb=[];self.n=0

    def add(self,p,f,color):
        p=p.reshape(-1,3);self.v.append(p);self.f.append(f+self.n);self.n+=len(p)
        self.rgb.append(np.broadcast_to(color,(len(f),3)))

    def result(self):
        return np.vstack(self.v),np.vstack(self.f),np.ascontiguousarray(np.vstack(self.rgb),np.float32)

    def box(self,c,axes,size,color=BLACK,b=1.6):
        # Rounded, with a highlight-catching chamfer on each cap.
        a,d,h=[w*.5 for w in size]; r=min(b,h*.6,a*.6,d*.6)
        ring=rect(a,d,r);n=len(ring)
        q=np.empty((4,n,3));q[:,:,0:2]=ring
        q[0,:,:2]*=[1-r*.62/a,1-r*.62/d];q[3,:,:2]=q[0,:,:2]
        q[:,:,2]=np.array([-h,-h+r*.7,h-r*.7,h])[:,None]
        self.add(q@axes.T+c,strips(4,n,True),color)

    def shaft(self,c,axis,r,height,color=BLACK,n=16):
        frame=perp(axis);ring=circle(n)@frame[:,:2].T
        m=min(1.5,height*.25,r*.25);h=height*.5
        q=np.array([r-m,r,r,r-m])[:,None,None]*ring+np.array([-h,-h+m,h-m,h])[:,None,None]*frame[:,2]+c
        self.add(q,strips(4,n,True),color)

    def tube(self,knots,r,color=WIRE,n=7):
        path=np.array(knots)
        diff=unit(np.diff(path,axis=0));t=unit(np.vstack([diff[0],diff[1:]+diff[:-1],diff[-1]]))
        u=unit(np.cross(t,I[np.argmin(np.max(np.abs(t),axis=0))]));v=np.cross(t,u)
        q=path[:,None]+(circle(n)*r)@np.stack([u,v],1)
        self.add(q,strips(len(path),n,False),color)

    def arc(self,points,r=3.6,col=WIRE,n=22):
        # Cubic Bezier cable or wire sleeve.
        f=np.linspace(0,1,n); b=np.stack([(1-f)**3,3*(1-f)**2*f,3*(1-f)*f*f,f**3],1)
        self.tube(b@points,r,col)

    def shroud(self,p,axes,sections,color=WHITE):
        # Tapered extruded housing along local X, with varying Z offset.
        rings=[]
        for x,z,w,h in sections:
            yz=rect(w/2,h/2,7.)
            rings.append(np.column_stack([np.full(len(yz),x),yz])+[0,0,z])
        self.add(np.array(rings)@axes.T+p,strips(len(rings),len(yz),True),color)


def perp(axis):
    z=unit(axis);x=unit(np.cross(I[np.argmin(np.abs(z))],z))
    return np.stack([x,np.cross(z,x),z],1)


def beam(m,p,q,width,hint,depth=None,col=BLACK):
    z=unit(q-p);x=unit(np.cross(hint,z));y=np.cross(z,x)
    m.box(.5*(p+q),np.stack([x,y,z],1),(width,depth or width,np.linalg.norm(q-p)+2),col)


def rig(m,arm,side,j,boxes):
    base=arm[0]; S,L,P,Y,H,A,B,C,D,E,F,g=[a[j] for a in arm[1:]]
    sign=side*2-1
    # Base extrusion and rotary stages.
    m.box(base+[0,0,8],I,(115,96,17),BLACK,5)
    m.shaft(base+[0,0,33],I[2],46,49,JOINT,24)
    m.shaft(base+[0,0,57],I[2],43,5,TRIM,24)
    m.box(S+A@[-12,0,-28],A,(80,86,67),BLACK,8)
    m.shaft(S,A[:,1],43,93,JOINT,24)
    for s in (-1,1):
        m.shaft(S+s*47*A[:,1],s*A[:,1],33,3,BLACK)
        m.shaft(S+s*49*A[:,1],s*A[:,1],21,2,TRIM)
    m.shroud(S,B,[(-237,0,61,72),(-213,0,65,72),(-170,-2,63,64),(-87,-3,67,67),(-59,-2,74,80),(-30,0,74,83)])
    m.shaft(L,B[:,1],45,90,JOINT,24)
    m.box(L+B@[20,0,-4],B,(64,86,77),JOINT,8)
    m.shroud(L,C,[(9,24,59,85),(43,37,62,80),(58,41,58,78),(94,51,52,70),(172,60,50,58),(218,60,55,55),(233,60,54,51)])
    for s in (-1,1):
        # Fork sides at elbow.
        m.box(L+C@[8,40*s,28],C,(74,21,119),BLACK,10)
        m.shaft(L+C@[2,42*s,0],C[:,1],40,20,JOINT,20)
        for u in (-14,14):
            for v in (-13,13):m.shaft(L+C@[u,s*52,v],C[:,1],3.6,2,RUBBER,8)
        m.box(L+C@[52,12*s,80],C,(11,7,1.2),AL,.3)
        m.box(L+C@[64,12*s,79],C,(6,7,1.2),STEEL,.3)
    m.shaft(P,C[:,1],30,64,BLACK,20)
    m.box(P+D@[29,0,0],D,(68,52,55),BLACK,6)
    m.shaft(P+D@[41,0,0],D[:,0],25,48,JOINT,20)
    m.shaft(Y,D[:,2],27,69,JOINT)
    # Wrist servo and its mounting bracket, right-angle to the pitch axis.
    m.box(Y+D@[-12,0,57],D,(59,42,74),JOINT,7)
    m.box(Y+D@[-12,0,95],D,(58,40,8),BLACK,3)
    m.box(Y+D@[21,0,42],D,(7,40,35),TRIM)
    m.shaft(Y+D@[19,0,74],D[:,0],3.5,5,LIGHT,8)
    for s in (-1,1):
        m.box(Y+D@[-10,21*s,32],D,(55,3,22),TRIM)
        m.shaft(Y+D@[-11,23*s,32],D[:,1],2.8,3,STEEL,8)
        m.shaft(Y+D@[10,21*s,81],D[:,1],2.7,2,LIGHT,8)
    # The encoder's tip frame is 170 mm beyond wrist yaw.
    def tcp(x,y=0,z=0):return H+F@[x,y,z]
    m.shaft(tcp(-142),F[:,0],24,65,JOINT,20)
    m.shaft(tcp(-125),F[:,0],25.5,7,TRIM,20)
    m.shaft(tcp(-109),F[:,0],26,25,BLACK,20)
    m.box(tcp(-89),F,(36,110,44),BLACK,4.)
    m.box(tcp(-73),F,(12,111,29),TRIM,2.5)
    m.box(tcp(-65),F,(7,116,14),STEEL,1.5)
    m.box(tcp(-77,1,11),F,(20,116,9),JOINT)
    m.shaft(tcp(-123,27,2),F[:,1],2.9,4,LIGHT,9)
    m.shaft(tcp(-105,-26,3),F[:,1],2.5,4,LIGHT,8)
    # Wrist camera on riser, lens, case, and marker.
    m.box(tcp(-85,0,46),F,(25,46,67),BLACK,4)
    m.box(tcp(-86,0,79),F,(26,54,17),TRIM)
    m.box(tcp(-74,0,90),F,(29,53,19),CAP,4)
    m.box(tcp(-58,0,90),F,(4,48,14),AL,1.)
    for offset in [-15,4,16]:m.shaft(tcp(-55,offset,90),F[:,0],5 if offset==4 else 3.5,4,JOINT,12)
    m.shaft(tcp(-72,11,100),F[:,2],4,1,(33,125,103),10)
    m.box(tcp(-78,0,103),F,(22,49,5),BLACK,2.)
    m.box(tcp(-67,18,105),F,(18,12,9),TRIM)
    m.box(tcp(-80,21,92),F,(22,15,14),BLACK,2.)
    m.shaft(tcp(-60,13,94),F[:,0],4.5,7,(43,142,110),10)
    # Finger channels and triangular truss fingers extending from them.
    for s in (-1,1):
        pad=boxes[(1+s)//2]
        gap=s*(50*(1-g)+8.)
        m.box(tcp(-58,gap,0),F,(25,19,47),BLACK,2.)
        m.box(tcp(-51,gap,0),F,(18,17,44),TRIM,1.5)
        m.box(tcp(-44,gap,-21),F,(6,16,8),BLACK)
        m.box(tcp(-45,gap,-25),F,(2,13,2),(170,63,58),.5)
        # The pads are self-levelling near the table; blend over to the
        # unloaded finger orientation when the arm is pointing horizontally.
        alpha=np.clip((-F[2,0]-.13)*3.7,0.,1.)
        center=alpha*pad[:3]+(1-alpha)*tcp(-8,gap,-5)
        M=pad[3:12].reshape(3,3).T
        axis=unit(M[:,1]*alpha+F[:,1]*(1-alpha))
        up=unit((alpha*M[:,2]-(1-alpha)*F[:,0]))
        width=unit(np.cross(axis,up)); up=np.cross(width,axis)
        axes=np.stack([width,axis,up],1)
        m.box(center,axes,[pad[12]*2,pad[13]*2,23.],BLACK,2.)
        m.box(center-axis*(pad[13]-.7)*s,axes,[pad[12]*2-1,3.,24],RUBBER,1.)
        for v in [-1,1]:
            p=tcp(-47,gap,v*20)
            back=center+up*7+width*v*(pad[12]-3)
            beam(m,p,back,7.,axis,13,BLACK)
        beam(m,tcp(-51,gap,-10),center+up*5,10.,axis,14.,BLACK)
    a=P+C@[-57,3,32]
    # Cables tied back on forearm and a small return loop below the servo.
    m.arc([L+C@[65,12,82],L+C@[130,17,101],P+C@[-135,6,47],a],4.,WIRE,12)
    m.box(a,C,(5,16,10),CAP)
    m.tube([a,a+C@[-4,0,24],a+C@[-12,0,73]],1.15,WHITE,5)
    # The two camera cables are routed differently and hang in deep loops.
    # Bezier handles fitted as offsets in hand, forearm, wrist and gravity
    # coordinates, with fixed endpoints at the plug and cable tie.
    if side:
        start=tcp(-79,23,90)
        d1=tcp(-65,182,105)+C@[-78,44,18]+D@[-71,44,-70]+[59,-52,88]
        d2=a+F@[25,74,-110]+C@[123,26,-138]+D@[-29,26,101]+[-23,138,-101]
    else:
        start=tcp(-81,25,94)
        d1=tcp(-145,-141,91)+C@[-33,-15,-18]+D@[-41,-15,-18]+[-8,-63,-2]
        d2=a+F@[24,-25,-34]+C@[35,-49,-22]+D@[18,-49,0]+[23,52,-40]
    # With the elbow folded flat, the cable bows out to the side rather
    # than sagging downwards. Interpolate smoothly with elbow extension.
    flat=np.clip((.74-B[2,0]*-1)*1.55,0.,1.)
    d1=d1*(1-flat)+flat*tcp(-145,sign*170,83)
    d2=d2*(1-flat)+flat*tcp(-206,sign*177,-55)
    m.arc([start,d1,d2,a],3.95,WIRE,35)
    m.arc([Y-D[:,2]*23,Y-D[:,2]*97,tcp(-111,19,-69),tcp(-103,11,-13)],2.8,JOINT,14)
    m.arc([S+I[2]*8,S+B@[-100,-sign*92,-30],L+B@[0,-sign*85,-32],L+C@[58,0,78]],3.5,WIRE,17)


def robot(arms,boxes,j):
    m=Mesh()
    m.box([0,2,9],I,(742,36,21),BLACK)
    m.box([0,3,20],I,(742,8,4),TRIM)
    m.arc([np.array([-130.,4.,17.]),[-150.,55.,47.],[-78.,76.,38.],[-65.,-24.,9.]],3.15,WIRE,26)
    m.tube([[-215,0,23],[-120,2,24],[9,1,22],[260,3,22]],2.4,WIRE)
    for i in range(2):rig(m,arms[i],i,j,boxes[2*i:2*i+2])
    return m.result()
