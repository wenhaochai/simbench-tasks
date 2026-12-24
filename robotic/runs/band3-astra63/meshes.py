"""Parametric meshes. Robot link frames use the same kinematics as the pads."""
from functools import lru_cache
import numpy as np
from scene import PEGS, WALL, FLOOR

X,Y,Z = np.eye(3)
O = np.zeros(3)
# colors in RGB, followed by number of the material in the rasterizer
PURPLE=(105,86,255,2)
DEEP=(80,59,226,2)
LILAC=(132,123,255,2)
DARK=(34,46,60,4)
BLACK=(14,19,29,4)
STEEL=(195,206,219,3)
LIGHT=(223,234,230,4)
GREEN=(18,224,131,5)
PANEL=(31,43,47,6)
BASE=(39,53,61,6)


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-9)


def axis(direction,side):
    a=unit(direction)
    c=unit(np.cross(a,side))
    return np.stack([a,np.cross(c,a),c])


@lru_cache(maxsize=100)
def quad_indices(n,m,close1,close2):
    k=np.arange(n*m,dtype=np.int32).reshape(n,m)
    if close1:k=np.vstack([k,k[:1,:]])
    if close2:k=np.hstack([k,k[:,:1]])
    a,b,c,d=k[:-1,:-1],k[1:,:-1],k[1:,1:],k[:-1,1:]
    return np.stack((a,b,c,a,c,d),-1).reshape(-1,3)


@lru_cache(maxsize=64)
def circle(n):
    a=np.arange(n)*(2*np.pi/n)
    return np.stack([np.cos(a),np.sin(a)],1)


class Mesh:
    def __init__(self):
        self.v=[];self.f=[];self.size=0

    def add(self,p,n,faces,color):
        a=np.empty((p.size//3,10),np.float32)
        a[:,:3]=p.reshape(-1,3);a[:,3:6]=n.reshape(-1,3);a[:,6:]=color
        self.append(a,faces)

    def append(self,a,f):
        self.v.append(a);self.f.append(f+self.size);self.size+=len(a)

    def grid(self,p,n,color,close1=False,close2=False):
        self.add(p,n,quad_indices(*p.shape[:2],close1,close2),color)

    def finish(self):
        return np.concatenate(self.v),np.concatenate(self.f)

    def place(self,part,origin,axes):
        a,f=part
        v=a.copy();v[:,:3]=a[:,:3]@axes+origin;v[:,3:6]=a[:,3:6]@axes
        self.append(v,f)

    def box(self,center,size,color=PURPLE,bevel=1.4,axes=None):
        pts,norm,ind=cube(tuple(size),bevel)
        if axes is not None:
            pts=pts@axes;norm=norm@axes
        self.add(pts+center,norm,ind,color)

    def rod(self,a,b,r,color=STEEL,n=12,bevel=.6,r2=None):
        a=np.asarray(a);b=np.asarray(b)
        d=b-a;L=np.linalg.norm(d);d=d/max(L,1e-6)
        side=Y if abs(d[1])<.85 else X
        u=unit(np.cross(d,side));v=np.cross(d,u)
        nrm=circle(n)@np.stack([u,v])
        if r2 is None:r2=r
        k=min(bevel,.45*L,.8*r,.8*r2)
        if k>0:
            t=np.array([0,0,.28*k,k,L-k,L-.28*k,L,L])
            radii=[0,r-k,r-.28*k,r,r2,r2-.28*k,r2-k,0]
            angles=np.array([-90,-90,-45,0,0,45,90,90])
        else:
            t=np.array([0,0,0,L,L,L]);radii=[0,r,r,r2,r2,0];angles=np.array([-90,-90,0,0,90,90])
        pos=(a+t[:,None]*d)[:,None,:]+np.array(radii)[:,None,None]*nrm
        norm=np.cos(np.deg2rad(angles))[:,None,None]*nrm+np.sin(np.deg2rad(angles))[:,None,None]*d
        self.grid(pos,norm,color,False,True)

    def wire(self,knots,r,color=BLACK,steps=30,n=8):
        # Smooth cubic Bezier or Catmull-Rom centerline
        a=np.array(knots)
        if len(a)==4:
            t=np.linspace(0,1,steps)[:,None];s=1-t
            path=s**3*a[0]+3*s*s*t*a[1]+3*s*t*t*a[2]+t**3*a[3]
        else:
            from scipy.interpolate import CubicSpline
            path=CubicSpline(np.arange(len(a)),a)(np.linspace(0,len(a)-1,steps))
        self.tube(path,r,color,n)

    def tube(self,path,r,color,n=8):
        v=unit(np.gradient(path,axis=0))
        k=np.eye(3)[np.argmin(np.max(np.abs(v),axis=0))]
        a=unit(np.cross(v,k));b=np.cross(v,a)
        norm=circle(n)[None]@np.stack([a,b],axis=1)
        self.grid(path[:,None]+r*norm,norm,color,False,True)

    def bolt(self,p,d,r=2.):
        p=np.array(p);d=np.asarray(d)
        self.rod(p-d*.85,p+d*.85,r,STEEL,10,.45)
        self.rod(p+d*.8,p+d*.9,r*.48,BLACK,6,0)


@lru_cache(maxsize=256)
def cube(size,bevel):
    # Rounded rectangular housing: four samples along each coordinate.
    half=np.array(size)*.5
    b=min(bevel,.95*half.min())
    v=[];n=[];f=[];count=0
    for j in range(3):
        x=(j+1)%3;y=(j+2)%3
        u,w=[np.array([-h,-h+b,h-b,h]) if b>0 else np.array([-h,h]) for h in [half[x],half[y]]]
        for s in [-1,1]:
            p=np.empty((len(u),len(w),3));p[...,j]=half[j]*s;p[...,x]=u[:,None];p[...,y]=w[None,:]
            if b>0:
                c=p.clip(b-half,half-b);a=unit(p-c);p=c+a*b
            else:
                a=np.zeros_like(p);a[...,j]=s
            v.append(p.reshape(-1,3));n.append(a.reshape(-1,3));f.append(quad_indices(*p.shape[:2],False,False)+count);count+=p.size//3
    return np.concatenate(v),np.concatenate(n),np.concatenate(f)


def deck(cfg):
    m=Mesh()
    # Table top, two black panels, return panel with fastener holes
    # Subdivide the broad table surface for perspective and clipping
    xx,yy=np.meshgrid(np.linspace(-560,930,13),np.linspace(-610,965,13))
    plane=np.stack([xx,yy,np.full_like(xx,FLOOR-6.5)],axis=-1)
    m.grid(plane,np.broadcast_to(Z,plane.shape),(228,204,161,7))
    for s in (-1,1):
        y=s*74.9
        m.box([169,y,FLOOR-3.25],[174.5,149,6.5],BASE,1.2)
        m.box([319,y,FLOOR-3.25],[124.8,149,6.5],PANEL,1.2)
        m.box([WALL+3.1,y,58],[6.2,149,227],PANEL,.9)
        m.box([245,y,FLOOR-1.7],[20,60,5],PANEL,.5)
        for dy in [-22.5,-7.5,7.5,22.5]:
            m.bolt([245,y+dy,FLOOR+1.5],Z,2.9)
        for i in range(7):
            for k in range(10):
                pos=np.array([WALL, s*(k*15+7.5),-33+i*30])
                m.rod(pos-.3*X,pos+.2*X,1.65,BLACK,8,0)
    m.box([92,0,FLOOR-1.7],[22,60,5],PANEL,.6)
    for j in [-22.5,-7.5,7.5,22.5]:m.bolt([92,j,FLOOR+1.5],Z,2.9)
    for i,p in enumerate(PEGS):
        end=np.array([WALL,p[1],p[2]])
        m.rod(p,p+X*cfg['cap_len'],cfg['cap_rad'],GREEN,40,.65)
        m.rod(p+X*(cfg['cap_len']-1.),end,cfg['shaft_rad'],GREEN,36,1.)
        m.rod(end,end+X*7,3.,STEEL,12)
    # In the overhead view these fasteners belong to the input texture.
    for part in m.v:
        part[part[:,9]==3.,9]=8.
    # Arm base and riser
    m.box([34,0,FLOOR-2.5],[108,124,8],PANEL,2)
    for i in (-1,1):
        for j in (-1,1):m.bolt([35+44*i,51*j,FLOOR+2],Z,3.4)
    m.box([34,0,-25],[79,86,58],DARK,4)
    for i in (-1,1):
        m.box([34,43*i,-27],[50,1.4,39],BLACK,.5)
        for z in range(-40,-9,6):m.box([34,44*i,z],[40,1.6,2.3],DARK,.6)
    for i in range(4):m.box([18+11*i,-42,19],[6,4,3],DARK,.6)
    m.rod([15,-43,23],[15,-45,23],2.,(77,230,193,2),10)
    m.box([34,0,2],[99,100,9],DEEP,2)
    m.box([34,0,23],[78,76,36],PURPLE,5)
    for i in (-1,1):
        m.box([39,i*38,21],[55,7,32],DEEP,1.8)
        for j in (-1,1):m.bolt([34+j*39,40*i,7],Z,2.6)
    m.rod([39,0,39],[39,0,55],31,BLACK,28,1)
    m.rod([39,0,48],[39,0,63],34,PURPLE,32,2)
    return m.finish()


def fork(m,c):
    m.box(c+[0,0,-2],[41,32,29],DARK,3)
    m.rod(c-19*Y,c+19*Y,12.,BLACK,18,1)
    for s in (-1,1):
        m.rod(c+16*Y*s,c+22*Y*s,10,STEEL,18,.6)
        m.rod(c+19*Y*s,c+24*Y*s,14,PURPLE,20,1)
        m.rod(c+23*Y*s,c+24.7*Y*s,7.6,DEEP,18,.7)
        for j in (-1,1):m.bolt(c+[j*9,s*24,0],s*Y,1.9)


def shoulder():
    m=Mesh()
    m.box([-20,0,-46],[65,61,22],PURPLE,3)
    m.box([-37,0,-21],[21,45,47],DEEP,4)
    m.box([-30,0,-1],[27,39,31],DARK,2)
    for s in (-1,1):
        m.box([-10,s*22,-20],[51,7,52],PURPLE,3.2)
        m.box([-27,s*26,-20],[17,3,26],DEEP,1.2)
        m.bolt([-27,s*28,-26],s*Y)
    fork(m,O)
    return m.finish()


def arm_link(l,lower):
    m=Mesh(); c=np.array([l,0.,0.]);fork(m,c)
    m.box([l*.49,0,-6],[l*.68,31,19],DEEP,3)
    m.box([l*.54,0,4],[l*.43,32,15],PURPLE,2.8)
    m.box([l*.32,0,11],[24,23,4],DARK,1)
    for s in (-1,1):
        m.box([l*.49,s*18,-1],[l*.94,6.2,32],PURPLE,2.7)
        m.box([19,s*19,1],[40,6,26],PURPLE,2.7)
        m.box([l-32,s*19,-2],[40,6.3,32],PURPLE,3)
        m.box([l*.47,s*21,1],[l*.34,1.3,17],DEEP,.5)
        for t in (16,l-17,l-30):m.bolt([t,s*22,4],s*Y,1.85)
        for t in (-1,1):m.box([l-39,s*20,9*t],[5,3,5],DARK,0)
    m.box([l*.26,0,-12],[15,38,10],PURPLE,1.3)
    m.box([l*.68,0,-12],[19,38,10],PURPLE,1.3)
    for n,y in enumerate([-2,0,2]):
        a=(BLACK,(209,45,22,4),LIGHT)[n]
        m.wire([[5,13+y,3],[20,34+y,14],[47,8+y,22],[74,11+y,9]],1.13,a,16)
    return m.finish()


def wrist_link():
    m=Mesh()
    for s in (-1,1):
        m.box([20,s*18,0],[48,6,30],PURPLE,2)
        m.bolt([30,s*21,4],s*Y,1.9)
    m.box([42,0,-1],[38,37,36],PURPLE,2.5)
    m.box([40,1,18],[37,35,4],DEEP,1.2)
    m.box([21,-6,0],[15,24,25],DARK,2.)
    m.rod([54,0,0],[67,0,0],16.,BLACK,24)
    for i,c in enumerate([BLACK,(212,50,30,4),LIGHT]):
        y=i*2.1-2
        m.wire([[31,-5+y,14],[0,0+y,37],[-5,2+y,13],[14,4+y,6]],1.14,c,18)
    return m.finish()


def gripper():
    m=Mesh()
    # Local origin H is at the public model's tool reference, not at
    # the motor shaft or at the midpoint of the closed silicone pads.
    m.rod([-102,1,-12],[-94,1,-12],22.5,DEEP,24,1.1)
    m.box([-92,-1,-11],[7,48,42],PURPLE,3.)
    m.box([-71,-5,-9],[34,45,34],DEEP,2.5)
    m.box([-71,-27.9,-10],[25.,3.,26.],DARK,1.1)
    for z in (-22.,1.5):m.box([-71,-29,z],[22.,2.5,2.],BLACK,.6)
    m.box([-71,-29.4,-10],[16.,.5,13.],(42,54,64,4),.2)
    m.box([-72,-5,-14.8],[25,41,23],DARK,3.5)
    m.rod([-74,-27,-11],[-74,-23,-11],12.,STEEL,20,.5)
    m.box([-73,-25,4],[25,6,15],PURPLE,1.9)
    m.box([-74,19,-9],[32,6,38],PURPLE,2.4)
    m.box([-71,0,7],[21,46,9],PURPLE,2.2)
    m.box([-74,0,13],[23,38,5],DEEP,1.)
    for v in [-5,5]:m.bolt([-73,v,16],Z,2.35)
    for v in [-25,20]:
        m.rod([-72,v-3,2],[-72,v+3,2],10,PURPLE,18,1)
        side=np.sign(v)*Y
        for d in (-78,-68):m.bolt(np.array([d,v,4.])+side*3,side,2.05)
        for d in [-76,-68]:m.bolt([d,v,9],Z,2.25)
    # Folded sheet camera carrier. Diagonal camera tray and optical barrel.
    m.box([-73,1,27],[9,37,27],PURPLE,1.5)
    for j in (-5.5,5.5):m.bolt([-68,j,19],X,2.45)
    for j in (-1,1):m.bolt([-72,j*19.7,17],Z,2.)
    A=axis(np.array([.689,0,.725]),Y)
    u,v,w=A; C=np.array([-53.2,.9,55.2])
    m.box(C-5*w,[46.,42.,9.],DEEP,1.4,A)
    m.box(C-.8*w,[45.5,41.,3.],LILAC,1.,A)
    for s in (-1,1):
        m.box(C+v*(20.25*s),[46,1.9,9],PURPLE,.5,A)
        m.box(C+u*(22.3*s),[2.,42,9.5],LILAC,.5,A)
        m.box(C+v*(11.7*s)+2*w,[10.,5.,4.4],LILAC,.65,A)
    m.box(C-12*u+3*w,[5.6,11.,3.5],LIGHT,.5,A)
    for i in range(-2,3):m.box(C-11.1*u+4.85*w+i*v*1.85,[1.2,1.2,.5],BLACK,.15,A)
    for j,col in enumerate([LIGHT,(226,62,49,4),DARK,LIGHT]):
        m.wire([C-12*u+3.8*w+(j-1.5)*v*2.,C-15*u+(j-1.5)*v+9*w,C-22*u+9*w,C-24*u+8*w],.52,col,9,6)
    m.rod(C-8*w,C-14*w,8.6,BLACK,18,.6)
    m.rod(C-13*w,C-16*w,7.4,DARK,18,.4)
    m.rod(C-16*w,C-17*w,5.7,BLACK,18,.1)
    m.rod(C-17*w,C-17.5*w,3.9,(33,50,71,3),18,.1)
    return m.finish()


def fingers(m,row,cfg):
    o,d,v,w=row[:12].reshape(4,3);gap=row[12];H=row[-3:];A=np.stack([d,v,w])
    # Correspond to the two rounded rectangular contact pads in strip.cpp.
    h=cfg['pad_len']; t=cfg['pad_depth']; length=cfg['pad_back']+h
    for side in [1,-1]:
        y=side*.5*t-(gap if side<0 else 0.)
        c=o+v*y
        m.box(c+d*(h-length/2),[length,t,cfg['pad_width']],PURPLE,2.95,A)
        pad=c-v*side*(t/2-.3)
        m.box(pad+d*(h-length/2),[length-4.,1.,cfg['pad_width']-2.],(92,72,186,2),.42,A)
        a=c-d*(cfg['pad_back']-3);b=H-64*d+(-21 if side<0 else 18)*v-7*w
        angle=axis(a-b,w);e=(a-b);l=np.linalg.norm(e)
        m.box((a+b)/2,[l+9.,19.,10.8],PURPLE,2.8,angle)
        m.box(b+e*.18,[l*.43,22.,12.],DEEP,2.1,angle)
        for u in (.2,.44,.68,.90):
            loc=b+e*u+angle[1]*(11.2 if u<.43 else 9.6)
            m.rod(loc-angle[1],loc+angle[1]*.2,1.12,DARK,8,.18)
        for u in (0.,9.):
            loc=c-u*d+w*cfg['pad_width']*.5
            m.rod(loc-w,loc+.1*w,1.05,DARK,8,.25)


@lru_cache(maxsize=1)
def arm_parts():
    return shoulder(),arm_link(116.,False),arm_link(135.,True),wrist_link(),gripper()


def arm(m,row,cfg):
    o,d,v,w=row[:12].reshape(4,3)
    p,e,s,l,r,H=row[13:].reshape(6,3)
    S,A,B,C,G=arm_parts();E=axis(e-s,l);P=axis(p-e,l);W=axis(d,l)
    # A small change in end-to-end link length lets the two pieces meet
    # in the compliant wrist approximation.
    P[0]=(p-e)/135.
    m.place(S,s,np.stack([r,l,Z]));m.place(A,s,E);m.place(B,e,P)
    m.place(C,p,W);m.place(G,H,np.stack([d,v,w]))
    fingers(m,row,cfg)
    # Signal leads at the articulated joints
    plug=H-70*d+.9*v+44*w
    m.wire([plug,plug-15*d+3*w,p+39*d-W[1]*16+W[2]*27,p+P[2]*15-P[0]*31],1.48,BLACK,23)
    for j,color in enumerate([BLACK,(235,76,47,4),LIGHT]):
        u=(j-1)*2.85
        m.wire([p+32*d+11*l,p+10*d+(59+u)*l+Z*(19+u),p-4*P[0]+(63+u)*l+Z*(36+u),p-37*P[0]+14*l+17*P[2]],1.07,color,22)
        m.wire([p+53*d-W[1]*7+W[2]*11,p+47*d-56*l+(40+u)*W[2],H-104*d+w*(17+u)-v*40,H-90*d-w*9-v*18],1.16,color,21)
    m.wire([s-14*r+17*l,s+50*Z+60*l,e+34*l-30*E[0],e+15*l],1.86,BLACK,22)


def fabric(m,q,thickness=3.25,selvedge=1.25,fluff=True,profile=None):
    # Closed, rounded rectangular cross-section swept along a cubic interpolation
    # of each deformed edge. Resolved per material station, not camera-facing.
    a,b,c,d=np.roll(q,1,0),q,np.roll(q,-1,0),np.roll(q,-2,0)
    mid=(9*(b+c)-a-d)/16
    edges=np.stack([q,mid],1).reshape(-1,2,3)
    cen=edges.mean(1)
    tangent=unit(np.roll(cen,-1,axis=0)-np.roll(cen,1,axis=0))
    width=edges[:,1]-edges[:,0]
    s=unit(width);norm=unit(np.cross(tangent,s))
    a=np.linspace(-np.pi/2,np.pi/2,6)
    # Two semicircular edge welts with the broad, flat textile faces in between.
    co=np.cos(a)[:,None];si=np.sin(a)[:,None]
    u=norm[:,None];v=s[:,None]
    # The extra thickness of the fuzzy patches and hem belongs to the
    # individual material samples, and travels with them as the cloth twists.
    radius=np.full((len(cen),1,1),.5*thickness)
    if profile is not None:radius+=profile[:,None,None]
    vv=co*v+si*u
    delta=.5*width[:,None]+co*selvedge*v+si*radius*u
    vv=np.concatenate([vv,-vv],1); delta=np.concatenate([delta,-delta],1)
    m.grid(cen[:,None]+delta,vv,(239,255,255,1),True,True)
    if fluff:
        # Fine threads and stitches on the elastic binding
        for j in (-1,1):
            for k in (-3.55,.2,3.6):
                path=cen+s*k+norm*(j*radius[:,0])
                m.tube(np.vstack([path,path[0]]),.22,(217,240,242,1),4)
        for i in range(1,len(cen),4):
            j=(-1 if (i//4)%2 else 1);direc=j*s[i]+norm[i]*np.cos(i)*.72;t=tangent[i]
            c=cen[i]+j*s[i]*4.6; r=1.15+.85*np.sin(i*.7)
            m.wire([c,c+direc*r+t*2,c+direc*2*r+t,c+direc*2.4*r-t*1.4],.29,(232,251,252,1),6,4)
        if profile is not None:
            seam=int(np.argmax(profile))
            for i in range(15):
                k=(seam+i%5-2)%len(cen);v=norm[k]*(-1 if i%2 else 1)
                c=cen[k]+s[k]*(4.7*np.sin(17*i))
                d=v*(2.+1.9*np.cos(9*i))+s[k]*np.sin(3*i)*3.8
                m.wire([c,c+d+2*tangent[k],c+2*d,c+2.5*d+tangent[k]*2],.48,(225,249,248,1),7,4)
