"""Indexed triangle meshes for the two cameras and visibility test."""
import numpy as np
from functools import lru_cache
from drive import rot,apply
from scene import HALF

I=np.eye(3)
PAPER=(161,138,113,1)
LID=(148,126,102,1)
SEAM=(83,61,39,1)
WHITE=(239,239,238,2)
TIP=(245,242,222,2)
GREY=(184,187,195,4)
STEEL=(133,133,132,4)
BLACK=(12,13,20,3)
DARK=(27,27,33,3)
RUBBER=(10,10,14,3)
WIRE=(23,23,30,3)


def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)

def axis_frame(direction):
    z=unit(np.array(direction,dtype=float))
    x=unit(np.cross([0,0,1] if abs(z[2])<.95 else [0,1,0],z))
    return np.stack([x,np.cross(z,x),z],axis=1)

@lru_cache(None)
def grid(n,m,wrap=True):
    a=np.arange(n*m).reshape(n,m)[:-1];b=np.roll(a,-1,axis=1)
    if not wrap:a,b=a[:,:-1],b[:,:-1]
    return np.stack([a,a+m,b,b,a+m,b+m],axis=-1).reshape(-1,3)

class Mesh:
    def __init__(self):
        self.v=[];self.f=[];self.count=0
    def add(self,p,n,faces,color):
        pp=p.reshape(-1,3)
        self.v.append(np.concatenate((pp,n.reshape(-1,3)),1))
        t=np.empty((len(faces),7),np.int32);t[:,:3]=faces+self.count;t[:,3:]=color
        self.f.append(t);self.count+=len(pp)
    def join(self,m,p=(0,0,0),R=I):
        v,f=m;w=np.empty_like(v);w[:,:3]=v[:,:3]@R.T+p;w[:,3:]=v[:,3:]@R.T
        fc=f.copy();fc[:,:3]+=self.count
        self.v.append(w);self.f.append(fc);self.count+=len(w)
    def done(self):
        return np.ascontiguousarray(np.concatenate(self.v),np.float32),np.ascontiguousarray(np.concatenate(self.f),np.int32)
    def box(self,p,size,col=BLACK,bevel=0,R=I):
        h=np.array(size)*.5
        r=min(bevel,h.min()*.99)
        corners=np.array([[-1,-1,1],[1,-1,1],[-1,1,1],[1,1,1]])
        for k in range(3):
            i=(k+1)%3;j=(k+2)%3
            for s in (-1,1):
                if r>0:
                    x,y=[[-h[a],-h[a]+r,h[a]-r,h[a]] for a in (i,j)]
                    v=np.zeros((4,4,3));v[:,:,i],v[:,:,j]=np.meshgrid(x,y);v[:,:,k]=h[k]*s
                    a=np.clip(v,r-h,h-r);n=unit(v-a);v=a+n*r;f=grid(4,4,False)
                else:
                    v=np.roll(corners,k+1,axis=1)*h;v[:,k]*=s
                    n=np.zeros_like(v);n[:,k]=s;f=grid(2,2,False)
                self.add(v@R.T+p,n@R.T,f,col)
    def cyl(self,a,b,r,col,fillet=0,m=24):
        a,b=np.array(a),np.array(b);R=axis_frame(b-a)
        L=np.linalg.norm(b-a);e=min(r*.99,fillet,L*.499)
        angles=np.linspace(0,2*np.pi,m,endpoint=False)
        phi=np.linspace(0,np.pi/2,5 if e else 2)
        rad=r-e+e*np.sin(phi);z=e*(1-np.cos(phi))
        profile=np.stack([np.r_[0,rad,rad[::-1],0],np.r_[0,z,L-z[::-1],L],np.r_[0,np.sin(phi),np.sin(phi[::-1]),0],np.r_[-1,-np.cos(phi),np.cos(phi[::-1]),1]])
        A=np.stack([np.cos(angles),np.sin(angles),angles*0],1)@R.T
        p,n=[A*x[:,None,None]+R[:,2]*y[:,None,None] for x,y in profile.reshape(2,2,-1)]
        self.add(p+a,n,grid(len(p),m),col)
    def casting(self,nodes,axis,col=WHITE):
        # Sweep elliptical sections along the spine of a curved arm link.
        from scipy.interpolate import CubicSpline
        nodes=np.array(nodes,float)
        t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(nodes[:,:3],axis=0),axis=1))]
        spline=CubicSpline(t,nodes,bc_type='natural')
        u=np.linspace(0,t[-1],36)
        shape=spline(u)
        z=unit(spline(u,1)[:,:3]);y=unit(np.cross(z,axis));x=np.cross(y,z)
        th=np.arange(36)*(np.pi/18.)
        surface=shape[:,None,:3]+(x*shape[:,3:4])[:,None]*np.cos(th)[:,None]+(y*shape[:,4:5])[:,None]*np.sin(th)[:,None]
        n=unit(np.cross(np.roll(surface,-1,axis=1)-np.roll(surface,1,axis=1),np.gradient(surface,axis=0)))
        self.add(surface,n,grid(*surface.shape[:2]),col)
    def tube(self,nodes,r,color,m=10,smooth=0):
        v=np.array(nodes,float)
        if smooth:
            from scipy.interpolate import CubicSpline
            v=CubicSpline(np.arange(len(v)),v,bc_type='natural')(np.linspace(0,len(v)-1,smooth))
        t=unit(np.gradient(v,axis=0));start=axis_frame(t[0])[:,0];frames=[]
        for z in t:
            start=unit(start-z*z.dot(start));frames.append(start)
        a=np.linspace(0,2*np.pi,m,endpoint=False)[:,None]
        norm=np.cos(a)*np.array(frames)[:,None]+np.sin(a)*np.cross(t,frames)[:,None]
        self.add(v[:,None]+r*norm,norm,grid(len(v),m),color)

def arm(q):
    P=np.zeros(3);R=I;out=[]
    for t,a,b in zip([[0,0,267],[0,0,0],[0,-293,0],[52.5,0,0],[77.5,-342.5,0],[0,0,0],[76,97,0]],[0,-1,1,1,1,1,-1],q):
        P=P+R@t;R=R@rot('x',a*np.pi/2)@rot('z',b);out.append((P,R))
    return out

@lru_cache(None)
def arm_links(table):
    # XArm7, modeled in successive joint frames
    parts=[]
    m=Mesh();m.box([0,0,table/2],[185,185,-table],STEEL,3)
    for x in (-72,72):
        for y in (-80,80):m.cyl([x,y,0],[x,y,5],6,DARK,1,10)
    m.cyl([0,0,0],[0,0,15],69,GREY,2)
    m.cyl([0,0,10],[0,0,155],54,GREY,4)
    m.cyl([0,0,1],[0,0,4],71,STEEL,1,32)
    for th in np.arange(0,6,.7854):
        a,b=61*np.cos(th),61*np.sin(th)
        m.cyl([a,b,12],[a,b,16],4,STEEL,1,10)
        m.cyl([a,b,15],[a,b,16.3],2,BLACK,0,6)
    m.cyl([0,0,14],[0,0,136],55,WHITE,4)
    m.cyl([0,0,8],[0,0,10],68,STEEL,0)
    m.box([-45,-102,202],[25,151,70],(91,89,81,3),6,rot('x',-.17))
    m.tube([[0,-48,35],[-5,-69,45],[-9,-85,16],[-60,-92,5],[-138,-114,0]],6,RUBBER,10,22)
    parts.append(m.done())
    m=Mesh();m.cyl([0,0,-112],[0,0,25],53,WHITE,13)
    m.cyl([0,-47,0],[0,61,0],52,WHITE,33)
    m.cyl([0,25,0],[0,60,0],51,GREY,2)
    parts.append(m.done())
    m=Mesh();m.cyl([0,0,55],[0,0,143],50,WHITE,15)
    m.casting([[0,0,90,47,47],[0,-37,95,47,47],[0,-89,95,45,45],[0,-114,85,45,45],[0,-120,50,45,45],[0,-122,19,45,45],[0,-132,4,45,45],[0,-160,0,45,45],[0,-192,0,45,45]],[1,0,0])
    m.cyl([0,-181,0],[0,-213,0],45,GREY,1)
    parts.append(m.done());m=Mesh()
    m.casting([[0,0,-82,45,45],[0,0,-57,45,45],[0,12,-34,44,45],[7,35,-16,44,45],[23,32,-4,40,45],[52.5,32,0,40,46]],[0,1,0])
    m.cyl([52.5,7,0],[52.5,88,0],48,WHITE,19)
    m.cyl([52.5,-24,0],[52.5,12,0],47,GREY,1)
    for t in np.arange(.12,6.,1.57):
        a=[np.cos(t),0,np.sin(t)]
        m.cyl([52.5,-6,0]+np.multiply(a,46),[52.5,-6,0]+np.multiply(a,48),2.8,STEEL,0,8)
    parts.append(m.done());m=Mesh()
    m.cyl([0,0,15],[0,0,112],48,WHITE,22)
    m.casting([[0,0,68,43,43],[23,-22,68,43,43],[60,-48,54,43,43],[77,-58,28,42,42],[77.5,-72,6,42,42],[77.5,-97,0,42,42],[77.5,-119,0,42,42]], [0,0,1])
    m.cyl([77.5,-113,0],[77.5,-153,0],42,GREY,1)
    m.cyl([77.5,-114,0],[77.5,-116,0],42.5,STEEL,.4)
    for t in np.arange(.12,6.,1.57):
        a=np.array([np.cos(t),0,np.sin(t)])
        m.cyl([77.5,-135,0]+a*41,[77.5,-135,0]+a*42.5,2,STEEL,0,8)
    parts.append(m.done());m=Mesh()
    m.cyl([0,0,-190],[0,0,-126],42,WHITE,7)
    # Thin cast web from the forearm to the cross-axis motor
    m.casting([[0,0,-152,41,41],[0,0,-136,41,41],[0,16,-113,38,30],[0,55,-94,36,20],[0,86,-69,36,15],[0,96,-39,36,13],[0,96,-19,37,13],[0,89,0,37,16]],[1,0,0])
    m.cyl([0,110,0],[0,29,0],38,WHITE,15)
    m.cyl([0,31,0],[0,8,0],37.5,GREY,1)
    parts.append(m.done());m=Mesh()
    m.cyl([0,0,-10],[0,0,42],38,WHITE,12)
    m.casting([[0,0,4,37,37],[31,0,4,37,37],[53,1,1,37,37],[70,18,0,37,37],[76,37,0,37,37],[76,65,0,37,37]],[0,0,1])
    m.cyl([76,59,0],[76,75,0],36.6,GREY,1)
    m.cyl([76,74,0],[76,76,0],36,STEEL)
    m.cyl([0,0,39],[0,0,43],17,(234,234,225,2),1)
    m.cyl([0,0,42],[0,0,43.5],12,(240,240,228,2),.5)
    parts.append(m.done());m=Mesh()
    m.cyl([0,0,-21],[0,0,0],36.6,GREY,1)
    m.cyl([0,0,0],[0,0,4],34,STEEL,1)
    m.cyl([0,0,-3],[0,0,-1.5],36.8,STEEL,.3)
    m.cyl([0,-33,-11],[0,-41,-11],10,STEEL,1,16)
    m.cyl([0,-40,-11],[0,-42,-11],7,BLACK,1,16)
    m.cyl([35,0,-10],[37,0,-10],8,(87,71,22,3),0,3)
    m.cyl([37,0,-10],[37.3,0,-10],6,(235,191,47,3),0,3)
    m.box([37.5,0,-9],[1,1.8,5],DARK)
    for a in np.arange(0,6.,1.047):
        x,y=np.cos(a),np.sin(a)
        m.cyl([35*x,35*y,-16],[37*x,37*y,-16],1.8,DARK,0,8)
    parts.append(m.done())
    return parts
@lru_cache(None)
def carton(label):
    m=Mesh();x,y,z=HALF
    m.box([0,0,-.5],[2*x,2*y,2*z-1.],PAPER,.9)
    m.box([0,0,z-1.6],[2*x+.35,2*y+.3,2],SEAM,.5)
    m.box([0,0,z],[2*x+.5,2*y+.6,1.5],LID,.6)
    # Crease and interlocking flaps on underside
    m.tube([[-x,-y,-z],[ -x+y,0,-z],[x-y,0,-z],[x,y,-z]],1.,(113,89,67,1),8)
    for sign in (-1,1):
        m.box([sign*x,0,z-6],[.45,2*y,1.1],(133,105,80,1))
        m.cyl([sign*x,28,12],[sign*(x+.4),28,12],3,(132,102,82,1),0,10)
        m.box([0,sign*y,z-1],[65,.5,2],(121,93,66,1))
    if label:
        # white paper label with narrow bar code
        m.box([48,-32,z+.92],[50,31,.26],(215,216,211,1))
        rng=np.random.default_rng(12);x0=28.
        while x0<67:
            w=rng.uniform(.48,1.95)
            m.box([x0+w/2,-32,z+1.12],[w,15,.12],(105,101,100,1));x0+=w+rng.uniform(.25,1.13)
        for y0 in [-42,-22]:
            for x0 in range(31,61,3):
                m.box([x0,y0,z+1.12],[rng.uniform(1,2.7),2.4,.1],(140,134,118,1))
    return m.done()

@lru_cache(None)
def table_mesh(table):
    m=Mesh();m.box([503,0,table-16],[1190,762,32],(229,227,226,5),6)
    return m.done()

@lru_cache(None)
def palm():
    m=Mesh();m.box([14,0,13],[101,116,21],BLACK,3)
    m.box([20,0,34],[89,111,28],DARK,3)
    m.box([13,-40,40],[63,45,27],BLACK,3)
    m.box([15,-57,28],[75,5,34],DARK,2)
    for i in range(4):
        m.box([-5+i*12,-60,25],[6,1,20],BLACK)
        m.cyl([-14+i*21,-59,14],[-14+i*21,-61,14],2,STEEL,0,8)
    for i in range(2):
        m.tube([[41+5*i,-35,15],[55,-47,4],[40,-80,0],[1,-65,23],[5,-50,24]],1.38,BLACK,6,22)
    for y in [-36,0,36]:
        m.box([61,y,30],[32,31,39],BLACK,2)
        m.cyl([66,y,12],[66,y,52],12,DARK,1,14)
        for dy in (-11,11):m.cyl([68,y+dy,14],[68,y+dy,9],2,GREY,0,8)
        m.tube([[21,y+14,13],[42,y+24,-8],[66,y+15,0],[79,y,22]],1.5,WIRE,6,10)
    return m.done()

@lru_cache(None)
def motor(length):
    m=Mesh();m.box([length/2,0,0],[length+4,26,25],BLACK,2)
    m.box([length*.46,0,-12],[length*.65,23,3],DARK,1)
    m.box([length*.46,0,-13.8],[length*.51,15,1],BLACK)
    m.box([length*.6,0,-14.6],[6,6,.7],(71,71,79,3))
    for x in [length*.18,length*.78]:
        m.box([x,0,-12.5],[2,24,2],(35,37,50,3))
    m.cyl([0,-15,0],[0,15,0],11,DARK,1,14)
    for s in [-1,1]:
        m.cyl([0,s*14,0],[0,s*16,0],6,BLACK,1,12)
        m.cyl([0,s*15,0],[0,s*16.5,0],3.8,STEEL,0,8)
        m.box([8,s*13.2,8],[6,2,5],(100,99,100,4))
        m.box([length*.67,s*13,0],[length*.6,2,16],DARK,1)
        for x in (length*.19,length*.81):
            m.cyl([x,8*s,-12],[x,8*s,-14],1.5,STEEL,0,8)
    return m.done()

@lru_cache(None)
def pad(length):
    m=Mesh();m.box([length*.19,0,0],[length*.48,28,25],BLACK,2)
    m.cyl([0,-15,0],[0,15,0],10,DARK,2,16)
    m.cyl([length-16,0,0],[length+15,0,0],12.85,TIP,7,18)
    m.cyl([length-20,0,0],[length-14,0,0],15,BLACK,1,14)
    for s in [-1,1]:m.cyl([0,s*14,0],[0,s*16,0],3,STEEL,1,8)
    return m.done()

def align_x(delta,axis):
    x=unit(delta);z=unit(np.cross(x,axis));return np.stack([x,np.cross(z,x),z],1)

def hand_mesh(parts,p,wires):
    (b,c,d,t,r1,r2,r3),(a,u,h,s1,s2)=parts
    m=Mesh();m.join(palm())
    for j in range(3):
        for l,cur,nxt,r in [(0,b[j],c[j],r1[j]),(1,c[j],d[j],r2[j]),(2,d[j],t[j],r3[j])]:
            rr=align_x(nxt-cur,r[:,1]);length=int(round(np.linalg.norm(nxt-cur)))
            m.join((pad if l==2 else motor)(length),cur,rr)
        if wires:
            for k in range(3):
                offset=(j*9+11*k)%19
                m.tube([b[j]+[0,-9,-9],c[j]+[-18,-19,-30-offset],c[j]+[3+8*k,k*7,-31-offset],d[j]+[6+10*k,-10,-28-offset],d[j]+[-2,0,-8]],1.20,WIRE,6,17)
    # Offset servo case and inner bracket on the opposing digit. The
    # wrist-side motor is outboard of the line through the contact pads.
    m.cyl(a,u,11.,BLACK,3,14)
    m.cyl(u,u+.69*(h-u),11.4,DARK,3,14)
    a=a+[-21,-15,-10]
    u=u+s1@[-19,-9,-18]
    R=align_x(u-a,s1[:,0]);m.join(motor(int(np.linalg.norm(u-a))),a,R)
    R=align_x(h-u,s2[:,0]);l=max(8,round(np.linalg.norm(h-u))-35)
    m.join(motor(l),u,R);m.join(pad(35),u+l*R[:,0],R)
    if wires:
        m.tube([a,u+[4,-30,-30],u+[7,-35,-20],u+R[:,0]*20],1.4,WIRE,6,14)
        m.tube([a+[0,0,2],u+[10,-28,-35],u+[12,-40,-13],u+R[:,0]*18],1.1,WIRE,6,14)
    return m.done()

@lru_cache(None)
def workbench():
    # Lab bench with an aluminium extrusion at the edge and a stop switch.
    m=Mesh()
    satin=(132,131,138,6); bright=(177,177,181,6); slot=(42,41,53,6)
    dark=(52,52,61,6); rubber=(15,14,21,6); housing=(171,172,165,6)
    m.box([474,866,36],[1248,768,154],satin,4)
    m.box([474,866,115],[1248,768,5],bright,1)
    m.box([474,489,134],[1248,44,36],satin,2)
    m.box([-125,489,543],[45,44,822],bright,2)
    for y in (478,498):
        m.box([474,y,151.5],[1247,5,2],slot)
        m.box([-102,y,546],[2,5,786],slot)
    for z in (124,143):
        m.box([474,511,z],[1247,2,4],slot)
    for x in range(-70,690,85):
        for y in range(542,803,50):
            m.cyl([x,y,117],[x,y,117.9],2.7,slot,0,8)
    m.box([301,660,163],[294,160,88],dark,6)
    m.box([384,636,168],[130,141,95],housing,4)
    m.box([384,636,216],[132,143,6],bright,1)
    m.cyl([384,637,217],[384,637,227],38,(223,158,37,6),2,26)
    m.cyl([384,637,226],[384,637,240],17,(149,19,20,6),3,20)
    m.cyl([384,637,239],[384,637,251],28,(197,43,32,6),5,26)
    for x in (328,440):
        for y in (575,698):
            m.cyl([x,y,219],[x,y,221],4,slot,1,12)
            m.cyl([x,y,221],[x,y,221.5],2,satin,0,8)
    m.cyl([450,622,190],[452,622,190],4,(56,148,80,6),1,12)
    for y in (588,660):
        m.cyl([444,y,170],[466,y,170],15,slot,1,16)
        m.cyl([455,y,170],[477,y,170],12,satin,2,12)
        m.tube([[470,y,170],[528,y,170],[560,y,142],[636,y+37,128],[900,y+44,128]],6,rubber,10,22)
    m.tube([[196,552,118],[245,548,134],[371,526,128],[510,531,126],[598,499,173],[616,450,131],[624,428,13],[651,420,-177]],8,rubber,12,40)
    return m.done()
