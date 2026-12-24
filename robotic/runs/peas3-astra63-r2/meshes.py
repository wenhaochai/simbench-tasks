"""Procedural models, in the same base and tool frames used by scene.py."""
import numpy as np
from scene import rot

# All colors are BGR triples, like OpenCV.
BLACK=(40,38,35); GRAPHITE=(66,61,58); AL=(157,158,156); CHROME=(188,185,181)
SNOW=(208,214,220); DARK=(16,16,14); BLUE=(161,115,51)

def norm(x):return x/max(1.e-9,np.linalg.norm(x))

def ring(x,y,z,r,n=7):
    centers=np.array([[x-r,y-r],[-x+r,y-r],[-x+r,-y+r],[x-r,-y+r]])
    a=np.arange(4)[:,None]*np.pi/2+np.linspace(0,np.pi/2,n)
    return np.column_stack([centers.repeat(n,0)+r*np.c_[np.cos(a.ravel()),np.sin(a.ravel())],np.full(4*n,z)])

def xyz(data,R=None,p=None):
    if R is None and p is None:return data
    d=data.copy();v=d[:,:9].reshape(-1,3,3)
    if R is not None:v[:]=v@R.T
    if p is not None:v+=p
    return d

class Mesh:
    def __init__(self,tag=9):
        self.tag=tag
        self.tris=[]
    def data(self):return np.asarray(self.tris,np.float32).reshape(-1,13)
    def tri(self,a,b,c,col,tag=None):
        self.tris.append([*a,*b,*c,*col,self.tag if tag is None else tag])
    def face(self,v,col,tag=None):
        for i in range(1,len(v)-1):self.tri(v[0],v[i],v[i+1],col,tag)
    def band(self,low,high,col,tag=None):
        for i in range(len(low)):
            self.tri(low[i-1],low[i],high[i],col,tag)
            self.tri(low[i-1],high[i],high[i-1],col,tag)
    def cube(self,ctr,size,col,tag=None,R=None):
        p=(np.array([[1,1,-1],[-1,1,-1],[-1,-1,-1],[1,-1,-1],[1,1,1],[-1,1,1],[-1,-1,1],[1,-1,1]])*(np.array(size)*.5))
        if R is not None:p=p@R.T
        p+=ctr;self.face(p[:4],col,tag);self.band(p[:4],p[4:],col,tag);self.face(p[4:],col,tag)
    def cyl(self,start,end,r,col,tag=None,n=10,r2=None,cap=True):
        a=np.asarray(start,float);b=np.asarray(end,float)
        d=norm(b-a);u=norm(np.cross(d,[0,0,1] if abs(d[2])<.8 else [1,0,0]));v=np.cross(d,u)
        ang=np.arange(n)*np.pi*2/n
        s=np.cos(ang[:,None])*u+np.sin(ang[:,None])*v
        A=a+r*s;B=b+(r if r2 is None else r2)*s
        self.band(A,B,col,tag)
        if cap:self.face(A,col,tag);self.face(B,col,tag)
    def tube(self,line,r,col,tag=None,n=8):
        for a,b in zip(line,line[1:]):self.cyl(a,b,r,col,tag,n)
    def rounded(self,ctr,size,r,col,tag=None,n=4):
        x,y,z=np.array(size)*.5
        a=ring(x,y,-z,r,n)+ctr;b=ring(x,y,z,r,n)+ctr
        self.face(a,col,tag);self.band(a,b,col,tag);self.face(b,col,tag)
    def bolt(self,x,y,z,r=2.7,height=2,axis=2,sgn=1):
        a=np.array([x,y,z]);v=np.eye(3)[axis]*sgn*height
        self.cyl(a,a+v,r,CHROME,11,8);self.cyl(a+v,a+v*1.08,r*.48,DARK,10,6)

def body(b,is_red=False):
    model=Mesh(7 if is_red else 6)
    ri=b.corner;lo=b.floor;hi=b.top;th=b.thick
    s=b.flare;u=b.rx;v=b.ry
    p=ring(u,v,lo,ri);q=ring(u+s,v+s,hi,ri+1)
    a=ring(u+th,v+th,lo-th,ri+th);d=ring(u+s+th,v+s+th,hi,ri+th+1)
    if is_red:
        inner=(47,49,204);outer=(29,32,172);lip=(63,68,225);it=7
    else:
        inner=(157,179,202);outer=(172,190,202);lip=(201,216,231);it=5
    model.face(p,inner,it);model.band(p,q,inner,it);model.band(a,d,outer);model.face(a,outer)
    model.band(q,d,lip,7 if is_red else 14)
    if is_red:
        for sign in (-1,1):
            x=sign*(u+s+9)
            model.rounded((x,0,hi-2),(18,26,4),4,(30,34,190))
            model.rounded((x,0,hi+.25),(5,16,1),2,(34,33,81))
        model.rounded((0,0,(lo-49.)/2),(111,100,lo+43.),9,(35,35,38),9)
        model.rounded((0,0,lo-5),(157,115,5),9,(75,75,77),9)
        model.cube((50,0,-30),(36,88,9),(62,59,56),9)
    else:
        # Recessed hand holds and manufacturer's sticker.
        for sign in (-1,1):
            x=sign*(u+s-1.5)
            for j in np.arange(-24,25,4):
                r=np.sqrt(max(0.,7**2-max(0.,abs(j)-17.)**2))
                if r>.2:model.cube((x,j,hi-20),(5.5,4,2*r),(165,192,216),5)
        model.cube((0,v+s,hi-42),(53,2.8,45),(65,76,85),6,rot('x',-.07))
        for j in range(5):model.cube((8,v+s+2,hi-35-3*j),(19+(j%3)*3,.6,1.4),(172,177,178),6)
    return xyz(model.data(),rot('z',b.angle),[b.x,b.y,0])


def scoop(s):
    m=Mesh(2);p=s.tool
    # Model the thickness of the folded sheet and hem on the lip.
    for i,face in enumerate(s.faces):
        a,b,c=p[face];n=norm(np.cross(b-a,c-a));half=n*(.5*s.mat.thickness)
        k=[(88,82,72),(66,65,53),(61,61,50),(81,79,67)][i]
        tri=np.array([a,b,c]);mid=tri.mean(axis=0);tri=mid+(tri-mid)*1.022
        m.face(tri+half,k,2);m.face(tri-half,(48,49,39),3)
        m.band(tri-half,tri+half,(69,74,66),3)
        m.cyl(b,c,1.8,(77,78,69),3,n=8)
    return m.data()

def bracket():
    m=Mesh(4)
    # White adapter right behind the scoop. Offset bend, pads and cap screws.
    m.cube((-34,0,-27),(14,22,25),SNOW)
    m.cube((-40,0,-13),(17,22,26),SNOW,R=rot('y',-.51))
    m.cube((-58,0,-3),(31,35,12),(180,192,201))
    m.cube((-53,0,-10),(13,24,9),(171,180,192))
    for a in [-1,1]:
        for x in [-37,-30]:m.bolt(x,11*a,-26,3.6,2.7,1,a)
        m.bolt(-54,a*10,-9,2.9,3,2,-1)
    # Black parallel fingers grasp the rigid attachment. This joint doesn't drive any grains.
    for side in [-1,1]:
        m.cube((-75,side*37,0),(17,45,22),BLACK,10)
        m.cube((-86,side*43,0),(12,40,27),GRAPHITE,10)
        m.cube((-65,side*23,0),(7,13,17),DARK,10)
        m.cube((-97,side*41,0),(27,11,18),BLACK,10,rot('z',side*.47))
        m.cube((-98,side*26,0),(29,8,17),BLACK,10,rot('z',side*.65))
        for k in [-1,1]:
            m.bolt(-85,side*52,13*k,2.7,1.6,2,k)
            m.bolt(-85,side*33,13*k,2.7,1.6,2,k)
    m.cube((-112,0,0),(27,90,36),BLACK,10)
    m.cube((-128,0,0),(11,76,47),GRAPHITE,10)
    m.cyl((-170,0,0),(-130,0,0),29,BLACK,10,24)
    m.cyl((-144,0,0),(-140,0,0),29.8,(74,76,79),11,20)
    m.cyl((-135,0,0),(-128,0,0),27,AL,11,20)
    m.tube([(-134,17,18),(-130,37,32),(-114,56,30),(-95,55,16)],2.9,(26,26,24),10)
    return m.data()


def motor(m,c,axis,length=62,r=35):
    p=np.asarray(c);v=np.eye(3)[axis];z=length*.5
    m.cyl(p-z*v,p+z*v,r,GRAPHITE,10,22)
    for sign in [-1,1]:
        a=v*sign
        for pos,rad,col,span in [(z-6,r+1,BLACK,4),(z-2,r-1,DARK,4),(z+2,.79*r,(68,70,69),3),(z+5,.55*r,BLACK,1.5),(z+6,.23*r,AL,2)]:
            m.cyl(p+pos*a,p+(pos+span)*a,rad,col,10,18)
        pl=np.delete(np.eye(3),axis,axis=0)
        for angle in np.arange(6)*np.pi/3:
            x=p+a*(z+4.7)+.67*r*(np.cos(angle)*pl[0]+np.sin(angle)*pl[1]);m.cyl(x,x+1.3*a,1.6,AL,11,6)


def links():
    # Two long link extrusions, wrist stack and base turntable.
    m=Mesh(10)
    m.cube((0,0,-5),(92,105,10),BLACK)
    m.cyl([0,0,0],[0,0,58],40,GRAPHITE,n=28)
    for z in [4,46,54]:m.cyl((0,0,z),(0,0,z+3),42,BLACK,n=28)
    m.cyl([0,0,59],[0,0,69],38,AL,11,24)
    for x in [-39,39]:
        for y in [-45,45]:m.bolt(x,y,0,3.8,2.8)
    base=m.data()
    m=Mesh(10);m.cube((9,0,67),(56,58,38),GRAPHITE);motor(m,(20,0,104),1,70,37)
    m.cube((20,0,90),(60,56,38),BLACK);shoulder=m.data()
    m=Mesh(10)
    m.cube((-130,-15,0),(226,34,40),GRAPHITE)
    m.cube((-132,-33,0),(235,4,28),BLACK)
    m.cube((-132,-35,1),(162,1,13),(84,82,76))
    for z in [-1,1]:m.cube((-132,-17,20.5*z),(191,25,3),BLACK)
    for y in (-40,40):
        m.cyl((0,y-3,0),(0,y+3,0),28,GRAPHITE,n=20)
        m.cube((-19,y,0),(45,6,45),GRAPHITE)
    m.cube((-27,0,0),(10,81,41),BLACK)
    motor(m,(-264,0,0),1,67,34)
    m.tube([(-6,-4,25),(-27,-13,37),(-76,-12,32),(-155,-8,25),(-225,0,31),(-251,2,40)],5,BLACK)
    upper=m.data()
    m=Mesh(10);m.cube((122,14,30),(215,35,36),GRAPHITE,R=rot('y',-.24))
    for j in [-1,1]:
        m.cube((122,14,30+j*17),(230,38,4),BLACK,R=rot('y',-.24))
        m.cube((20,37*j,5),(49,6,39),BLACK,R=rot('y',-.24))
        m.cyl((0,j*37-4,0),(0,j*37+4,0),24,GRAPHITE,n=18)
    m.cube((37,0,9),(16,76,39),BLACK,R=rot('y',-.24))
    m.cube((121,32,30),(88,2,13),(104,101,96),R=rot('y',-.24))
    m.tube([(3,-8,26),(31,-2,39),(125,-1,57),(193,3,87),(243,0,92)],4.7,BLACK)
    motor(m,(245,0,60),1,54,29);fore=m.data()
    m=Mesh(10);m.cube((36,0,0),(70,42,44),BLACK);m.cube((34,0,22),(34,38,3),GRAPHITE)
    motor(m,(74,0,0),2,53,29);wrist=m.data()
    return base,shoulder,upper,fore,wrist


def furniture(s,photo):
    m=Mesh(9)
    # Plywood board on the aluminium T-slot rig.
    m.cube((337,88,-55),(576,590,18),(143,175,201),8)
    if not photo:
        for side in [-1,1]:
            y=88+side*290
            m.cube((337,y,-79),(643,35,31),AL)
            m.cube((337,y,-65),(643,8,3),BLACK)
            m.cube((337,y+side*18,-78),(641,2,7),BLACK)
        for x,z in [(0,-28),(652,-63)]:
            m.cube((x,82,z),(65,810,41),AL)
            for dx in [-15,15]:m.cube((x+dx,82,z+21),(8,810,2),BLACK)
            m.cube((x+33,82,z),(2,810,6),BLACK)
        m.cube((226,137,-112),(1480,1470,18),(44,43,39))
        # Weighing electronics, small cable ties and curved signal leads.
        for k in range(3):
            pts=[[365+6*k,278,-23],[365+6*k,317,-41],[346+6*k,356,-39],[335+6*k,382,-33],[329+3*k,399,-13]]
            m.tube(pts,1.1,(39+21*k,39+24*k,37+24*k))
        m.cube((343,442,4),(154,101,100),(85,106,133))
        m.cube((343,442,55),(156,104,5),(127,145,166))
        m.cube((343,442,50),(158,105,2),(44,54,68))
        m.cube((267,442,15),(14,111,115),(96,120,135))
        m.cube((271,403,64),(19,29,10),BLUE)
        m.tube([(408,424,7),(451,420,-12),(495,453,-28),(522,520,-39),(573,575,-40)],3.5,BLACK)
        for x in [105,542]:
            m.cyl((x,470,-47),(x,470,-23),75,(36,37,33),n=36)
            m.cyl((x,470,-23),(x,470,-20),13,(133,127,116),n=24)
    return np.concatenate([m.data(),body(s.box),body(s.tray,True)])


class Models:
    def __init__(self,s):
        self.s=s
        self.static=[furniture(s,False),furniture(s,True)]
        self.tool=np.concatenate([scoop(s),bracket()])
        self.links=links()
    def arm(self,i,full):
        s=self.s;q=s.q[i];h=s.hand[i];R=s.R[i]
        tool=xyz(self.tool,R,h)
        base,shoulder,upper,fore,wrist=self.links
        B=rot('z',q[0]);A=B@rot('y',q[1]);C=B@rot('y',q[1]-q[2]);D=B@rot('y',q[1]-q[2]-q[3])
        a=B@[20,0,104];b=a+A@[-264,0,0];c=b+C@[245,0,60]
        parts=[tool,xyz(wrist,D,c)]
        if full:
            parts.extend([base,xyz(shoulder,B),xyz(upper,A,a),xyz(fore,C,b)])
            m=Mesh(10)
            pts=[c+D@[35,-22,15],c+D@[40,-53,26],h+R@[-157,-66,28],h+R@[-129,-58,12],h+R@[-118,-36,8]]
            m.tube(pts,3,BLACK,n=7);parts.append(m.data())
        return np.concatenate(parts)
    def triangles(self,i,photo=True):
        return np.concatenate([self.static[int(photo)],self.arm(i,not photo)])
