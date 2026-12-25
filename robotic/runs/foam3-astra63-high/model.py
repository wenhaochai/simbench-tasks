"""Procedural scene meshes in world-space metres. Materials use BGR."""
import numpy as np
import cv2
from functools import lru_cache
from scene import rotation,SIZE

DARK=(18,12,8)
RUBBER=(11,8,5)
METAL=(34,24,17,4)
LIGHT=(55,42,35,4)
BOLT=(130,113,100,4)
FOAM=(252,250,244,1)
I=np.eye(3)

class Mesh:
    def __init__(self):
        self.parts=[]
    def add(self,tri,col):
        x=np.empty((len(tri),13),np.float32)
        x[:,:9]=tri.reshape(-1,9)
        x[:,9:]=col if len(col)==4 else (*col,0)
        self.parts.append(x)
    def mesh(self):
        return np.concatenate(self.parts)
    def box(self,c,size,col=DARK,orient=I):
        self.add((CUBE*size)@orient.T+c,col)
    def beam(self,a,b,w,h,col=DARK,side=(0,1,0)):
        v=np.subtract(b,a);l=np.linalg.norm(v);x=v/l
        z=np.cross(x,side);z/=np.linalg.norm(z)
        self.box((np.add(a,b))*.5,[l,w,h],col,np.stack([x,np.cross(z,x),z],1))
    def rod(self,a,b,r,col=DARK,n=12):
        v=np.subtract(b,a);l=np.linalg.norm(v);x=v/l
        z=np.array([x[1],-x[0],0]) if abs(x[2])<.95 else np.array([x[2],0,-x[0]])
        z/=np.linalg.norm(z)
        self.add((unitrod(n)*[l,r,r])@np.stack([x,np.cross(z,x),z])+a,col)
    def tube(self,points,width,color=RUBBER):
        for j in range(0,len(points)-1,3):
            a,b,c,d=map(np.asarray,points[j:j+4]);t=np.linspace(0,1,12)[:,None]
            y=a*(1-t)**3+3*b*t*(1-t)**2+3*c*t*t*(1-t)+d*t**3
            for v,w in zip(y,y[1:]):self.rod(v,w,width,color,6)
    def prism(self,verts,z0,z1,col):
        pts=np.array([[x,y,z] for z in (z0,z1) for x,y in verts]);self.add(pts[prismfaces(len(verts))],col)

@lru_cache(None)
def prismfaces(n):
    f=[]
    for i in range(n):
        j=(i+1)%n
        f.extend([(i,j,n+j),(i,n+i,n+j)])
    for i in range(1,n-1):f.extend([(0,i,i+1),(n,n+i,n+i+1)])
    return np.array(f)
CUBE=np.array([[x,y,z] for z in (-.5,.5) for x,y in [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]])[prismfaces(4)]
@lru_cache(None)
def unitrod(n):
    t=np.arange(n)*np.pi*2/n
    return np.array([[x,np.cos(a),np.sin(a)] for x in [0,1] for a in t])[prismfaces(n)]

def transform(mesh,pos,R):
    result=mesh.copy()
    result[:,:9]=(mesh[:,:9].reshape(-1,3)@R.T+pos).reshape(-1,9)
    return result

@lru_cache(None)
def foam():
    m=Mesh();a,b,h=SIZE/2
    def block(x,x2,y,y2,z,z2):
        m.box([(x+x2)/2,(y+y2)/2,(z+z2)/2-h],[x2-x,y2-y,z2-z],FOAM)
    # Base with through-slots and two raised rails, each split for a handle.
    block(-a,a,-b,-.087,0,.04);block(-a,a,-.027,b,0,.04)
    block(-.081,.081,-.087,-.027,0,.04)
    block(-.081,.081,-.088,b,.04,.073)
    block(-.065,.065,-.126,-.088,.04,.073)
    for s in (-1,1):
        x0,x1=sorted([s*.102,s*a]);block(x0,x1,-.087,-.027,0,.04)
        x0,x1=sorted([s*.122,s*a]);block(x0,x1,-b,-.019,.04,2*h)
        block(x0,x1,.014,b,.04,2*h)
        x0,x1=sorted([s*.018,s*.122]);block(x0,x1,-b,-.126,.04,.079)
    return m.mesh()

@lru_cache(None)
def palm(gap):
    m=Mesh()
    # Wrist roll servo and camera saddle
    m.rod([-.178,0,0],[-.106,0,0],.03,METAL,18)
    m.rod([-.147,0,0],[-.132,0,0],.032,DARK,18)
    m.box([-.091,0,0],[.062,.067,.056],DARK)
    m.box([-.081,0,.03],[.047,.058,.009],METAL)
    m.box([-.080,0,.035],[.029,.042,.002],DARK)
    m.box([-.12,0,.035],[.01,.018,.004],RUBBER)
    m.box([-.081,0,0],[.026,.15,.024],METAL)
    for s in [-1,1]:
        m.box([-.081,.072*s,.002],[.044,.04,.045],DARK)
        m.rod([-.06,.072*s,.002],[-.055,.072*s,.002],.014,RUBBER)
        m.rod([-.055,.072*s,.002],[-.053,.072*s,.002],.010,(62,35,21,4))
        m.rod([-.083,s*.060,.010],[-.083,s*.069,.010],.018,METAL,10)
        m.box([-.084,.047*s,.016],[.026,.012,.010],LIGHT)
        m.box([-.059,s*(.021+gap/2),0],[.018,.025,.036],METAL)
        # paired, tapered black fingers
        m.prism([(x,s*(y+gap/2)) for x,y in [(-.061,.007),(-.059,.032),(-.002,.012),(.003,.006)]],-.011,.011,DARK)
        m.rod([-.041,(.011+gap/2)*s,0],[.002,(.008+gap/2)*s,0],.0034,RUBBER,8)
        m.rod([-.101,s*.022,.031],[-.101,s*.022,.035],.003,BOLT,8)
    m.box([-.142,0,.028],[.042,.045,.02],METAL)
    m.rod([-.134,.013,.038],[-.134,.013,.042],.0037,(165,255,62,3),8)
    return m.mesh()

def servo(m,c,r,length):
    x,y,z=c
    m.rod([x,y-length*.5,z],[x,y+length*.5,z],r,DARK,18)
    for s in [-1,1]:
        j=y+s*length*.5
        m.rod([x,j,z],[x,j+s*.005,z],r*.91,METAL)
        m.rod([x,j+s*.005,z],[x,j+s*.006,z],r*.52,LIGHT)
        for dx,dz in [(1,0),(-1,0),(0,1),(0,-1)]:
            u=[x+r*.71*dx,j+s*.006,z+r*.71*dz]
            m.rod(u,np.add(u,[0,s*.002,0]),.0026,BOLT,6)

@lru_cache(None)
def arm_parts():
    m=Mesh();m.rod([0,0,-.014],[0,0,.036],.046,DARK,24)
    m.rod([0,0,.032],[0,0,.059],.038,METAL,24)
    m.box([.013,0,.076],[.07,.072,.061],DARK)
    servo(m,[.02,0,.1035],.04,.101)
    base=m.mesh()
    m=Mesh();m.box([-.132,0,0],[.251,.05,.051],DARK)
    for s in [-1,1]:
        m.box([-.132,.030*s,0],[.26,.007,.045],METAL)
    m.rod([-.24,-.029,.022],[-.054,-.029,.022],.003,METAL,8)
    m.rod([-.228,.030,.022],[-.022,.030,.022],.003,LIGHT,8)
    m.box([-.132,0,.025],[.218,.032,.005],METAL)
    servo(m,[-.264,0,0],.035,.081)
    upper=m.mesh()
    m=Mesh();m.beam([.007,0,.002],[.234,0,.059],.045,.044,DARK)
    for s in [-1,1]:
        m.beam([.005,s*.027,0],[.239,s*.027,.059],.006,.044,METAL)
        for u in [.07,.175,.205]:
            m.rod([u,.02*s,.24*u+.021],[u,.02*s,.24*u+.026],.003,BOLT,6)
        m.box([.03,.035*s,.009],[.054,.009,.042],DARK,rotation('y',-.24))
    m.beam([.028,0,.031],[.203,0,.073],.032,.008,METAL)
    m.beam([.065,0,.039],[.16,0,.062],.025,.007,LIGHT)
    servo(m,[.245,0,.06],.034,.078)
    # Stencilled name on the forearm
    image=np.zeros((11,78),np.uint8)
    cv2.putText(image,'TROSSEN',(1,10),cv2.FONT_HERSHEY_DUPLEX,.43,255,1)
    for sign in [-1,1]:
        for v,row in enumerate(image):
            inds=np.where(np.diff(np.r_[0,row>0,0]))[0]
            for x,y in inds.reshape(-1,2):
                u=.13-(x+y-71)*.00079*sign
                m.box([u,sign*.031,.24*u+(5-v)*.00175],[(y-x)*.00159,.001,.00185],(165,160,139,3),rotation('y',-.234))
    fore=m.mesh()
    m=Mesh();m.box([.035,0,0],[.074,.057,.056],DARK)
    m.rod([.06775,0,-.032],[.06775,0,.032],.033,METAL,16)
    m.rod([.06775,0,.032],[.06775,0,.034],.028,LIGHT,16)
    m.rod([.06775,0,.034],[.06775,0,.035],.017,METAL,16)
    for s in [-1,1]:
        m.box([.032,s*.034,0],[.085,.008,.039],METAL)
        m.rod([.015,s*.023,.029],[.015,s*.023,.035],.004,BOLT,6)
    return base,upper,fore,m.mesh()

def robot(arm,t,wires=True):
    base,gap,chain=arm
    S,E,W,P,T,m,u,v,w,o=(f[t] for f in chain)
    parts=[transform(mesh,c,R) for mesh,c,R in zip(arm_parts(),[base,S,E,W],[m,u,v,w])]
    parts.append(transform(palm(round(max(0,gap[t]),4)),T,o))
    if wires:
        tube=Mesh()
        # flexible signal cable over the last two joints
        start=W+w@[.012,-.018,.032];end=T+o@[-.084,-.048,.024]
        tube.tube([start,start+w@[.036,-.061,.095],end+o@[.018,-.044,.087],end],.0032)
        tube.tube([E+v@[0,0,.032],E+v@[.08,.037,.081],W+v@[-.13,.04,.013],start],.003)
        tube.tube([base+m@[0,-.045,.03],S+m@[-.08,-.10,0],E+u@[.08,-.075,0],E+v@[0,-.04,0]],.005)
        parts.append(tube.mesh())
    return np.concatenate(parts)
