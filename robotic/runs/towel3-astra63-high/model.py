"""Procedural YAM visual model. Each rigid mesh is built once in joint space."""
from functools import lru_cache
import numpy as np
from scene import rot

# albedo, specular strength and exponent
materials=np.array([
    [0,0,0,0,0], [0,0,0,0,0], [14,18,20,70,32], [23,28,30,96,46],
    [218,226,245,59,26], [90,98,113,70,16], [152,161,180,100,27],
    [55,240,128,0,0], [9,11,13,15,12], [45,26,14,36,25],
    [18,21,28,54,43], [41,62,79,100,60], [236,249,255,50,32],
    [25,32,38,15,12], [95,148,145,0,0], [236,67,30,0,0]],'f')
BLACK,COAT,WHITE,STEEL,SILVER,LED,RUBBER,BRONZE,CORD,GLASS,IVORY,DARK,GLINT,RED=range(2,16)


def normalize(v):
    return v/np.maximum(1e-10,np.linalg.norm(v,axis=-1,keepdims=True))

@lru_cache(None)
def faces(h,w,mat,loop=False):
    a=np.arange(h*w,dtype=np.int32).reshape(h,w)[:-1]
    b=np.roll(a,-1,axis=1)
    if not loop:a=a[:,:-1];b=b[:,:-1]
    c=a+w;d=b+w;id=np.full_like(a,mat)
    return np.stack([a,b,d,id,a,d,c,id],-1).reshape(-1,4)

class Geometry:
    def __init__(self):
        self.v=[];self.t=[];self.count=0
    def add(self,v,t):
        self.v.append(v)
        self.t.append(t+np.array([self.count]*3+[0],'i'))
        self.count+=len(v)
    def mesh(self):
        return np.vstack(self.v).astype('f',copy=False),np.vstack(self.t)
    def place(self,mesh,o,R):
        v,t=mesh
        u=v.copy();u[:,:3]=v[:,:3]@R.T+o;u[:,3:6]=v[:,3:6]@R.T
        self.add(u,t)
    def sheet(self,p,n,mat,loop=False,tex=None):
        h,w,_=p.shape;v=np.zeros((h,w,8),'f')
        v[:,:,:3]=p;v[:,:,3:6]=n
        if tex is not None:v[:,:,6:]=tex
        self.add(v.reshape(-1,8),faces(h,w,mat,loop))
    def loft(self,centers,sizes,mat=BLACK,r=4,R=np.eye(3),pos=(0,0,0),steps=3):
        # rounded rectangular sections perpendicular to local X
        centers=np.array(centers);sizes=np.asarray(sizes)
        ph=(np.arange(4)[:,None]+np.linspace(0,1,steps)[None,:]).ravel()*np.pi/2
        dirs=np.stack([np.cos(ph),np.sin(ph)],-1)
        corner=np.repeat([[1,1],[-1,1],[-1,-1],[1,-1]],steps,axis=0)
        radii=np.minimum(sizes.min(1)*.5,r)[:,None,None]
        q=centers[:,None,:]+np.zeros((len(centers),len(ph),3))
        q[:,:,1:]+=(sizes[:,None,:]*.5-radii)*corner+radii*dirs
        slopes=normalize(np.diff(q,axis=0));slope=normalize(np.concatenate([slopes[:1],slopes[:-1]+slopes[1:],slopes[-1:]],0))
        n=np.zeros_like(q);n[:,:,1:]=dirs;n=normalize(n-slope*(n*slope).sum(-1,keepdims=True))
        p=q@R.T+pos;n=n@R.T
        self.sheet(p,n,mat,True)
        for j,sign in [(0,-1),(-1,1)]:
            self.sheet(np.stack([p[j],np.broadcast_to(p[j].mean(0),p[j].shape)]),R[:,0]*sign,mat,True)
    def box(self,p,size,mat=BLACK,r=2,R=np.eye(3)):
        l,w,h=np.array(size)*.5;t=min(r*.55,l*.45,w*.45,h*.45)
        self.loft([[-l,0,0],[-l+t,0,0],[l-t,0,0],[l,0,0]],np.array([[w-t,h-t],[w,h],[w,h],[w-t,h-t]])*2,mat,r,R,p)
    def cyl(self,p,axis,r,length,mat=BLACK,k=16):
        u=normalize(np.array(axis));a=normalize(np.cross(u,[0,0,1] if abs(u[2])<.9 else [0,1,0]));b=np.cross(u,a)
        ph=np.arange(k)[:,None]*2*np.pi/k
        d=np.cos(ph)*a+np.sin(ph)*b
        rr=min(r*.13,length*.2,2.5);l=length*.5
        radial=np.array([0,r-rr,r,r,r-rr,0])[:,None,None]
        q=p+np.array([-l,-l,rr-l,l-rr,l,l])[:,None,None]*u+d*radial
        n=normalize(np.stack([d*0-u,d*.36-u,d-u*.25,d+u*.25,d*.36+u,d*0+u]))
        self.sheet(q,n,mat,True)
    def wire(self,path,r=3,mat=CORD):
        p=np.array(path);d=normalize(np.gradient(p,axis=0))
        # parallel transport a circular cross section
        a=np.cross(d[0],[.34,.56,.76]);basis=[]
        for t in d:
            a=a-t*(t@a);a/=max(1e-8,np.linalg.norm(a));basis.append(a)
        a=np.array(basis);b=np.cross(d,a)
        phi=np.arange(8)[:,None]*np.pi/4
        n=np.cos(phi)*a[:,None]+np.sin(phi)*b[:,None]
        self.sheet(p[:,None]+n*r,n,mat,True)

X=[1,0,0];Y=[0,1,0];Z=[0,0,1]

def curved(a,b,c,d,n=21):
    t=np.linspace(0.,1.,n)[:,None]
    return (1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t*t*c+t**3*d

@lru_cache(None)
def parts():
    base=Geometry()
    base.box([0,0,4],[88,108,10],COAT,4)
    for i in [-1,1]:
        for j in [-1,1]:base.cyl([36*i,42*j,10],Z,5,4,STEEL,8)
    base.cyl([0,0,32],Z,49,48,BLACK,24)
    base.cyl([0,0,58],Z,43,10,COAT,24)
    base.box([10,0,80],[68,89,44],BLACK,12)
    base.cyl([20,0,104],Y,31,80,BLACK,24)
    upper=Geometry()
    upper.cyl([0,0,0],Y,32,81,COAT,24)
    upper.box([-34,0,0],[68,64,69],BLACK,10)
    upper.loft([[-234,0,0],[-230,0,0],[-207,0,0],[-148,0,-3],[-108,0,-3],[-74,0,0],[-48,0,0]],[[54,58],[58,61],[58,59],[52,51],[55,53],[65,60],[62,59]],WHITE,11)
    for s in [-1,1]:
        for x in [-218,-207,-73]:
            upper.cyl([x,0,s*30],Z,3.5,2.5,STEEL,8)
            upper.cyl([x,0,s*31],Z,2,2,BLACK,6)
    upper.box([-79,0,0],[4,65,60],WHITE,6)
    elbow=Geometry()
    # elbow with the forearm offset from the elbow axis
    elbow.cyl([0,0,0],Y,35,83,BLACK,24)
    for s in [-1,1]:
        elbow.cyl([0,s*42,0],Y,33,4,DARK,24)
        elbow.box([5,s*35,40],[64,20,117],BLACK,10,rot('Y',.19))
        for a in np.arange(6)*np.pi/3:
            elbow.cyl([24*np.cos(a),s*45,24*np.sin(a)],Y,3,2,COAT,8)
    for sign in [-1,1]:
        elbow.box([4,sign*44,36],[58,5,98],BLACK,7,rot('Y',.19))
        for u in (0,15,30):
            elbow.cyl([u-15,sign*47,2],Y,2.8,1.75,RUBBER,8)
            elbow.cyl([u-15,sign*47,13],Y,2.8,1.75,RUBBER,8)
    elbow.cyl([18,0,60],Y,28,73,COAT,20)
    elbow.loft([[24,0,60],[37,0,60],[63,0,60],[96,0,63],[128,0,65],[164,0,65],[197,0,63],[224,0,60],[235,0,60]],[[48,52],[56,59],[56,56],[51,49],[48,49],[49,51],[50,52],[48,50],[44,46]],WHITE,10)
    for y in [-13,13]:
        for x in [51,65]:elbow.box([x,y,88],[7,7,1.3],STEEL,.7)
    # moulding seams and cable ties
    for sign in [-1,1]:
        elbow.loft([[47,sign*27,71],[76,sign*26,71],[123,sign*24,74],[174,sign*24,73],[208,sign*24,70]],[[1.8,2.5]]*5,WHITE,.7)
    elbow.box([148,0,65],[5,51,53],IVORY,7)
    elbow.box([150,0,123],[2,3,66],IVORY,1,rot('Y',-.17))
    elbow.cyl([244,0,60],Y,26,54,BLACK,20)
    elbow.box([239,0,60],[20,45,47],COAT,6)
    wrist=Geometry()
    wrist.cyl([0,0,0],Y,25,65,COAT,20)
    for s in [-1,1]:
        wrist.cyl([0,s*33,0],Y,19,3,BLACK,20)
        wrist.box([32,s*27,2],[70,7,41],BLACK,4)
    wrist.box([56,0,16],[56,53,65],BLACK,5)
    wrist.cyl([65,0,50],Z,28,21,COAT,24)
    wrist.box([53,0,71],[50,47,64],BLACK,7)
    wrist.cyl([53,0,104],Z,21,3,DARK,24)
    wrist.cyl([54,24,89],Y,2.5,2,LED,8)
    wrist.box([49,0,35],[58,50,12],COAT,4)
    for s in [-1,1]:
        for u in [37,66]:
            wrist.cyl([u,s*25,34],Y,3,2,STEEL,10)
            wrist.cyl([u,s*26,34],Y,1.8,1.5,RUBBER,6)
        wrist.cyl([43,s*24,83],Y,2.5,1.5,LED,8)
    yaw=Geometry()
    yaw.cyl([0,0,0],Z,26,58,COAT,24)
    yaw.cyl([30,0,0],X,24,62,BLACK,20)
    yaw.cyl([54,0,0],X,24.8,12,COAT,24)
    yaw.cyl([61,0,0],X,23.4,5,STEEL,24)
    for a in np.arange(8)*np.pi/4:
        yaw.cyl([53,24.5*np.cos(a),24.5*np.sin(a)],[0,np.cos(a),np.sin(a)],2.4,2,DARK,8)
    yaw.cyl([59,9,-24], [0,1,-1],2.8,5,LED,8)
    yaw.cyl([60,22,6],[0,1,.3],2.6,5,LED,10)
    for q in [-14,14]:
        yaw.box([40,q,-17],[26,13,9],BLACK,2)
    hand=Geometry()
    hand.cyl([-98,0,0],X,23,16,BLACK,20)
    hand.box([-79,0,-10],[33,91,55],BLACK,3)
    hand.box([-64,0,-8],[16,115,49],COAT,2)
    hand.box([-56,0,0],[6,108,11],STEEL,1)
    hand.box([-53,0,0],[4,107,6],BLACK,1)
    hand.box([-78,0,40],[32,41,57],COAT,3,rot('Y',.14))
    hand.box([-72,0,68],[25,44,34],BLACK,3,rot('Y',.36))
    hand.box([-65,0,81],[23,55,23],SILVER,5,rot('Y',.28))
    hand.box([-54,0,77],[4,50,17],DARK,2,rot('Y',.28))
    for y in [-16,0,16]:
        hand.cyl([-53,y,78],X,5,3,GLASS,12)
        hand.cyl([-51,y,78],X,2,1,GLINT,8)
    for sy in [-1,1]:
        hand.box([-81,sy*21,49],[31,3,32],BLACK,1,rot('Y',.28))
        for u in [-89,-76]:hand.cyl([u,sy*23,50],Y,2.1,2.8,COAT,10)
        hand.box([-56,sy*48,-3],[6,8,34],DARK,2)
        hand.cyl([-48,sy*44,-4],X,3.8,4,BLACK,10)
    hand.cyl([-65,14,91],Z,3.6,1.8,GLINT,12)
    for s in [-1,1]:
        for x in [-84,-73]:
            hand.cyl([x,s*17,51],Y,2.8,2,BLACK,8)
    return [part.mesh() for part in [base,upper,elbow,wrist,yaw,hand]]

@lru_cache(None)
def finger(extent,s):
    a,b,c=extent;f=Geometry()
    f.box([-a-3,-s*9,-2],[18,30,38],BLACK,2)
    f.box([-a+4,0,0],[13,b*2,c*2],COAT,3)
    f.box([0,-s*(b-1.5),0],[a*2,3.5,c*2],RUBBER,2)
    f.box([0,-s*(b-4),0],[a*2,2,c*2-1],COAT,1)
    for side in [-1,1]:
        f.box([0,1.2,side*(c-2.8)],[a*2-1,b,4],BLACK,1,rot('Z',-s*.17))
    f.box([a-3,0,0],[5,8,c*2-1],BLACK,2)
    f.box([-4,2,0],[38,b,4],COAT,1,rot('Z',-s*.17))
    for z in (-13,13):
        f.cyl([-a+5,s*b,z],Y,2.6,2,STEEL,8)
        f.cyl([-a+5,s*(b+1),z],Y,1.5,2,BLACK,6)
    return f.mesh()


def robot(geo,arms,boxes,j):
    for h,(points,Rs,grip) in enumerate(arms):
        ps=[v[j] for v in points];rs=[v[j] for v in Rs]
        for mesh,p,r in zip(parts(),ps,rs):geo.place(mesh,p,r)
        for k,s in enumerate([-1,1]):
            b=boxes[j,h*2+k];geo.place(finger(tuple(b[4]),s),b[0],b[1:4].T)
        _,shoulder,e,w,y,t=ps
        _,r2,r3,r4,r5,r=rs
        # Harnesses on opposite sides of the two wrists. A quartic curve
        # with control points in the frames of the wrist and forearm.
        if h:
            plug=t+r@[-93,-2,82]
            anchor=e+r3@[146,-7,95]
            a=plug+r5@[-5,18,14]+r@[-30,221,-3]+[-14,-13,-3]
            b=y+r5@[51,59,-108]+r4@[-115,24,-58]+[40,8,-16]
            c=w+r4@[-19,45,12]+r5@[-1,-6,7]+[-55,21,7]
        else:
            plug=t+r@[-95,18,79]
            anchor=e+r3@[141,3,95]
            a=plug+r5@[-4,-71,-11]+r@[-4,-31,-14]+[-16,-36,-1]
            b=y+r5@[5,-114,-109]+r4@[17,-6,-9]+[9,-23,-5]
            c=w+r4@[4,-78,12]+r5@[-19,-14,12]+[18,2,-9]
        z=np.linspace(0,1,29)[:,None]
        path=((1-z)**4*plug+4*(1-z)**3*z*a+6*(1-z)**2*z*z*b+4*(1-z)*z**3*c+z**4*anchor)
        geo.wire(path,3.15)
        geo.wire(curved(y+r5@[59,-9,-12],y+r5@[62,-8,-85],w+r4@[47,12,-56],w+r4@[37,18,6],14),2.3)
        geo.wire([t+r@[-73,0,79],plug],5.8,BLACK)
        geo.wire(curved(anchor,e+r3@[83,0,111],e+r3@[5,0,100],e+r3@[0,0,62]),3.6)
        geo.wire(curved(y+r5@[20,-13,-21],y+r5@[22,-15,-63],w+r4@[16,-13,-41],w+r4@[1,-22,-19],12),2.6)
        geo.wire(curved(w+r4@[10,27,15],w+r4@[15,60,62],w+r4@[54,59,119],w+r4@[53,26,91],12),2.)
        geo.wire(curved(e+r3@[20,21,79],e+r3@[-134,114,44],shoulder+r2@[-152,106,-82],shoulder+r2@[-5,44,0]),3.)
