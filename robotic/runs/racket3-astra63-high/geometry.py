"""Parametric surface models, in mm. Colours are RGB."""
import numpy as np
from functools import lru_cache
from model import unit,rot,phys

X,Y,Z=np.eye(3)
white=(245,241,238);ink=(30,33,39);dark=(47,50,55);joint=(67,72,78)
blue=(153,192,231);grip=(38,124,181)

def signed_power(v,e):return np.sign(v)*abs(v)**e

@lru_cache(maxsize=64)
def triangles(a,b):
    j=(np.arange(a)[:,None]*b+np.arange(b-1)[None,:]).ravel();k=(j+b)%(a*b)
    return np.stack([j,j+1,k,k,k+1,j+1],1).reshape(-1,3).astype('i')

def frame(axis,ref):
    z=unit(axis);r=np.asarray(ref)
    if abs(z@r)>.99:r=X if abs(z[0])<.9 else Y
    y=unit(np.cross(z,r));x=np.cross(y,z)
    return np.stack([x,y,z],1)

class Mesh:
    def __init__(self):self.v=[];self.f=[];self.n=0
    def add(self,v,f):
        self.v.append(v);self.f.append(f+self.n);self.n+=len(v)
    def result(self):return np.vstack(self.v).astype('f'),np.vstack(self.f).astype('i')
    def put(self,mesh,origin,axes=np.eye(3)):
        v,f=mesh;v=v.copy();v[:,:3]=v[:,:3]@axes.T+origin;v[:,3:6]=v[:,3:6]@axes.T;self.add(v,f)
    def surface(self,p,n,c,t):
        a,b=p.shape[:2];v=np.empty((a,b,10),np.float32);v[:,:,:3]=p;v[:,:,3:6]=n;v[:,:,6:9]=c;v[:,:,9]=t
        self.add(v.reshape(-1,10),triangles(a,b))
    def bulb(self,center,radii,c,t=3,N=16,axes=np.eye(3),power=1.):
        a=np.arange(N)[:,None]*(2*np.pi/N);b=np.linspace(-np.pi/2,np.pi/2,N//2+1)[None,:]
        q=np.stack(np.broadcast_arrays(np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)),-1)
        n=unit(signed_power(q,2-power)/radii)@axes.T
        self.surface(center+(signed_power(q,power)*radii)@axes.T,n,c,t)
    def rod(self,p,q,r,c,t=3,N=14,ref=Z,e=1.,cap=.14,taper=1.):
        p=np.asarray(p);q=np.asarray(q);a=frame(q-p,ref);R=np.broadcast_to(r,2)
        ts=np.array([0,cap*.1,cap*.36,cap,1-cap,1-cap*.36,1-cap*.1,1]);sc=np.array([.001,.78,.94,1,1,.94,.78,.001]);sc*=1+(taper-1)*ts
        self.loft(p+ts[:,None]*(q-p),sc[:,None]*R,a[:,0],a[:,1],c,t,N,e)
    def loft(self,path,sizes,d1,d2,c,t=3,N=16,e=1.):
        a=np.arange(N)[:,None,None]*2*np.pi/N;sizes=np.asarray(sizes)
        P=path+signed_power(np.cos(a),e)*sizes[:,0:1]*d1+signed_power(np.sin(a),e)*sizes[:,1:2]*d2
        d=np.diff(P,axis=1);d=unit(d);d=np.concatenate([d[:,:1],d[:,1:]+d[:,:-1],d[:,-1:]],1)
        n=unit(np.cross(np.roll(P,-1,0)-np.roll(P,1,0),d))
        self.surface(P,n,c,t)
    def torus(self,o,axes,R,r,c,t=3,N=36,B=10,vertical=1.):
        a=np.arange(N)[:,None,None]*2*np.pi/N;b=np.linspace(0,2*np.pi,B+1)[None,:,None]
        u=np.cos(a)*axes[:,0]+np.sin(a)*axes[:,1];w=axes[:,2]
        self.surface(o+(R+r*np.cos(b))*u+r*vertical*np.sin(b)*w,unit(np.cos(b)*u+np.sin(b)/vertical*w),c,t)

@lru_cache(None)
def racket(detail=True):
    r=Mesh();phi=np.arange(144)[:,None,None]*2*np.pi/144;v=np.cos(phi)*X+np.sin(phi)*Y
    # rolled rim with a moulding seam
    section=np.array([[92,0],[92.1,4],[93,7],[95.4,9],[98,9.85],[101,10],[104,9.7],[107,8.4],[109,6.5],[110.3,3],[110.7,.8],[111,.2],[111,-.45],[110.5,-.8],[110,-5],[108,-8],[104,-9.8],[99,-10],[95,-9],[92.4,-5],[92,0.]])
    delta=np.gradient(section,axis=0);p=section[:,0:1]*v+section[:,1:2]*Z;n=unit(delta[:,0:1]*Z-delta[:,1:2]*v)
    color=np.array(blue)*np.interp(section[:,1],[-10,0,10],[.63,.86,1.12])[:,None];color[12]*=.78;r.surface(p,n,color,2)
    for s in [-1,1]:
        u=np.linspace(0,1,22)[:,None];path=(-165+83*u)*X+(2+s*(8+5*u+48*u**2.8))*Y
        d=unit(np.gradient(path,axis=0));k=np.cross(Z,d);sizes=np.c_[7+abs(u-.45)**2*9,10.2+2*(u-.4)**2]
        r.loft(path,sizes,k,Z,blue,2,18,.83)
    a=np.array([-246.,2.7,0]);r.bulb(a,15.6,blue,2,30)
    r.rod(a,[-163,2.7,0],15.6,grip,2,32,cap=.04)
    r.rod([-169,2.7,0],[-152.,2.7,0],14.9,blue,2,28,cap=.13,taper=.85)
    if detail:
        for th in np.deg2rad(np.arange(-100,260,40)):
            x=101*np.array([np.cos(th),-np.sin(th),0.]);r.bulb(x+9.95*Z,[2.12,2.12,.24],(66,101,136),5);r.torus(x+10*Z,np.eye(3),2.1,.35,(127,168,202),2,16,6)
        for i in range(9):
            origin=a+i*9.3*X;r.rod(origin,origin+X*9.6,16.05,np.array(grip)*(.97+.045*(i%2)),2,36,cap=.19)
        # woven mesh, two layers of flattened white threads
        for j in range(2):
            t=np.arange(-22,23)*4.05;length=np.sqrt(94**2-t*t);size=1.05
            x=np.stack([-length,length,length,-length],axis=1);y=t[:,None]+np.array([-1,-1,1,1])*size*.5
            p=np.stack([x,y,np.full_like(x,phys["netZ"]+.42*j)],2)@rot([0,0,j*90-1]).T
            vertices=np.empty((len(t),4,10),'f');vertices[:,:,:3]=p;vertices[:,:,3:6]=Z;vertices[:,:,6:9]=[234,230,231];vertices[:,:,9]=4
            f=(np.arange(len(t))[:,None]*4+[0,1,2,2,3,0]).reshape(-1,3);r.add(vertices.reshape(-1,10),f)
    return r.result()

@lru_cache(None)
def ball():
    r=Mesh();r.bulb(np.zeros(3),phys["ballRadius"],[255,206,35],1,64);return r.result()


def shell(r,p,q,w,h,top,detail):
    # dark undercut, with the ceramic cowl on top
    ax=frame(q-p,top);x,y,z=ax.T
    r.rod(p,q,[h,w],ink,5,18,top,.64,.26,.93)
    r.rod(p+x*h*.24,q+x*h*.24,[.90*h,1.025*w],white,3,32,top,.55,.26,.94)
    if detail:
        for f in [.23,.75]:
            pt=p+f*(q-p)+x*h*.4
            for s in [-1,1]:r.bulb(pt+s*y*w*(1.-.05*f),2.4,dark,5,12)
        r.rod(p+.3*(q-p)+x*h*1.145,p+.72*(q-p)+x*h*1.145,[.5,w*.55],(224,223,219),3,10,x,.65)

def finger(r,p,q,w,top,detail,tip=True,led=False):
    a=frame(q-p,top);x,y,z=a.T
    r.rod(p-z*4,q+z*(8 if tip else 1.5),[w*.95,w],ink,5,12,x,.76,.32,.79 if tip else .96)
    r.rod(p+2*z+x*w*.23,q+z*(8 if tip else -1)+x*w*.27,[w*.84,w*1.02],white,3,18,x,.63,.32,.75 if tip else .96)
    if detail:
        r.rod(p-y*(w+1),p+y*(w+1),w*.76,dark,5,12,x)
        for s in [-1,1]:
            r.bulb(p+y*s*(w+1),[2.7,2.7,2.7],joint,5,10)
        if tip:
            r.torus(p+z*3,a,w*.98,1.25,ink,5,16,5)
            r.bulb(p+x*w*1.15+z*3,2.1,ink,5,10)
        if led:
            r.bulb(p+z*8+x*w*1.05,[2.2,3.,3.],(58,225,72),7,10,a)
            r.torus(p+x*w*1.37+3*z,frame(y,x),5,1.4,ink,5,18,6)


def forearm(r,origin,sign):
    # Wrist bearing, cuff and actuator housing
    d=unit(np.array([sign*1.,-.54,.15]));ax=frame(d,Z)
    def at(t):return origin+t*d
    r.bulb(origin,28,ink,5,24)
    r.rod(origin,at(60),29,dark,5,24,cap=.05)
    for z,radius,c in [(24,30,joint),(31,30,ink),(35,30,joint),(44,31,ink)]:
        r.torus(at(z),ax,radius,2.5,c,5,28,8)
    r.rod(at(48),at(218),35,white,3,32,cap=.078,taper=1.09)
    for t in [61,199]:
        r.torus(at(t),ax,35 if t<100 else 37.5,1.,(142,142,145),6,32,6)
        for u in (ax[:,0],ax[:,1],-ax[:,1]):
            r.bulb(at(t+4)+u*(34 if t<100 else 36),2.45,dark,5,10)
    r.rod(at(200),at(285),33,dark,5,26)
    r.rod(at(250),at(435),38,white,3,26)


def robot(scene,hands,i,detail):
    l,(org,A,q),g,(ro,B,qr)=hands
    # right hand in its local pinch frame. z points towards the table
    r=Mesh();tips=(g[i,:,:3]-ro[i])@B[i];wr=np.array([-85.,-4,-91]);base=np.array([-22.,18.,-64]);up=unit(np.array([.18,.22,-.97]))
    forearm(scene,ro[i]+B[i]@wr,1.)
    shell(r,wr,base,41,26,up,detail)
    for j,tip in enumerate(tips[2:]):
        p=base+(1.5-j)*19*np.array([.83,-.48,-.23]);elbow=p*.54+tip*.46+np.array([-2,9,-4]);top=unit(np.array([.3,.49,-.8]))
        finger(r,p,elbow,10.,top,detail,False);finger(r,elbow,tip,10.1,top,detail,True,j==0)
    tip=tips[:2].mean(0)+X*3;p=wr*.61+base*.39+[-4,-28,16];elbow=tip+[-39,-3,-13]
    toward=unit(-Y-.54*Z+.8*X)
    r.bulb(p,19,ink,5,20);finger(r,p,elbow,15,toward,detail,False,True);finger(r,elbow,tip,12.5,toward,detail,True,True)
    scene.put(r.result(),ro[i],B[i])
    # left palm and curled fingers
    r=Mesh();local=(l[i,:,:3]-org[i])@A[i];local=local.reshape(4,-1,3)
    wrist=np.array([-51.,-34.,55.]);base=np.array([13.,9.,46.]);up=unit(np.array([.12,-.23,.87]))
    forearm(scene,org[i]+A[i]@wrist,-1.)
    shell(r,wrist,base,41,24,up,detail)
    for j,pts in enumerate(local):
        p=np.array([pts[0,0],11.,39.]);kn=pts[0];tip=pts[1];n=unit(.8*Y+.3*Z)
        finger(r,p,kn,9.4,n,detail,False);finger(r,kn,tip,9.6,Y,detail,True,j==0)
        if np.linalg.norm(tip-kn)<10:r.bulb(kn,9.,ink,5)
    tip=local[0,4]-Z*4;p=np.array([-48.,-31.,34.]);elbow=.55*p+.45*tip+[0,-15,-7]
    n=unit(-Y+.42*Z)
    r.bulb(p,15,ink,5,16);finger(r,p,elbow,16,n,detail,False,True);finger(r,elbow,tip,12,n,detail,True)
    scene.put(r.result(),org[i],A[i])
