"""Surface models. Meshes are built in mm, then posed in robot space (m).
Colors are BGR. 1 ball, 2 frame, 3 handle, 4 net, 5/6 hands, 7 props, 8 lights.
"""
import numpy as np
from functools import lru_cache
from model import unit,rot,RIM,BALL,CAM
from settings import PHYS


@lru_cache(None)
def grid(n,m,closed=False):
    v=np.arange(n*m,dtype=np.int32).reshape(n,m)
    if closed: v=np.c_[v,v[:,0]]
    a,b,c,d=[z.ravel() for z in [v[:-1,:-1],v[:-1,1:],v[1:,:-1],v[1:,1:]]]
    return np.stack([a,b,c,b,d,c],1).reshape(-1,3)


def spow(x,e):return np.sign(x)*np.abs(x)**e

@lru_cache(None)
def rounded(n,m,e):
    th=np.linspace(0,2*np.pi,m,endpoint=False);a,b=np.cos(th),np.sin(th)
    th=np.linspace(-np.pi/2,np.pi/2,n+1)[:,None];u,v=np.cos(th),np.sin(th)
    x=np.stack([u*a,u*b,v+0*a],-1)
    return spow(x,e),spow(x,2-e)


def frame(z,hint=(0,0,1)):
    z=unit(np.array(z));x=np.cross(z,hint)
    if np.linalg.norm(x)<.02: x=np.cross(z,(0,1,0))
    x=unit(x);return np.stack([x,np.cross(z,x),z],1)

class Mesh:
    def __init__(self,tag):
        self.tag=tag;self.v=[];self.i=[];self.n=0
    def surf(self,points,normal,col,spec=8,closed=True,tex=None,idx=None,tag=None):
        if idx is None: idx=grid(*points.shape[:2],closed)
        v=np.empty((points.size//3,13),np.float32)
        v[:,:3]=points.reshape(-1,3);v[:,3:6]=np.broadcast_to(normal,points.shape).reshape(-1,3)
        v[:,6:9]=np.broadcast_to(col,points.shape).reshape(-1,3)
        v[:,9]=spec;v[:,10]=self.tag if tag is None else tag
        if tex is None:v[:,11:]=0
        else:v[:,11:]=tex.reshape(-1,2)
        self.v.append(v);self.i.append(idx+self.n);self.n+=len(v)
    def add(self,part,at=(0,0,0),r=None,scale=1):
        v,i=part;v=v.copy()
        if r is not None:
            v[:,:3]=v[:,:3]@r.T;v[:,3:6]=v[:,3:6]@r.T
        if scale!=1:v[:,:3]*=scale
        v[:,:3]+=at;self.v.append(v);self.i.append(i+self.n);self.n+=len(v)
    def done(self):return np.concatenate(self.v),np.concatenate(self.i)
    def orb(self,p,r,col,spec=8,e=1,A=None,n=10,m=16,tag=None):
        x,y=rounded(n,m,e);q=x*r;s=unit(y/r)
        if A is not None:q=q@A.T;s=s@A.T
        self.surf(q+p,s,col,spec,tag=tag)
    def tube(self,p1,p2,r,col,spec=12,div=16,cap=.28,shape=1,hint=(0,0,1),r1=None):
        p1=np.array(p1);p2=np.array(p2);A=frame(p2-p1,hint);z=A[:,2];length=np.linalg.norm(p2-p1)
        r=np.broadcast_to(r,(2,));r1=r if r1 is None else np.broadcast_to(r1,(2,))
        t=np.arange(div)*2*np.pi/div
        xy=np.stack([np.cos(t),np.sin(t)],1)
        points=spow(xy,shape);norm=spow(xy,2-shape)
        l=min(r)*cap;k=min(r1)*cap
        ss=np.array([0,.68,.95,1,1,.95,.68,0])[:,None,None]
        a=np.array([-l,-l*.74,-l*.30,0,length,length+k*.3,length+k*.74,length+k])[:,None,None]
        diam=np.stack([r]*4+[r1]*4)[:,None,:]
        P=(ss*diam*points)@A[:,:2].T+a*z+p1
        nd=unit((norm/diam)@A[:,:2].T)
        n0=np.array([-1,-.8,-.39,0,0,.39,.8,1.])[:,None,None] if cap>.12 else np.array([-1,-1,-.92,0,0,.92,1,1.])[:,None,None]
        N=nd*np.sqrt(1-n0**2)+n0*z
        self.surf(P,N,col,spec)
    def curved(self,pts,r,col,spec=18,div=12,hint=(0,0,1),height=1.):
        pts=np.array(pts);D=unit(np.gradient(pts,axis=0));u=unit(np.cross(D,hint));v=unit(np.cross(D,u));t=np.arange(div)*np.pi*2/div
        W=u[:,None,:]*np.cos(t)[None,:,None];H=v[:,None,:]*np.sin(t)[None,:,None];N=unit(W+H/height)
        self.surf(pts[:,None,:]+(W+H*height)*np.asarray(r).reshape(-1,1,1),N,col,spec)


def join(*parts):
    m=Mesh(0)
    for p in parts:m.add(p)
    return m.done()


def racket():
    m=Mesh(2);blue=[229,195,157];lip=[184,141,98];rd=RIM*1000
    # Rounded, two-part injection moulded hoop with a raised seam
    t=np.linspace(0,2*np.pi,161);a=np.stack([np.cos(t),np.sin(t),0*t],1)[:,None,:]
    v=np.arange(24)*np.pi*2/24;co,si=np.cos(v),np.sin(v);z=np.array([0,0,1.])
    def ring(radius,width,height,offset,color):
        X=(radius+width*spow(co,.82))[None,:,None]*a+((height*spow(si,.82)+offset)[None,:,None])*z
        N=unit(spow(co,1.18)[None,:,None]*a+.74*spow(si,1.18)[None,:,None]*z)
        m.surf(X,N,color,52)
    cols=np.array([blue if k>-.15 else [211,161,116] for k in si])
    ring(rd,9.1,12.8,0,cols)
    ring(rd+8.8,.92,.64,-2,[238,192,143]);ring(rd-8.6,.7,.8,.7,[227,201,176])
    for angle in np.arange(9)*2*np.pi/9:
        p=rd*np.array([np.sin(angle),np.cos(angle),0.])
        m.orb(p+[0,0,12.4],(2.85,2.85,.68),[163,128,90],3,n=5,m=10)
        m.orb(p+[0,0,12.82],(2.2,2.2,.48),[116,85,52],6,n=5,m=10)
        m.orb(p+[0,0,13.13],(1.25,1.25,.37),[157,123,81],25,n=4,m=9)
    # Punched white net with a slight sag
    x=np.linspace(-102,102,56);xx,yy=np.meshgrid(x,x);rr=xx**2+yy**2
    zz=1000*(PHYS['netZ']-PHYS['sag']*(1-rr/rd**2))
    P=np.stack([xx,yy,zz],-1);idx=grid(len(x),len(x));idx=idx[(rr.ravel()[idx]<105**2).all(1)]
    tex=np.stack([xx+.022*yy,yy-.022*xx],-1)*.001
    m.surf(P,z,[243,242,239],16,idx=idx,tex=tex,tag=4)
    # split yoke, Bezier profiles at the throat
    m.tag=3
    v=np.linspace(0,1,33);t=v[:,None];
    for side in [1,-1]:
        xy=((1-t)**3*np.array([64,89])+3*(1-t)**2*t*np.array([25,112])+3*(1-t)*t**2*np.array([8,133])+t**3*np.array([7,184]))
        pts=np.c_[xy[:,0]*side,xy[:,1],0*v]
        m.curved(pts,7.1+1.3*np.cos(2*np.pi*v),blue,36,18,height=1.42)
    m.tube([0,172,0],[0,186,0],(15.5,13.4),blue,35,cap=.12,shape=.81)
    m.tube([0,178,0],[0,261,0],(16,15),[153,96,23],8,shape=.67,cap=.18)
    for j in range(9):
        y=179+j*9;rad=15.4+(abs(j-4)/4)**2*1.65
        m.tube([0,y,0],[0,y+8.2,0],(rad+1,rad),[159-4*(j%2),104-3*(j%2),29],9,20,cap=.045,shape=.69)
    m.tube([0,259,0],[0,267,0],(16,15),blue,31,22,cap=.23,shape=.87)
    m.orb([0,267,0],(15.7,13.7,15),blue,32,1,n=15,m=18)
    m.tube([0,280,0],[0,281,0],(6,5),lip,18,cap=.2)
    return m.done()


def ball_model():
    m=Mesh(1);m.orb([0,0,0],BALL*1000,[24,196,242],7,n=36,m=56);return m.done()


WHITE=[234,232,231]; PEARL=[214,211,206]; GREY=[66,63,61]; DARK=[32,29,28]; RUBBER=[19,18,18];STEEL=[121,117,117]

def arm(m,wrist,elbow,shoulder):
    # Cuffed wrist and two tone forearm barrel. Upper arm continues out of shot.
    u=unit(elbow-wrist);length=np.linalg.norm(elbow-wrist)
    m.orb(wrist,29,DARK,18)
    m.tube(wrist+u*5,wrist+u*42,31,GREY,23,div=20)
    for t in [10,16,22,28]:
        m.tube(wrist+u*t,wrist+u*(t+3),31.7,RUBBER,16,cap=.04)
    m.tube(wrist+u*36,elbow-u*8,33.5,WHITE,39,div=20,cap=.24,r1=42)
    m.tube(wrist+u*41,wrist+u*48,35.5,[139,139,137],28,cap=.12)
    m.tube(elbow-u*37,elbow-u*31,42,GREY,29,cap=.09)
    # access panels, endcap and a stripe on the wrist
    q=frame(u);v=q[:,1];w=q[:,0]
    m.tube(wrist+u*51,wrist+u*54,34.7,DARK,12,22,.04)
    for t,a in [(.28,35.2),(.69,39.6)]:
        for side in [-1,1]:m.orb(wrist+u*length*t+w*a*side,2.85,STEEL,27,n=6,m=9)
    for side in [-1,1]:
        m.tube(wrist+u*51+v*33.8*side,elbow-u*39+v*40.4*side,1.4,[147,146,145],19,div=8)
    m.orb(elbow,44,DARK,22,n=16,m=20)
    m.tube(elbow-w*42,elbow+w*42,30,PEARL,24,cap=.08)
    m.tube(elbow-w*46,elbow+w*46,23,GREY,26,cap=.08)
    m.tube(elbow-w*48,elbow+w*48,16,WHITE,24,cap=.11)
    m.tube(elbow,shoulder,43,PEARL,39,div=22,cap=.4,r1=50)


def finger(m,b,e,r,up=(0,0,1),light=False):
    # rubber underpad, split plastic outer casing, hinge and screw
    b,e=np.array(b),np.array(e);z=unit(e-b);n=unit(np.cross(z,np.cross(up,z)))
    if not n.any():n=frame(z)[:,1]
    axis=unit(np.cross(n,z));D=e-b
    m.orb(b,r*1.03,DARK,11,n=7,m=11)
    m.tube(b+.06*D,e-n*r*.32,(r,r*.78),DARK,10,div=12,cap=.55,shape=.7,hint=n,r1=(r*.86,r*.65))
    m.tube(b+.10*D+n*r*.47,e+n*r*.23,(r*.94,r*.56),WHITE,33,div=12,cap=.55,shape=.68,hint=n,r1=(r*.76,r*.48))
    m.tube(b-axis*(r+.6),b+axis*(r+.6),r*.54,GREY,24,div=10,cap=.12)
    m.tube(b-axis*(r+1.1),b+axis*(r+1.1),r*.34,STEEL,36,div=10,cap=.15)
    if light:
        m.orb(b+.69*D+n*(r*.83),(3,4,2),[89,235,122],0,A=frame(n),n=6,m=10,tag=8)


def right_shell(h,i):
    m=Mesh(6);c=h.curl[i];o=1-c;f=h.f[i]
    # four fingers opposite the thumb, all attached to the metacarpal housing.
    base=np.array([8,-96,58]);wrist=np.array([5,-147,75])
    m.orb(base,(42,57,25),DARK,15,.62,n=17,m=24)
    A=rot([-.12,-.16,-.09])
    m.orb(base+[0,-2,10],(45,59,23),WHITE,35,.52,A,n=20,m=32)
    m.orb(base+[0,-24,28],(32,28,5),PEARL,32,.59,A,n=9,m=18)
    for x in [-25,-3,17]:m.orb([x+8,-62,85+x*.16],(1.8,2.2,1.3),GREY,8,n=4,m=9)
    for y in [-82,-117]:m.orb([-36,y,65],(1.6,2.35,2.35),GREY,9,n=7,m=9)
    m.tube(wrist,base+[2,-24,1],25,DARK,13)
    # Pad centers from the same finger articulation used in dynamics.
    t=h.collect[2][0][i];tt=h.collect[4][0][i]
    for j in range(4):
        r=np.array([32-15*j,-57-4*(j-1)**2,61-4*j])
        curl=(f[4+2*j]-.5*(f[4]+f[6]))*.16
        tip=np.array([t[0]+j*2.2+1-curl,24-j*11-1.9*max(0,j-1)**2,t[2]+7+o*13+np.array([6,0,2,-6])[j]])
        joint=(r+tip)*.5+[8+5*o,4,9]
        finger(m,r,joint,10.3,[.14,0,1]);finger(m,joint,tip,10.1,[.1,0,1],j==0)
    # the opposed thumb has a wide double-layer distal pad
    root=np.array([-27,-100,40.]);tip=np.array([tt[0]-1+o*9,13+o*29,tt[2]+5+o*32]);
    joint=tip+[-4,-46,2];ankle=root+[-4,10,-9]
    m.orb(ankle,(20,21,19),GREY,18)
    finger(m,ankle,joint,15.5,[-.99,0,.16],True)
    finger(m,joint,tip,13.5,[-.98,0,.22],False)
    m.tube(joint+[5,4,3],tip+[4,-3,5],(9,6),DARK,14,cap=.41,hint=(0,0,1))
    # rubber retaining loop
    t=np.linspace(0,2*np.pi,21);pts=joint+np.stack([np.cos(t)*13,1.5*np.sin(t),np.sin(t)*15-2],1)
    m.curved(pts,1.4,RUBBER,8,8,hint=(0,1,0))
    return m.done(),wrist


def left_shell(h,i):
    m=Mesh(5);c=h.curl[i];o=1-c
    base=np.array([4,12,47.]);wrist=np.array([-8,77,64.])
    m.orb(base,(44,54,23),RUBBER,12,e=.54,n=16,m=28)
    m.orb(base+[0,1,12],(45.3,56,18),WHITE,38,.52,rot([.07,-.10,.08]),n=20,m=36)
    m.orb(base+[1,16,25],(34,31,5),[224,222,223],32,.62,n=12,m=20)
    for x in [-25,-4,17]:m.orb([x,-18,74+x*.1],(2.1,1.7,2.2),GREY,4,n=6,m=10)
    m.tube(wrist,base+[0,22,-4],26,DARK,16)
    for j,(b,k,a,t,q) in enumerate(h.collect):
        y=b[i,1]; kn=np.array([30,y,41.])
        hinge=k[i]+[8,0,1]
        fold=a[i]+[7,0,0]
        tip=t[i]+[1,0,2]
        finger(m,kn,hinge,10.2,[.85,0,.62]);finger(m,hinge,fold,10.1,[1,0,-.3],j==0)
        finger(m,fold,tip,9.1,[.45,0,-.9])
    # long opposed thumb crossing the handle
    root=np.array([-37,19,43]); joint=h.collect[1][-1][i]+[-12,14,3]
    tip=h.collect[0][-1][i]+[-9,-19,0]
    m.orb(root,(21,20,18),GREY,21)
    finger(m,root,joint,16,[-1,0,.2],True)
    finger(m,joint,tip,14,[-1,0,.14],True)
    return m.done(),wrist


class Models:
    def __init__(self,l,h):
        self.l=l;self.h=h;self.ball=ball_model();self.rac=racket()
    def frame(self,s,i):
        m=Mesh(0)
        m.add(self.rac,s[3:6],s[6:15].reshape(3,3).T,.001)
        m.add(self.ball,s[:3],scale=.001)
        for j,H in enumerate((self.l,self.h)):
            if j:
                shell,w=right_shell(H,i);p=H.x[i];u=H.u[i];sgn=-1
            else:
                shell,w=left_shell(H,i);p=H.padX[i];u=H.padU[i];sgn=1
            m.add(shell,p,u,.001)
            wrist=p+u@(w*.001)
            # Two-link IK; shoulder and tool centers define the elbow circle.
            # Swivel it outward using the recorded first arm joint.
            v=H.data['joints_left' if not j else 'joints_right'][i]
            shoulder=np.array([.127,sgn*.220,.308]);d=wrist-shoulder
            axis=unit(d);pole=np.array([0,sgn*(.54+.56*(abs(v[0])-1)),1.])
            elbow=shoulder+.5*d+unit(pole-axis*(axis@pole))*np.sqrt(max(.0001,.314**2-.25*(d@d)))
            rr=Mesh(5+j);arm(rr,wrist*1000,elbow*1000,shoulder*1000)
            m.add(rr.done(),scale=.001)
        return m.done()
