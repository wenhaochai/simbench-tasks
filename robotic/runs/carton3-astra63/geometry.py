"""Procedural geometry, in millimetres. Each part is built once in its link frame."""
import numpy as np
from scene import X,Y,Z,rot,DIM,HAND
import ctypes as ct
from pathlib import Path

BOX=1; DARK=2; WHITE=3; METAL=4; OTHER=5; WIRE=6
PEARL=(237,237,237); IVORY=(246,242,221)
STEEL=(203,206,211); GREY=(82,85,95); CARBON=(16,17,25); BLACK=(5,5,11); CABLE=(19,18,29)
SILVER=(155,157,158); BRASS=(180,158,73)
E=np.eye(3)

def unit(v):
    return np.asarray(v)/np.maximum(1e-9,np.linalg.norm(v,axis=-1,keepdims=True))

def align(d):
    z=unit(d);x=unit(np.cross(Y if abs(z[1])<.85 else X,z));y=np.cross(z,x)
    return np.stack([x,y,z],axis=1)

class Mesh:
    def __init__(self):
        self.verts=[];self.tris=[];self.count=0
    def finish(self):
        return np.concatenate(self.verts).astype('f'),np.concatenate(self.tris).astype('i')
    def add(self,p,n,t,color,tag):
        a=np.empty((len(p),10),'f');a[:,:3]=p;a[:,3:6]=n;a[:,6:9]=color;a[:,9]=tag
        self.tris.append(np.asarray(t)+self.count);self.verts.append(a);self.count+=len(p)
    def quad(self,v,color,tag):
        v=np.array(v);n=unit(np.cross(v[1]-v[0],v[2]-v[0]));self.add(v,n,[[0,1,2],[2,3,0]],color,tag)
    def block(self,o,size,color=CARBON,tag=DARK,R=E,bevel=0.):
        # Box faces or rounded (spherically filleted) corners
        size=np.asarray(size)*.5
        part=min(bevel,min(size))
        if part:
            s=np.array([-1.,-1.,1.,1.]);a=np.array([-1.,0.,0.,1.]);
        else:s=a=np.array([-1.,1.])
        m=len(s);idx=np.arange(m*m).reshape(m,m)[:-1,:-1].ravel()[:,None]
        tri=(idx+np.array([0,1,m+1,0,m+1,m])).reshape(-1,3)
        for j in range(3):
            u,v=(j+1)%3,(j+2)%3
            for sign in (-1.,1.):
                n=np.empty((m*m,3));n[:,j]=sign
                p=np.zeros_like(n);p[:,j]=sign*(size[j]-part)
                for k,op in [(u, np.tile),(v, np.repeat)]:
                    p[:,k]=op(s,m)*(size[k]-part)
                    n[:,k]=op(a,m) if part else 0
                n=unit(n);p+=part*n
                self.add(o+p@R.T,n@R.T,tri,color,tag)
    def sweep(self,centers,radii,color,tag,segments=20,angles=None,axis=None):
        # generalized cylinder with optional angled normals for rounded caps
        c=np.asarray(centers);r=np.broadcast_to(radii,(len(c),))
        d=np.broadcast_to(axis,c.shape) if axis is not None else unit(np.gradient(c,axis=0))
        x=align(d[0])[:,0];es=[]
        for z in d:
            x=unit(x-z*z.dot(x));es.append(x)
        es=np.asarray(es);fs=np.cross(d,es)
        theta=(2*np.pi/segments)*np.arange(segments)
        radial=es[:,None]*np.cos(theta)[None,:,None]+fs[:,None]*np.sin(theta)[None,:,None]
        verts=c[:,None]+r[:,None,None]*radial
        if angles is None:
            angle=np.arctan2(-np.gradient(r),np.linalg.norm(np.gradient(c,axis=0),axis=1))
        else:angle=np.asarray(angles)
        norms=radial*np.cos(angle)[:,None,None]+d[:,None]*np.sin(angle)[:,None,None]
        i=np.arange((len(c)-1)*segments);j=(i+1)%segments+(i//segments)*segments
        tri=np.stack([i,j,i+segments,j,j+segments,i+segments],axis=1).reshape(-1,3)
        self.add(verts.reshape(-1,3),norms.reshape(-1,3),tri,color,tag)
    def tube(self,p,q,r,color=PEARL,tag=WHITE,b=0.,seg=24):
        p=np.asarray(p);q=np.asarray(q);z=unit(q-p);h=np.linalg.norm(q-p);b=min(r,b,h*.4999)
        if not b:
            dist=[0,0,0,h,h,h];rad=[0,r,r,r,r,0];a=[-1.57,-1.57,0,0,1.57,1.57]
        else:
            t=np.linspace(0,np.pi/2,5 if b>8 else 3)
            u=b*(1-np.cos(t));v=r-b+b*np.sin(t)
            dist=np.r_[0,u,h-u[::-1],h];rad=np.r_[0,v,v[::-1],0];a=np.r_[-1.57,t-np.pi/2,np.pi/2-t[::-1],1.57]
        self.sweep(p+np.asarray(dist)[:,None]*z,rad,color,tag,seg,a,z)
    def bend(self,p,q,r,s,radius,color=PEARL,tag=WHITE,seg=22,st=16):
        u=np.linspace(0,1,st)[:,None];v=1-u
        path=v**3*p+3*v*v*u*q+3*v*u*u*r+u**3*s
        self.sweep(path,radius,color,tag,seg)
    def band(self,p,n,r,w,metal=STEEL,seg=32):
        self.tube(p-n*w*.5,p+n*w*.5,r,metal,METAL,.65,seg)
        for u in (-1.,1.):
            a=p+n*(u*w*.5); self.tube(a-n*.55,a+n*.55,r+.1,GREY,METAL,seg=seg)


def carton(dim=DIM):
    m=Mesh();l,w,h=dim*.5
    # thin bevels catch the overhead light
    kraft=(150,130,105);shade=(126,102,83);flap=(149,127,100)
    m.block([0,0,0],dim,kraft,BOX,bevel=.85)
    m.block([0,0,h-.12],[2*l-.9,2*w-.7,.92],flap,BOX,bevel=.23)
    m.block([l+.04,0,h-1.3],[.5,2*w-.35,2.4],(72,54,42),BOX)
    m.block([-l-.01,0,h-.75],[.3,2*w-.4,1.4],shade,BOX)
    m.block([0,w+.01,0],[2*l-2,.4,2*h-3],(152,128,104),BOX)
    # tuck tabs on the far side and interlocking bottom seam
    for side in (-1.,1.):
        m.block([side*(l-2),w+.29,0],[1.,.14,2*h-4],shade,BOX)
        m.tube([l+.02,side*(w-14),h-18],[l+.45,side*(w-14),h-18],2.7,(123,103,82),BOX,seg=10)
    for a,b in [((-l,-w),(w-l,1)),((w-l,1),(l-w,-1)),((l-w,-1),(l,w))]:
        d=np.subtract(b,a);u=rot(Z,np.arctan2(d[1],d[0]));o=np.r_[(np.array(a)+b)*.5,-h-.32]
        m.block(o,[np.linalg.norm(d),2.05,.68],(86,65,47),BOX,u)
        m.block(o+u[:,1]*1.75,[np.linalg.norm(d),1.45,.75],(166,142,111),BOX,u)
    for edge in (-1.,1.):
        m.block([0,edge*(w-1.),-h-.1],[2*l-1,1.1,.5],shade,BOX)
    # white barcode sticker near the front-left corner of the lid
    x=l-27;y=-w+16
    m.block([x,y,h+.49],[47.,30.,.20],(224,222,220),BOX)
    rng=np.random.default_rng(308)
    for i in range(27):
        m.block([x-17+1.31*i,y+.8,h+.63],[rng.uniform(.40,.98),13 if i%5 else 15,.12],(87,85,92),BOX)
    for j in range(12):
        m.block([x-16.5+j*3,y-9,h+.63],[2.,2.7,.13],(103,101,100),BOX)
    m.block([x,y+10,h+.63],[20,1.3,.1],(121,114,112),BOX)
    return m.finish()


def xarm():
    # Each mesh lives in that joint's rotating frame, +z is the bearing axis.
    meshes=[Mesh() for _ in range(8)]
    m=meshes[0]
    m.block([0,0,-3],[182,123,7],(130,133,137),METAL,rot(Z,np.pi/2),3)
    for x in (-49,49):
        for y in (-79,79):m.tube([x,y,.5],[x,y,7],6,STEEL,METAL,1,10)
    m.tube(Z*0,Z*11,64,STEEL,METAL,3)
    m.tube(Z*7,Z*152,49.)
    m.band(Z*110,Z,49.8,70)
    # interface box, attached behind the fixed portion of the first axis
    m.block([-56,-80,187],[24,190,75],(114,113,115),METAL,rot(X,-.14),9.)
    m.block([-42,-65,182],[20,66,22],GREY,METAL,bevel=4)
    for j in (-95,-74):
        m.tube([-46,j,208],[-42,j,208],3,STEEL,METAL,seg=10)
    m=meshes[1]
    m.tube(-Z*123,Z*36,49,PEARL,WHITE,28,36)
    m.tube(-Y*40,Y*70,49,PEARL,WHITE,30,36)
    m.band(Y*55,Y,49.5,33)
    m=meshes[2]
    # shoulder dogleg, third joint on -Y in this frame
    m.tube(Z*71,Z*118,49,PEARL,WHITE,16,32)
    m.tube(Z*78+Y*35,Z*78-Y*139,41,PEARL,WHITE,24,32)
    m.tube(Z*118-Y*105,-Z*24-Y*105,42,PEARL,WHITE,20,32)
    m.tube(-Y*67,-Y*179,48,PEARL,WHITE,30,32)
    m.band(-Y*167,-Y,48.5,33)
    m=meshes[3]
    m.tube(-Z*110,Z*27,47,PEARL,WHITE,28,32)
    m.tube(-X*31,X*83,47,PEARL,WHITE,28,32)
    m.tube(X*52+Y*48,X*52-Y*58,51,PEARL,WHITE,28,32)
    m.band(X*52-Y*40,-Y,51.5,30)
    m=meshes[4]
    m.tube(Z*55,Z*113,51,PEARL,WHITE,18,32)
    m.tube(Z*77+Y*40,Z*77-Y*99,44,PEARL,WHITE,24,32)
    m.tube(Z*77-Y*66-X*34,Z*77-Y*66+X*109,42,PEARL,WHITE,24,32)
    m.tube(X*77+Z*113-Y*66,X*77-Z*24-Y*66,42,PEARL,WHITE,23,32)
    m.tube(X*77-Y*32,X*77-Y*138,42,PEARL,WHITE,22,32)
    m.band(X*77-Y*126,-Y,42.5,31)
    m=meshes[5]
    m.tube(-Z*202,-Z*122,42.,PEARL,WHITE,14,32)
    # swept offset wrist, returns to the transverse bearing
    r=np.interp(np.linspace(0,1,20),[0,.19,.4,.65,1],[40.,35.,25.,19.,22])
    m.bend(-Z*161,-Z*85,Y*64-Z*148,Y*64-Z*26,r,st=20)
    m.tube(Y*64-Z*57,Y*64+Z*27,23.5,PEARL,WHITE,16)
    m.tube(Y*82,Y*4,35.5,PEARL,WHITE,17)
    m.band(Y*27,Y,36,27)
    m=meshes[6]
    m.tube(-Z*13,Z*31,35.6,PEARL,WHITE,13)
    m.tube(-X*24,X*103,35.5,PEARL,WHITE,23,32)
    m.tube(X*76-Y*27,X*76+Y*63,35.5,PEARL,WHITE,18,32)
    m.band(X*76+Y*61,Y,36,28)
    m=meshes[7]
    m.tube(-Z*25,Z*0,35.5,(168,169,171),METAL,1,40)
    m.band(-Z*20,Z,35.7,2.5)
    for d in (Y,-Y):
        m.tube(d*34-Z*11,d*39-Z*11,9.5,STEEL,METAL,1.5)
        m.tube(d*39-Z*11,d*39.4-Z*11,6.9,BLACK,DARK,seg=18)
    m.quad([[35.8,-6,-6],[35.8,0,-16],[35.8,6,-6],[35.8,-6,-6]],BRASS,METAL)
    m.tube(-Z*1,Z*8,32,CARBON,DARK,1.5)
    m.block([7,-3,20],[88,113,29],CARBON,DARK,bevel=4)
    m.block([9,-3,36],[94,114,17],(23,24,30),DARK,bevel=4)
    m.block([16,-8,46],[84,102,8],(30,30,34),DARK,bevel=2)
    for j in range(3):
        m.block([49,-40+j*39,32],[32,29,27],BLACK,DARK,bevel=3)
        m.block([50,-40+j*39,18],[27,24,5],(32,34,41),DARK,bevel=1)
        for d in (-9,9):
            m.tube([52,-40+j*39+d,14],[52,-40+j*39+d,16],1.8,SILVER,METAL,seg=8)
    m.block([9,-56,37],[30,34,30],BLACK,DARK,bevel=4)
    m.block([4,26,5],[63,22,12],(30,32,34),DARK,bevel=2)
    # The servo pigtails loop around the edges of the palm.
    for j in range(3):
        m.bend([10,-54,19],[34,-112-6*j,-8],[17,-71,-62+j*6],[39,-31,10],1.04,CABLE,WIRE,6)
        m.bend([44,23-j*28,14],[80,29-j*30,2],[112,37-j*38,-35],[68,37-j*37,21],.85,CABLE,WIRE,6)
    m.block([34,54,18],[15,9,9],(120,59,37),DARK)
    m.block([51,54,20],[12,11,8],(186,181,173),METAL)
    return [m.finish() for m in meshes]


def finger_link(length,j,thumb=False,detail=True):
    m=Mesh(); L=length
    if j==2:
        # ivory silicone boots with rounded ends
        w=13.3 if not thumb else 13.0
        m.block([L+1,0,0],[34,w*1.92,w*1.81],IVORY,WHITE,bevel=7.5)
        m.tube(X*(L-12),X*(L+18),w*.93,IVORY,WHITE,9,16)
        m.block([L-19,0,0],[8,29,28],(15,16,21),DARK,bevel=1.5)
        m.block([L*.24,0,0],[L*.65,22,19],BLACK,DARK,bevel=2)
        m.block([L-15.5,0,0],[1.5,25,24],(38,40,47),DARK)
    else:
        w=13.9 if not thumb else 12
        m.block([L*.5,0,0],[L+5,2*w-3,24],CARBON,DARK,bevel=3)
        m.block([L*.6,0,-6],[L*.88,2*w,19],BLACK,DARK,bevel=2)
        m.block([L*.36,0,-15],[L*.54,2*w-4,4],(30,31,42),DARK,bevel=1.)
        for sign in (-1,1):
            m.block([L*.6,sign*(w-.8),-2],[L*.98,2,23],(26,27,33),DARK,bevel=1.)
        m.tube(X*L+Y*(w+2),X*L-Y*(w+2),11.7,(21,22,32),DARK,1.0,14)
        if detail:
            m.block([L*.36,0,-17.5],[L*.35,10,1],(63,64,79),DARK)
            m.block([L*.34,0,-18.2],[L*.18,5,.65],(25,27,33),DARK)
            for d in (-1.,1.):
                m.block([L*.37,(w+.4)*d,1.5],[6.2,1.2,6.5],(102,104,119),METAL)
                m.tube(X*L+Y*d*(w+2),X*L+Y*d*(w+3.3),7,GREY,METAL,.5,12)
                m.tube(X*L+Y*d*(w+3.3),X*L+Y*d*(w+4),4,CARBON,DARK,seg=10)
                for a in (L*.14,L*.71):
                    m.tube([a,d*(w-4),-17],[a,d*(w-4),-18.7],1.8,STEEL,METAL,seg=8)
            m.block([L*.89,1,-14.3],[4,13,3],(9,9,13),DARK)
            m.block([L*.89,1,-16.3],[2,5,2],(94,90,82),METAL)
    return m.finish()


def concatenate(parts):
    v=[];t=[];k=0
    for vs,ts in parts:
        v.append(vs);t.append(ts+k);k+=len(vs)
    return np.concatenate(v),np.concatenate(t)

class Model:
    def __init__(self,par=HAND,dim=DIM,detail=True):
        self.static=xarm()
        self.carton=carton(dim)
        self.links=[finger_link(L,j%3,j>=3,detail) for j,L in enumerate([*par[4:7],par[27],par[28]-19,19])]
        self.detail=detail
        self.dynamic=[self.carton,*self.static]+self.links[:3]*3+self.links[3:]
        self.vertices,self.tri=concatenate(self.dynamic)
        self.starts=np.cumsum([0]+[len(a)for a,b in self.dynamic])
        theta=np.arange(6)*(2*np.pi/6)
        self.cs=np.cos(theta);self.sn=np.sin(theta)
    def cables(self,pp,rr):
        # Thin flexible wiring loops along the outside of the servo modules.
        starts=[];ctrl1=[];ctrl2=[];ends=[]
        for j in range(4):
            for k in range(2):
                for w in [-1,1]:
                    p=pp[j,k];q=pp[j,k+1]
                    dx,dy,dz=rr[j,k].T
                    if j==3:dx,dy,dz=dx,dz,-dy
                    u=dy*w*(6+j)+dz*(-13)
                    a=p+u+dx*7;b=q+u-dx*1
                    v=-dz*(32+4*w+7*k)+dy*w*7
                    starts.append(a);ends.append(b);ctrl1.append(a+v-dx*(18+3*j));ctrl2.append(b+v*.70+dx*32)
        # longer harness tails at the little-finger side
        for j in range(3):
            k=2
            dx,dy,dz=rr[k,0].T
            p=pp[k,0];q=pp[k,2];u=dy*(10+j)-dz*7
            starts.append(p+u);ends.append(q+u);ctrl1.append(p+u+dy*(47-j*8)-dz*(23+j*5));ctrl2.append(q+u+dy*(55-j*4)-dz*(18+j*4)+dx*34)
        t=np.linspace(0,1,13)[None,:,None];s=1-t
        a,b,c,d=[np.asarray(z)[:,None,:] for z in (starts,ctrl1,ctrl2,ends)]
        p=a*s**3+3*b*s*s*t+3*c*s*t*t+d*t**3
        axis=unit(np.gradient(p,axis=1));xx=unit(np.cross(axis,[.62,.67,.42]));yy=np.cross(axis,xx)
        norm=xx[:,:,None,:]*self.cs[:,None]+yy[:,:,None,:]*self.sn[:,None]
        pts=(p[:,:,None,:]+norm*.78).reshape(-1,3)
        jj=np.arange(len(pts)).reshape(len(starts),-1,6)[:,:-1];ii=np.roll(jj,-1,axis=-1)
        tris=np.stack([jj,ii,jj+6,ii,jj+6,ii+6],axis=-1).reshape(-1,3)
        vs=np.empty((len(pts),10),np.float32);vs[:,:3]=pts;vs[:,3:6]=norm.reshape(-1,3);vs[:,6:9]=CABLE;vs[:,9]=WIRE
        return vs,tris.astype('i')
    def frame(self,box,rotb,arm,axes,h,r,pts,ori):
        pp=h+pts@r.T;rr=r@ori
        tr=np.concatenate([[box],arm[:-1],[h],pp[:,:3].reshape(-1,3)])
        R=np.concatenate([[rotb],axes[:-1],[r],rr.reshape(-1,3,3)])
        v=self.vertices.copy()
        for i,(a,b) in enumerate(zip(self.starts,self.starts[1:])):
            v[a:b,:3]=self.vertices[a:b,:3]@R[i].T+tr[i]
            v[a:b,3:6]=self.vertices[a:b,3:6]@R[i].T
        if self.detail:return concatenate([(v,self.tri),self.cables(pp,rr)])
        return v,self.tri

_lib=ct.CDLL(str(Path(__file__).resolve().with_name('raster.so')))
_lib.draw.restype=None
_lib.draw.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]

def draw(cam,mesh,s=1,colors=True):
    v,t=mesh;v=np.ascontiguousarray(v,np.float32);t=np.ascontiguousarray(t,np.int32)
    K=np.r_[cam.R.ravel(),cam.T,cam.f*s,(cam.center+.5)*s-.5].astype('f')
    size=(480*s,640*s);idmap=np.empty(size,np.uint8);depth=np.empty(size,np.float32)
    img=np.zeros((*size,3),np.uint8) if colors else None
    _lib.draw(size[1],size[0],K.ctypes.data,v.ctypes.data,len(v),t.ctypes.data,len(t),
              idmap.ctypes.data,depth.ctypes.data,img.ctypes.data if colors else None)
    return idmap,depth,img
