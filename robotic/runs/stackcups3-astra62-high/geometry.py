import numpy as np
from scene import table_points, BASE_TO_TABLE

# Each part contains vertices, normals, diffuse BGR, highlight strength and faces.
I=np.eye(3)
def unit(a):
    a=np.asarray(a);return a/np.maximum(1e-12,np.linalg.norm(a,axis=-1,keepdims=True))

def basis(direction):
    z=unit(direction);x=unit(np.cross([0,1,0] if abs(z[1])<.9 else [1,0,0],z));return np.stack([x,np.cross(z,x),z],axis=1)

class Mesh:
    def __init__(self):self.parts=[]
    def add(self,v,n,f,color,shine=0.,R=I,t=(0,0,0)):
        v=np.asarray(v)@R.T+t;n=np.asarray(n)@R.T;col=np.broadcast_to(color,v.shape);self.parts.append((v,n,col,np.full(len(v),shine),np.asarray(f,dtype=np.int32)))
    def finish(self):
        v,n,c,s,f=zip(*self.parts);off=np.cumsum([0]+[len(a) for a in v]);return np.vstack(v),np.vstack(n),np.vstack(c),np.concatenate(s),np.vstack([a+b for a,b in zip(f,off)]).astype('int32')
    def poly(self,points,color,shine=0.):
        v=np.array(points);n=np.tile(unit(np.cross(v[1]-v[0],v[2]-v[0])),(len(v),1));self.add(v,n,[[0,i,i+1] for i in range(1,len(v)-1)],color,shine)
    def lathe(self,center,direction,profile,color,shine=0.,sides=40):
        # profile goes from the low-z end to the high-z end. Allow re-entrant rims.
        axis=basis(direction);t=np.arange(sides)*2*np.pi/sides;cs=np.c_[np.cos(t),np.sin(t)];idx=np.arange(sides);nxt=np.roll(idx,-1);f=np.vstack([np.c_[idx,nxt,idx+sides],np.c_[nxt,nxt+sides,idx+sides]])
        for j,((z,r),(zz,rr)) in enumerate(zip(profile,profile[1:])):
            vec=unit(np.array([zz-z,r-rr]));normal=np.c_[cs*vec[0],np.full(sides,vec[1])];v=np.vstack([np.c_[cs*r,np.full(sides,z)],np.c_[cs*rr,np.full(sides,zz)]]);col=color if np.ndim(color)<=1 else color[j];self.add(v,np.vstack([normal,normal]),f,col,shine,axis,center)
    def housing(self,center,half,r,bevel,color,shine):
        # Rounded metal enclosure with radiused front and back edges.
        x,y,z=half;t=np.radians(np.concatenate([np.linspace(k,k+90,8) for k in range(0,360,90)]));cs=np.c_[np.cos(t),np.sin(t)];offset=np.repeat([[x-r,y-r],[-x+r,y-r],[-x+r,-y+r],[x-r,-y+r]],8,axis=0);idx=np.arange(len(t));nxt=np.roll(idx,-1);ff=np.vstack([np.c_[idx,nxt,idx+len(t)],np.c_[nxt,nxt+len(t),idx+len(t)]])
        angs=np.radians([-90,-67,-44,-22,0,0,22,44,67,90]);planes=[];normals=[]
        for j,an in enumerate(angs):
            level=(-z+bevel if j<5 else z-bevel)+bevel*np.sin(an);ring=offset+(r-bevel+bevel*np.cos(an))*cs;planes.append(np.c_[ring,np.full(len(t),level)]+center);normals.append(np.c_[cs*np.cos(an),np.full(len(t),np.sin(an))]);
        for j in range(len(planes)-1):self.add(np.vstack(planes[j:j+2]),np.vstack(normals[j:j+2]),ff,color,shine)
        self.poly(planes[0][::-1],color,shine);self.poly(planes[-1],color,shine)
    def cyl(self,start,end,r,color,shine=.0,facets=32):
        start=np.array(start);vec=np.array(end)-start;length=np.linalg.norm(vec);self.lathe(start,vec,[(0,0),(0,r),(length,r),(length,0)],color,shine,facets)

DARK = (22, 25, 25)

def make_cup(rt,rb,h):
    m=Mesh();p=[(0,rb-.00125),(.0003,rb-.00045),(.0008,rb),(.0017,rb),(.0024,rb-.0003),(.0034,rb-.0007)]
    p.extend([(u*h,rb+(rt-rb)*u-.00045) for u in np.linspace(.04,.965,17)])
    p.extend([(h-.0017,rt+.00018),(h-.0005,rt),(h,rt-.0005),(h,rt-.0012),(h-.0026,rt-.0028),(h-.0045,rt-.0042),(h-.0053,rt-.0059)])
    p.extend([(h-.0054,r) for r in np.linspace(rt-.006,0,10)])
    m.lathe([0,0,0],[0,0,1],p,(175,175,172),5,64);m.lathe([0,0,0],[0,0,1],[(h-.0063,0),(h-.0063,rt-.001),(0,rb-.00125)],(172,174,171),0,64);return m.finish()

# Modified Denavit-Hartenberg kinematics fitted to the supplied Piper poses.
def links(q):
    alpha=[0,-np.pi/2,0,np.pi/2,-np.pi/2,np.pi/2];theta=q+np.array([0,.13574,1.34741,0,0,0]);dist=[.12296,0,0,.25083,0,.09087];a=[0,0,-.28498,-.02207,0,0];T=np.eye(4);out=[]
    for j in range(6):
        c=np.cos(theta[j]);s=np.sin(theta[j]);ca=np.cos(alpha[j]);sa=np.sin(alpha[j]);T=T@np.array([[c,-s,0,a[j]],[s*ca,c*ca,-sa,-dist[j]*sa],[s*sa,c*sa,ca,dist[j]*ca],[0,0,0,1]]);world=T.copy();world[:3,:3]=BASE_TO_TABLE@T[:3,:3];world[:3,3]=table_points(T[:3,3]);out.append(world)
    return out

def bolt(m,p,axis,r,bright=False):
    p=np.array(p);axis=unit(axis);h=.32*r;c=(129,137,136) if bright else (52,57,56);m.lathe(p,axis,[(0,0),(0,r),(.55*h,r),(h,.83*r),(h,0)],c,30,20);m.cyl(p+axis*h,p+axis*(h+.00005),.38*r,(22,26,25),6,6)

def arm_parts(table):
    base=Mesh();base.housing([-.030,0,table+.025],[.106,.127,.025],.012,.004,(35,39,38),16)
    for x in [-.116,-.046,.057]:
        for y in [-.109,.109]:bolt(base,[x,y,table+.05],[0,0,1],.0045)
    base.lathe([0,0,0],[0,0,1],[(table+.05,0),(table+.05,.061),(table+.056,.061),(.048,.053),(.054,.049),(.054,0)],(30,34,33),25)
    parts=[base.finish()];m=Mesh();m.lathe([0,0,0],[0,0,1],[(-.077,0),(-.077,.047),(-.071,.051),(-.061,.050),(-.060,.048),(-.034,.048),(-.003,.039),(.014,.035),(.017,.030),(.017,0)],DARK,24);parts.append(m.finish());m=Mesh()
    m.lathe([0,0,0],[0,0,1],[(-.051,0),(-.051,.038),(-.047,.045),(-.035,.048),(.036,.048),(.046,.044),(.051,.037),(.051,0)],DARK,25)
    m.lathe([0,0,0],[-1,0,0],[(.019,.030),(.040,.036),(.061,.035),(.075,.030),(.125,.028),(.208,.029),(.245,.034),(.270,.035),(.280,.030)],(31,35,34),24)
    m.lathe([-.28498,0,0],[0,0,1],[(-.042,0),(-.042,.032),(-.038,.038),(-.029,.042),(.032,.042),(.039,.036),(.041,.031),(.041,0)],(27,31,29),25)
    for sg in [-1,1]:
        for xc,zz,r in [(0,sg*.051,.031),(-.285,sg*.041,.028)]:
            m.cyl([xc,0,zz],[xc,0,zz+sg*.0015],r,(38,42,40),24)
            for an in np.arange(4)*np.pi/2+np.pi/4:bolt(m,[xc+r*.75*np.cos(an),r*.75*np.sin(an),zz+sg*.0015],[0,0,sg],.0024)
    parts.append(m.finish())
    return parts
