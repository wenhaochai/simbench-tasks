import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

def rot(axis,a):
    a=np.asarray(a)
    co,si=np.cos(a),np.sin(a)
    M=np.zeros(a.shape+(3,3)); i='xyz'.index(axis); j=(i+1)%3; k=(i+2)%3
    M[...,i,i]=1.; M[...,j,j]=M[...,k,k]=co; M[...,j,k]=-si; M[...,k,j]=si
    return M

def apply(r,p):return (r@np.asarray(p)[...,None])[...,0]

def fingers(f,a):
    x,y,z,pitch,k0,k1,k2,k3,dmax,bmax,neutral,abdn,D,M,L,lag,*trim=a
    s=f.shape[:-1]; fi=f[...,:12].reshape(s+(3,4))
    side,bend,pip,dip=np.moveaxis(fi,-1,0)
    side=k0*np.clip(side,-.35,.33)+np.array(trim[:3])
    bend=k1*np.clip(bend,-.35,bmax)+np.array(trim[3:])
    pip=np.clip(pip,-.25,1.4)*k2
    dip=np.clip(dip,-.2,dmax)*k3
    base=np.array([x,y,z])+np.arange(-1,2)[:,None]*[0,pitch,0]
    r=rot('y',-bend-neutral)@rot('z',side+abdn)
    b=np.broadcast_to(base-apply(rot('y',-neutral)@rot('z',abdn),[L,0,0]),s+(3,3))
    p=b+apply(r,[L-M,0,0]); r2=r@rot('y',-pip)
    q=p+apply(r2,[M-D,0,0]); r3=r2@rot('y',-dip)
    t=q+apply(r3,[D,0,0])
    return b,p,q,t,r,r2,r3

def thumb(f,a):
    x,y,z,k,theta,lean,rel,g,lag=a
    q=f[...,12]*k
    u=(f[...,14]-1.12+f[...,15]*.38+(f[...,13]-.6)*.25)*g
    # Opposing chain, rotated about the metacarpal base
    space=rot('z',lean)
    r0=space@rot('x',theta)
    r1=space@rot('x',theta-q)
    r2=r1@rot('z',u)
    v=np.array([0,-59.,0]); w=np.array([0,-38.,0])
    zero=rot('z',rel)
    base=np.array([x,y,z])-r0@(w+zero@v)
    b=np.broadcast_to(base,f.shape[:-1]+(3,));p=b+apply(r1,w)
    r2=r2@zero
    tip=p+apply(r2,v)
    return b,p,tip,r1,r2

def chain(f,p):
    fa=[p[k] for k in 'x y z pitch k0 k1 k2 k3 dmax bmax neutral abdn D M L lag'.split()]+p['trim']
    ta=[p[k] for k in 'tx ty tz tk theta lean rel g tlag'.split()]
    return fingers(f,fa),thumb(f,ta)


def pads(f,p):
    (b,c,d,t,r1,r2,r3),(a,u,h,s1,s2)=chain(f,p)
    loc=[]
    shape=[]
    spin=[]
    def add(pts,rots,rad,ks=1.,mu=1.):
        if pts.ndim==2:
            pts=pts[:,None]
            rots=rots[:,None]
        loc.append(pts)
        spin.append(rots)
        shape.extend([[rad,ks,mu]]*pts.shape[1])
    # Soft finger pads. Plastic links use different friction & compliance.
    add(h,s2,p['thumbR'],p['tkc'])
    add(t,r3,p['tipR'])
    add(h+(u-h)*.36,s2,12,p['mk'],p['mf'])
    add(t+(d-t)*.57,r3,p['jointR'],p['mk'],p['mf'])
    add((d+c)*.5,r2,p['midR'],p['mk'],p['mf'])
    add(d,r2,p['midR'],p['mk'],p['mf'])
    add(c,r1,p['midR'],p['mk'],p['mf'])
    add(u,s1,13,p['mk'],p['mf'])
    add((c+b)*.5,r1,14,p['mk'],p['mf'])
    # The palm casing and the two sections of the wrist are rigid in
    # the flange frame. Approximate the casing by overlapping spheres.
    for x in (-12.,12.,35.,51.):
        for y in (-40.,-15.,15.,40.):
            add(np.broadcast_to([x,y,32.],h.shape),np.broadcast_to(np.eye(3),s1.shape),13.,p['mk'],p['mf'])
    for z,rad in [(0.,33.),(-42.,36.)]:
        add(np.broadcast_to([0.,0.,z],h.shape),np.broadcast_to(np.eye(3),s1.shape),rad,p['mk'],p['mf'])
    return np.concatenate(loc,1),np.concatenate(spin,1),np.array(shape,dtype=float)


def interp(a,ix):
    if len(a)==1:return a.copy()
    ix=np.clip(ix,0,len(a)-1)
    j=np.minimum(ix.astype(int),len(a)-2)
    frac=(ix-j).reshape((-1,)+(1,)*(a.ndim-1))
    return a[j]+frac*(a[j+1]-a[j])


class Robot:
    def __init__(self,d,p):
        j=np.arange(len(d['t']))
        f=gaussian_filter1d(d['fingers'],p['fsig'],axis=0,mode='nearest')
        self.f=np.concatenate([interp(f[:,:12],j-p['lag']),interp(f[:,12:],j-p['tlag'])],axis=-1)
        links=d['joints'].copy()
        samples=np.c_[d['hand']*1e3-[0,0,120],d['hand_rot'].reshape(-1,9)]
        # Some recordings begin with repeated stale arm samples, followed
        # by a discontinuity. Extend the first fresh reading back across it.
        change=np.flatnonzero(np.any(links!=links[0],axis=1))
        if len(change) and 3<=change[0]<=12:
            k=change[0]
            if np.linalg.norm(samples[k,:3]-samples[0,:3])>45:
                samples[:k]=samples[k]
                links[:k]=links[k]
        pose=interp(gaussian_filter1d(samples,p['asig'],axis=0,mode='nearest'),j-p['alag'])
        self.q=interp(gaussian_filter1d(links,p['asig'],axis=0,mode='nearest'),j-p['alag'])
        self.H=pose[:,:3]
        self.R=Rotation.from_matrix(pose[:,3:].reshape(-1,3,3)).as_matrix()
        loc,rotations,self.shape=pads(self.f,p)
        self.loc=self.H[:,None]+apply(self.R[:,None],loc)
        rs=self.R[:,None]@rotations
        # Angular velocity of each pad, in world coordinates.
        w=rs[1:]@rs[:-1].transpose(0,1,3,2)
        w=np.stack([w[...,2,1]-w[...,1,2],w[...,0,2]-w[...,2,0],w[...,1,0]-w[...,0,1]],-1)*5
        self.traj=np.ascontiguousarray(np.concatenate([self.loc,np.concatenate([w,np.zeros_like(self.loc[:1])])],axis=2),float)
