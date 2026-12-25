"""Towel: mesh from the first frame and call of the C cloth engine."""
import numpy as np,cv2,ctypes,os
import robot as rb
HERE=os.path.dirname(os.path.abspath(__file__))
PAR=dict(dt=5e-4,g=9.81,drag=.38,damp=3.,rho=.43,kstretch=120.,kcomp=28.,kshear=13.,kbend=3.5e-6,zt=rb.TABLE_Z,thick=.0029,mu_table=.9,mu_robot=1.05,mu_self=.6,k_robot=.54,k_self=.085,keep=.02,kdamp=.0005)
FIELDS=['dt','g','drag','damp','rho','kstretch','kcomp','kshear','kbend','zt','thick','mu_table','mu_robot','mu_self','k_robot','k_self','keep','kdamp']
class CPar(ctypes.Structure):_fields_=[(f,ctypes.c_double) for f in FIELDS]
def outline(mask):
    c,_=cv2.findContours((mask>127).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);return max(c,key=cv2.contourArea)[:,0].astype(float)
def mesh(mask,par,cell=.008):
    """structured grid whose border follows the outline of the towel in the first frame (Coons patch on the table)"""
    z=par['zt']+par['thick']*.5;c=outline(mask)
    w=rb.unproject(c+0.,z+par['thick']*.5)[:,:2]
    # corners: extreme points along the diagonals of the minimum rectangle
    r=cv2.boxPoints(cv2.minAreaRect(w.astype(np.float32)*1000))/1000
    r=np.array([min(r,key=lambda p:-s0*p[0]-s1*p[1]) for s0,s1 in((-1,1),(-1,-1),(1,-1),(1,1))])  # near-left, near-right, far-right, far-left (x forward, y left)
    e0,e1=r[3]-r[0],r[1]-r[0];e0,e1=e0/np.linalg.norm(e0),e1/np.linalg.norm(e1)
    K=[np.argmax(w@(s0*e0+s1*e1)) for s0,s1 in((-1,-1),(-1,1),(1,1),(1,-1))]
    def side(a,b,n):
        i,j=K[a],K[b];p=w[i:j+1] if i<=j else np.vstack([w[i:],w[:j+1]]);q=w[j:i+1][::-1] if j<=i else np.vstack([w[j:],w[:i+1]])[::-1]
        p=p if len(p)<len(q) else q;s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];u=np.linspace(0,s[-1],n);return np.stack([np.interp(u,s,p[:,k]) for k in(0,1)],1)
    lw=np.linalg.norm(w[K[1]]-w[K[0]])/2+np.linalg.norm(w[K[2]]-w[K[3]])/2;lh=np.linalg.norm(w[K[3]]-w[K[0]])
    nx,ny=int(round(lw/cell))+1,int(round(lh/cell))+1
    B,T,L,R=side(0,1,nx),side(3,2,nx),side(0,3,ny),side(1,2,ny)
    from scipy.ndimage import gaussian_filter1d
    def sm(p):q=gaussian_filter1d(p,1.0,axis=0,mode='nearest');q[0],q[-1]=p[0],p[-1];return q
    B,T,L,R=map(sm,(B,T,L,R));u=np.linspace(0,1,nx)[None,:,None];v=np.linspace(0,1,ny)[:,None,None]
    X=(1-v)*B[None]+v*T[None]+(1-u)*L[:,None]+u*R[:,None]-((1-u)*(1-v)*B[0]+u*(1-v)*B[-1]+(1-u)*v*T[0]+u*v*T[-1])
    X=np.concatenate([X,np.full((ny,nx,1),z)],2);tri=[]
    for j in range(ny-1):
        for i in range(nx-1):
            a,b,c_,d=j*nx+i,j*nx+i+1,(j+1)*nx+i,(j+1)*nx+i+1
            tri+=[(a,b,d),(a,d,c_)] if (i+j)%2==0 else [(a,b,c_),(b,d,c_)]
    return X,np.array(tri,np.int32)
_lib=None
def lib():
    global _lib
    if _lib is None:
        try:avx='avx2' in open('/proc/cpuinfo').read() and 'fma' in open('/proc/cpuinfo').read()
        except OSError:avx=False
        p=os.environ.get('CLOTH_SO') or (os.path.join(HERE,'cloth.so' if avx else 'cloth_base.so'))
        try:_lib=ctypes.CDLL(p)
        except OSError:
            import subprocess,tempfile;q=os.path.join(tempfile.mkdtemp(),'cloth.so');subprocess.check_call(['cc','-O3','-ffast-math','-fno-finite-math-only','-shared','-fPIC','-o',q,os.path.join(HERE,'cloth.c'),os.path.join(HERE,'raster.c'),'-lm']);_lib=ctypes.CDLL(q)
    return _lib
def simulate(X,tri,motion,t,par,jaw=rb.JAW,pad=rb.PAD,gap=rb.GAP,fk=200.):
    """one run from t[0] to t[-1]; returns the cloth vertices at the times t"""
    ny,nx=X.shape[:2];B=rb.bodies(jaw);tk=np.arange(int(np.ceil((t[-1]-t[0])*fk))+2)/fk+t[0]
    P,pl,st,rad,es,ep=rb.body_poses(B,motion,tk,pad,gap,par['thick']);x=X.reshape(-1,3).copy();out=np.zeros((len(t),nx*ny,3));cp=CPar(**{f:float(par[f]) for f in FIELDS})
    D=lambda a:np.ascontiguousarray(a,np.float64).ctypes.data_as(ctypes.c_void_p);I=lambda a:np.ascontiguousarray(a,np.int32).ctypes.data_as(ctypes.c_void_p)
    tf=np.asarray(t,float)-t[0];stat=np.zeros(4);tri_=np.ascontiguousarray(tri,np.int32);P_=np.ascontiguousarray(P);pl_=np.ascontiguousarray(pl)
    e=lib().simulate(nx,ny,D(x),None,len(tri),I(tri_),ctypes.byref(cp),len(B),I(st),D(pl_),D(rad),I(es),D(ep),len(tk),ctypes.c_double(fk),D(P_),len(t),D(tf),D(out),D(stat))
    if e:raise RuntimeError('unstable')
    return out,stat
