"""ctypes wrapper of src/band.c.  Uses the shipped band.so; if it cannot be loaded, compiles the same source with any C compiler."""
import ctypes,os,subprocess,tempfile,shutil
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); SRC=os.path.join(HERE,'src','band.c')
FLAGS='-O3 -ffast-math -fno-math-errno -ffreestanding -nostdlib -shared -fPIC -w'.split()
def _load():
    try: return ctypes.CDLL(os.path.join(HERE,'src','band.so'))
    except OSError: pass
    d=tempfile.mkdtemp(); so=os.path.join(d,'band.so')
    for cc in ('gcc','cc','clang','tcc'):
        if shutil.which(cc) and subprocess.run([cc,*FLAGS,SRC,'-o',so]).returncode==0: return ctypes.CDLL(so)
    raise RuntimeError('band.so cannot be loaded and no C compiler was found')
L=_load(); _d=ctypes.POINTER(ctypes.c_double); _i=ctypes.POINTER(ctypes.c_int); _f=ctypes.POINTER(ctypes.c_float)
D=lambda a:np.ascontiguousarray(a,np.float64); I=lambda a:np.ascontiguousarray(a,np.int32); pd=lambda a:a.ctypes.data_as(_d); pi=lambda a:a.ctypes.data_as(_i); pf=lambda a:a.ctypes.data_as(_f)
def simulate(N,M,par,x,l0,ks,k0,k1,bk,t0,kt,mi,mg,rc,shapes,poses,jstop,tk,sub,keyout):
    """shapes: list of dict(type, body, data, mu, kn).  poses (nk, nb, 12), jstop (nk) free closing travel of the jaw.  returns (frames, M, N, 3) and the peak normal force per shape"""
    st=max(len(s['data']) for s in shapes); sd=np.zeros((len(shapes),st))
    for a,s in zip(sd,shapes): a[:len(s['data'])]=s['data']
    nk,nb=poses.shape[:2]; nf=(nk-1)//keyout+1; out=np.zeros((nf,M*N,3)); dg=np.zeros(len(shapes))
    A=[D(a) for a in(par,x,l0,ks,k0,k1,bk,t0,kt,mi,mg,rc)]; ty,bo,npl=I([s['type'] for s in shapes]),I([s['body'] for s in shapes]),I([(len(s['data'])-4)//4 if s['type']==2 else 0 for s in shapes]); mu,kn=D([s['mu'] for s in shapes]),D([s['kn'] for s in shapes]); po=D(poses); js=D(jstop)
    r=L.simulate(N,M,*[pd(a) for a in A],len(shapes),pi(ty),pi(bo),pi(npl),pd(sd),st,pd(mu),pd(kn),nb,nk,pd(po),pd(js),ctypes.c_double(tk),int(sub),int(keyout),pd(out),pd(dg))
    if r!=nf or not np.isfinite(out).all(): raise FloatingPointError(f'simulation diverged ({r})')
    return out.reshape(nf,M,N,3),dg
def raster(W,H,P,tri,ids,col=None):
    """returns depth, id image (-1 = nothing) and colour image"""
    z=np.full((H,W),1e9,np.float32); ib=np.full((H,W),-1,np.int32); cb=np.zeros((H,W,3),np.float32); P=D(P); tri=I(tri); ids=I(ids); c=None if col is None else np.ascontiguousarray(col,np.float32)
    L.raster(W,H,pd(P),len(tri),pi(tri),pi(ids),pf(c) if c is not None else None,pf(z),pi(ib),pf(cb)); return z,ib,cb
