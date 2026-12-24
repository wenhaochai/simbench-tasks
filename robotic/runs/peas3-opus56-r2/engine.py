"""ctypes wrapper of dem.c (contact dynamics) and its z-buffer."""
import ctypes, os, numpy as np
D=os.path.dirname(os.path.abspath(__file__))
def _load():
    try: new=all(f in open('/proc/cpuinfo').read() for f in ('avx2','fma','bmi2'))
    except OSError: new=False
    for n in (['dem_v3.so'] if new else [])+['dem_v1.so']:
        try: return ctypes.CDLL(os.path.join(D,n))
        except OSError as e: err=e
    import tempfile,subprocess               # last resort: build it here
    o=os.path.join(tempfile.mkdtemp(),'dem.so')
    for cc in ('gcc','clang','cc'):
        try: subprocess.check_call([cc,'-O3','-ffast-math','-shared','-fPIC',os.path.join(D,'dem.c'),'-o',o,'-lm']); return ctypes.CDLL(o)
        except Exception: pass
    raise err
L=_load(); c_d=ctypes.c_double; c_i=ctypes.c_int
def _p(a): return a.ctypes.data_as(ctypes.c_void_p)
def init(pos,r,m,par):
    global N; N=len(pos); L.dem_init(N,_p(np.ascontiguousarray(pos,float)),c_d(r),c_d(m),_p(np.array(par,float)))
def poly(v,moving=False): v=np.ascontiguousarray(v,float); L.dem_poly(len(v),_p(v),int(moving))
def run(T,a,b,Tp): return L.dem_run(_p(T),int(a),int(b),c_d(Tp))
def get(vel=False):
    o=np.empty((N,3)); (L.dem_getv if vel else L.dem_get)(_p(o)); return o
def buf(W,H): return np.full((H,W),1e9,np.float32),np.full((H,W),-1,np.int32)
def spheres(X,r,cam,zb,ib,id0): X=np.ascontiguousarray(X,float); L.ras_spheres(len(X),_p(X),c_d(r),_p(cam),zb.shape[1],zb.shape[0],_p(zb),_p(ib),id0)
def tris(X,ids,cam,zb,ib): X=np.ascontiguousarray(X,float); ids=np.ascontiguousarray(ids,np.int32); L.ras_tris(len(X),_p(X),_p(ids),_p(cam),zb.shape[1],zb.shape[0],_p(zb),_p(ib))
