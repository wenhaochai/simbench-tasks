"""ctypes wrapper of the particle engine src/dem.c"""
import ctypes as C,numpy as np
from native import load
D=C.c_double;PD=C.POINTER(D)
def _p(a):return a.ctypes.data_as(PD)
class Sim:
    def __init__(s,n,rad,off,m,I,dt,pp,pw):
        L=s.L=load('peas');L.dem_new.restype=C.c_void_p;L.dem_new.argtypes=[C.c_int,C.c_int,PD,PD,D,D,D,PD,PD,C.c_int]
        for k,a in dict(dem_opts=[D,D,C.c_int,D,D],dem_wall=[PD,C.c_int,C.c_int,C.c_int,D],dem_init=[PD,PD],dem_sleep=[C.c_int],dem_run=[PD,C.c_int,C.c_int],dem_get=[C.c_void_p]*3,dem_getd=[PD]*3,dem_stat=[PD],dem_free=[]).items():
            getattr(L,k).argtypes=[C.c_void_p]+a
        f=lambda a:np.ascontiguousarray(a,float);rad,off,pp,pw=map(f,(rad,off,pp,pw));s.n=n;s.dt=dt
        s.h=L.dem_new(n,len(rad),_p(rad),_p(off),m,I,dt,_p(pp),_p(pw),len(pw))
    def opts(s,vs,ws,calm,T,skin):s.L.dem_opts(s.h,vs,ws,calm,T,skin)
    def wall(s,p,mov,mat,half):p=np.ascontiguousarray(p,float);s.L.dem_wall(s.h,_p(p),len(p),mov,mat,half)
    def init(s,x,q):x=np.ascontiguousarray(x,float);q=np.ascontiguousarray(q,float);s.L.dem_init(s.h,_p(x),_p(q))
    def sleep(s,on):s.L.dem_sleep(s.h,on)
    def run(s,M,K):M=np.ascontiguousarray(M,float);s.L.dem_run(s.h,_p(M),len(M)-1,K)
    def get(s):
        x=np.empty((s.n,3),np.float32);q=np.empty((s.n,4),np.float32);z=np.empty(s.n,np.uint8)
        s.L.dem_get(s.h,x.ctypes.data,q.ctypes.data,z.ctypes.data);return x,q,z
    def getd(s):
        x=np.empty((s.n,3));v=np.empty((s.n,3));q=np.empty((s.n,4));s.L.dem_getd(s.h,_p(x),_p(v),_p(q));return x,v,q
    def stat(s):o=np.empty(12);s.L.dem_stat(s.h,_p(o));return o
    def __del__(s):s.L.dem_free(s.h)
