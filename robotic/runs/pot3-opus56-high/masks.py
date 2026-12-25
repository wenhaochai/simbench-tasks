import numpy as np
from geom import *
from phys import TOOL
class MaskMaker:
    """Visible part of the pot: z-buffer of the pot against the fingers, the gripper body and the counter in front of the sink."""
    def __init__(s,P,D,ss=2):
        c=P['cam']; s.cam=Cam(c['f'],c['r'],c['cx'],c['cy'],c['R'],c['pos']); s.P,s.D,s.ss=P,D,ss
        s.pot=pot_mesh(P); s.st=occluder_static(P)
        s.sh=Mesh().add(*box([0,0,.55],[.34,.52,.45]),'shell').done()
    def __call__(s,pos,R,tool=None,Rt=None,g=0):
        V=s.pot.V@R.T+np.asarray(pos)*10; p,_=s.cam.proj(V); lo=np.floor(p.min(0)).astype(int)-1; hi=np.ceil(p.max(0)).astype(int)+2
        x0,y0=np.clip(lo,0,224); x1,y1=np.clip(hi,0,224); M=np.zeros((224,224),bool)
        if x1<=x0 or y1<=y0: return M
        bx=(x0,y0,x1,y1); d,i,_=raster(s.cam,V,s.pot.F,s.ss,bx); occ=raster(s.cam,s.st.V,s.st.F,s.ss,bx)[0]
        if tool is not None:
            for m in [finger_mesh(s.P,g*10,k,s.D) for k in (-1,1)]+[s.sh]:
                occ=np.minimum(occ,raster(s.cam,m.V@Rt.T+np.asarray(tool)*10,m.F,s.ss,bx)[0])
        v=(np.isfinite(d)&(d<occ+.02)).astype(float); h,w=v.shape
        M[y0:y1,x0:x1]=v.reshape(h//s.ss,s.ss,w//s.ss,s.ss).mean((1,3))>=.5
        return M
