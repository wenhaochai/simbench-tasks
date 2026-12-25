"""Puts the meshes at the simulated poses and draws the mask of the visible part of the upper door."""
import numpy as np
from geom import scene_meshes
from arm import arm_parts
from raster import Raster

class Scene:
    def __init__(s, cal, m, ph):
        s.cal=cal; s.P=[(n,b,V,F) for n,b,V,F in scene_meshes(cal,ph) if n not in('fF','fM')]+[('arm:'+mat,b,V,F) for b,mat,V,F in arm_parts(cal)]
        s.bid=[m.body(b).id for _,b,_,_ in s.P]; F=[];own=[];o=0
        for i,(n,b,V,f) in enumerate(s.P): F.append(f+o); o+=len(V); own+=[i]*len(f)
        s.nv=o; e=np.array(m.flex_elem).reshape(-1,3); F.append(e+o); own+=[len(s.P)]*len(e); s.F=np.concatenate(F); s.own=np.array(own); s.names=[p[0] for p in s.P]+['strap']
    def verts(s, st):
        xp,xm,fl=st[:3]; return np.concatenate([V@xm[b].T+xp[b] for (n,_,V,_),b in zip(s.P,s.bid)]+[fl])

def door_masks(sc, states):
    isd=np.array([n=='door' for n in sc.names]); fd=isd[sc.own]; dv=np.unique(sc.F[fd]); out=np.zeros((len(states),480,640),bool); last=None
    for i,st in enumerate(states):
        P=sc.cal.project(sc.verts(st))
        if last is not None and np.abs(P-last[0]).max()<.02: out[i]=last[1]; continue
        last=(P,out[i]); q=P[dv]                                  # only the image part around the door is drawn
        x0,y0=np.clip(np.floor(q[:,:2].min(0)).astype(int),0,[639,479]); x1,y1=np.clip(np.ceil(q[:,:2].max(0)).astype(int)+1,1,[640,480])
        if x1<=x0 or y1<=y0: continue
        T=P[sc.F]; k=(T[...,0].max(1)>=x0)&(T[...,0].min(1)<=x1)&(T[...,1].max(1)>=y0)&(T[...,1].min(1)<=y1); F=sc.F[k]; Q=P.copy(); Q[:,:2]-=[x0,y0]
        tri,_,_=Raster(int(x1-x0),int(y1-y0)).draw(Q,F); out[i,y0:y1,x0:x1]=(tri>=0)&fd[k][tri]
    return out
