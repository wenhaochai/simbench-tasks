"""Offline: pour peas into the box and let them settle. Writes packing.npy (over-full; sim.py removes the peas above the surface seen in the first frame)."""
import numpy as np, sys
import engine as E
from geom import *
from params import *
rng=np.random.default_rng(1)
top=.42; k=(top-BZ0)/(BZ1-BZ0); 
walls=quads(BF,BR,BZ0,BZ1)+quads(BR,BR,BZ1,top)[1:]
g=np.stack(np.meshgrid(np.arange(.245,.440,2.12*RP),np.arange(-.108,.004,2.12*RP),np.arange(BZ0+RP,.40,2.12*RP),indexing='ij'),-1).reshape(-1,3)
g=g[np.argsort(g[:,2],kind='stable')][:NPACK]; g=g+rng.uniform(-.0002,.0002,g.shape)
print(len(g),g[:,2].max())
par=list(PAR); par[1]=.3; par[3]=.05
E.init(g,RP,MP,par)
for q in walls: E.poly(q)
for f in SF: E.poly(SCOOP[f],True)
T=np.tile(np.r_[np.eye(3).ravel(),0,0,5.],(400,1))
import time; t=time.time()
for i in range(6): n=E.run(T,0,25,.01); X=E.get(); print(i,n,X[:,2].max(),np.abs(E.get(True)).max(),time.time()-t)
X=X[(X[:,2]>BZ0)]; h=np.histogram2d(X[:,0],X[:,1],bins=[6,4]); print(len(X),np.percentile(X[:,2],[50,90,99]))
np.save('packing.npy',X.astype(np.float32))
