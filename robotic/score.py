"""error(pred, real), per frame, in px: how far the pixels of one silhouette must move on average to become the other one (earth mover's distance; shared pixels stay).
0 = same silhouette; a pure shift by d px gives d; turning the object counts too. Pixels without a partner (the areas differ) count with their distance to the other silhouette. An empty prediction costs 100 px.
Usage: python score.py EXAMPLES_DIR OUT_DIR   (OUT_DIR/<case>/masks.npz)"""
import sys,os,cv2,numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
K=160
def one(p,r):
    if not r.any(): return np.nan
    if not p.any(): return 100.
    a,b=p&~r,r&~p; na,nb=int(a.sum()),int(b.sum()); n=max(na,nb)
    if not n: return 0.
    k=min(K,n); s=lambda m,c: (lambda q:q[np.linspace(0,len(q)-1,round(k*c/n)).round().astype(int)] if round(k*c/n) else q[:0])(np.argwhere(m))
    A,B=s(a,na),s(b,nb); d=lambda m:cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5); C=cdist(A,B); i,j=linear_sum_assignment(C); t=C[i,j].sum()
    u=np.setdiff1d(np.arange(len(A)),i); v=np.setdiff1d(np.arange(len(B)),j); t+=d(r)[tuple(A[u].T)].sum()+d(p)[tuple(B[v].T)].sum()
    return min(100.,t/k*n/max(p.sum(),r.sum()))
def error(P,R):
    if P.shape!=R.shape: raise ValueError(f'masks have shape {P.shape}, expected {R.shape}')
    return np.array([one(p,r) for p,r in zip(P.astype(bool),R)])
if __name__=='__main__':
    n=s=0
    for c in sorted(os.listdir(sys.argv[1])):
        R=np.load(f'{sys.argv[1]}/{c}/truth.npz')
        for k in R.files: e=error(np.load(f'{sys.argv[2]}/{c}/masks.npz')[k],R[k]); z=error(np.repeat(R[k][:1],len(R[k]),0),R[k]); n+=np.nansum(e); s+=np.nansum(z); print(c,k,'mean error px',np.nanmean(e).round(1),'if nothing moved',np.nanmean(z).round(1))
    print('skill (1 = real, 0 = nothing moves)',round(1-n/s,3))
