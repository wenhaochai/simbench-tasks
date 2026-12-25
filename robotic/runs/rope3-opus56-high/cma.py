import numpy as np
def cma(f,x0,s0,n_it=200,lam=None,seed=0,mapf=map,verbose=0,tcut=1e9,cb=None):
    import time; t0=time.time()
    rng=np.random.default_rng(seed); n=len(x0); lam=lam or 4+int(3*np.log(n)); mu=lam//2
    w=np.log(mu+.5)-np.log(np.arange(1,mu+1)); w/=w.sum(); me=1/(w**2).sum()
    cc=(4+me/n)/(n+4+2*me/n); cs=(me+2)/(n+me+5); c1=2/((n+1.3)**2+me); cm=min(1-c1,2*(me-2+1/me)/((n+2)**2+me)); d=1+2*max(0,np.sqrt((me-1)/(n+1))-1)+cs
    chi=np.sqrt(n)*(1-1/(4*n)+1/(21*n*n)); s0=np.broadcast_to(np.asarray(s0,float),(n,)); m=np.zeros(n); sg=1.; C=np.eye(n); pc=np.zeros(n); ps=np.zeros(n); best=(np.inf,x0.copy())
    for g in range(n_it):
        D,Bm=np.linalg.eigh(C); D=np.sqrt(np.maximum(D,1e-20)); z=rng.standard_normal((lam,n)); y=(z*D)@Bm.T; X=x0+(m+sg*y)*s0
        F=np.array(list(mapf(f,X))); o=np.argsort(F)
        if F[o[0]]<best[0]: best=(F[o[0]],X[o[0]].copy())
        yw=w@y[o[:mu]]; m=m+sg*yw; ps=(1-cs)*ps+np.sqrt(cs*(2-cs)*me)*(Bm@((Bm.T@yw)/D)); h=np.linalg.norm(ps)/np.sqrt(1-(1-cs)**(2*g+2))<(1.4+2/(n+1))*chi
        pc=(1-cc)*pc+h*np.sqrt(cc*(2-cc)*me)*yw; C=(1-c1-cm)*C+c1*np.outer(pc,pc)+cm*(y[o[:mu]].T*w)@y[o[:mu]]; sg*=np.exp(cs/d*(np.linalg.norm(ps)/chi-1)); C=(C+C.T)/2
        if verbose and g%verbose==0: print(g,best[0],np.median(F),sg,round(time.time()-t0),flush=True)
        if cb: cb(g,x0+m*s0,sg)
        if time.time()-t0>tcut: break
    return best[1],best[0],x0+m*s0
