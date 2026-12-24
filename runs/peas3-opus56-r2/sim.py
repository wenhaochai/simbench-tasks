"""python sim.py IN OUT [--render] : peas scooped from a box and poured in a tray, discrete element simulation."""
import sys, os, time
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[v]='1'
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
import engine as E, params as P
from geom import *
cv2.setNumThreads(1)
HERE=os.path.dirname(os.path.abspath(__file__))
W,H=640,480
CAMV=np.r_[RC.ravel(),TC,CAM[6],CAM[7],320.,240.]

def fan(q): q=np.asarray(q); return np.stack([np.stack([q[0],q[i],q[i+1]]) for i in range(1,len(q)-1)])

def red_tray(first,region):
    """silhouette of the red tray in the first frame, without its two handles"""
    n,lab,st,cen=cv2.connectedComponentsWithStats((region>0).astype(np.uint8))
    i=max(range(1,n),key=lambda j:cen[j][0]); near=cv2.dilate((lab==i).astype(np.uint8),np.ones((41,41)))
    b,g,r=[first[...,k].astype(int) for k in range(3)]
    m=((r>1.8*g)&(r>1.8*b)&(r>45)).astype(np.uint8)&near
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((61,61),np.uint8))
    return m>0
def fit_tray(first,region):
    """Shift and turn of the tray on the table, from its outline in the first frame."""
    from scipy.optimize import minimize
    m=red_tray(first,region)
    def sil(p):
        h=cv2.convexHull(proj(np.concatenate(tray(*p)[1:])).reshape(-1,2).astype(np.float32)); im=np.zeros((H,W),np.uint8)
        cv2.fillPoly(im,[np.round(h*16).astype(np.int32)],1,shift=4); return im>0
    cost=lambda q:np.logical_xor(sil(q*[.01,.01,.05]),m).sum()
    best=min(((cost(np.array([a,b,0.])),a,b) for a in np.linspace(-2,2,17) for b in np.linspace(-2,2,17)))
    r=minimize(cost,[best[1],best[2],0],method='Nelder-Mead',options=dict(initial_simplex=np.array([[0,0,0],[.2,0,0],[0,.2,0],[0,0,.4]])+[best[1],best[2],0],maxiter=100))
    return r.x*[.01,.01,.05]-P.TBIAS

def fit_surface(img,q0):
    """Height of the peas along the far and the left wall of the box, seen as the line where peas meet wall in the first frame;
    returns coefficients of z = a + b x + c y + d x y (about the centre of the box)."""
    b=cv2.GaussianBlur(img,(0,0),1.5).astype(float); ch=b.max(2)-b.min(2); sat=255*ch/np.maximum(b.max(2),1)
    R,t=fk(q0)[-1]; occ=np.zeros((H,W),np.uint8)
    S=proj(SCOOP@R.T+t); cv2.fillPoly(occ,[cv2.convexHull(S.astype(np.float32)).astype(np.int32)],1); occ=cv2.dilate(occ,np.ones((13,13)))
    lo=[]
    nf=np.cross(BOX[1][1]-BOX[1][0],BOX[1][3]-BOX[1][0]); nl=np.cross(BOX[4][1]-BOX[4][0],BOX[4][3]-BOX[4][0])
    pea=(sat>P.SAT)|(ch>P.CHR)
    def ok(X): return X[2]>-.02 and X[2]<.062
    for u in range(70,165,2):          # far wall: first pea from the top
        rim=int(proj([.2145,-.13+(u-45)/123*.165,.063])[1])+4
        c=np.where(pea[rim+18:200,u])[0]
        if len(c):
            y=rim+18+c[0]; X=hitplane([u,y],BOX[1][0],nf)
            if not occ[max(0,y-6):y+4,u].any() and ok(X) and -.12<X[1]<.01: lo.append(X)
    nfar=len(lo)
    for y in range(90,215,2):          # left wall: first pea from the left
        c=np.where(pea[y,0:150])[0]
        if len(c) and c[0]>1:
            u=c[0]; X=hitplane([u,y],BOX[4][0],nl)
            if not occ[y,max(0,u-6):u+4].any() and ok(X): lo.append(X)
    return np.array(lo).reshape(-1,3),nfar

def shadow_heights(img,q):
    """Heights of the peas where the shadows of the scoop's tip and right corner fall in the first frame: the two heights
    for which the lamp and the known scoop put a dark edge where the picture has one."""
    R,t=fk(q)[-1]; S=SCOOP@R.T+t; g=np.log(cv2.GaussianBlur(img,(0,0),2).astype(float).mean(2)+5)
    pj=lambda V,z: proj(LIGHT+(V-LIGHT)*((z-LIGHT[2])/(V[2]-LIGHT[2])))
    occ=np.zeros(g.shape,np.uint8); cv2.fillPoly(occ,[cv2.convexHull(proj(S).astype(np.float32)).astype(np.int32)],1); occ=cv2.dilate(occ,np.ones((9,9)))
    def edge(a,b,side,lo,hi):
        s=np.linspace(lo,hi,30)[:,None]; p=a+(b-a)*s; n=np.array([-(b-a)[1],(b-a)[0]]); n=n/np.linalg.norm(n)*side; v=[]
        for d in (4,7): 
            i=(p+n*d).round().astype(int); o=(p-n*d).round().astype(int)
            ok=(i.min(1)>=0)&(o.min(1)>=0)&(occ[i[:,1].clip(0,479),i[:,0].clip(0,639)]==0)&(occ[o[:,1].clip(0,479),o[:,0].clip(0,639)]==0)
            if ok.sum()<5: return 0
            v.append(np.clip(g[o[ok,1],o[ok,0]]-g[i[ok,1],i[ok,0]],-.3,.7).mean())
        return np.mean(v)
    L,Rr,T=S[1],S[2],S[3]; best=[]
    zl=.025
    for zt in np.arange(.026,.071,.003):
        a=pj(T,zt); left=edge(a,pj(L,zl),1,.0,.6)
        for zr in np.arange(.02,.061,.003):
            b=pj(Rr,zr); best.append((edge(a,b,-1,.0,.95)+.7*left+ -60*(zr-.043)**2,zt,zr))
    e,zt,zr=max(best); return (zt,zr) if e>.35 else (.055,.038)
def poses(rb):
    """hand poses every P.TP seconds from the recorded joints (monotone cubic between the samples)"""
    from scipy.interpolate import PchipInterpolator
    t=rb['t']; f=PchipInterpolator(t,rb['joints'],axis=0); n=int(round((t[-1]-t[0])/P.TP))
    T=np.empty((n+1,12))
    for i in range(n+1):
        R,p=fk(f(min(t[0]+i*P.TP,t[-1])))[-1]; T[i]=np.r_[R.ravel(),p]
    fr=np.clip(np.round((t-t[0]-P.LAG)/P.TP).astype(int),0,n)
    return T,fr

def surface(first,q0):
    """Peas before the first scoop: a smooth surface through heights read in this first frame (line where peas meet the far
    and left wall, shadow of the scoop); between them the usual shape of the heap in the dev videos (P.SURF)."""
    from scipy.interpolate import RBFInterpolator
    pts,nf=fit_surface(first,q0); C=np.array(P.SURF)
    B=lambda p:np.c_[np.ones(len(p)),(p[:,0]-.337)/.1]; c=np.zeros(2)
    if len(pts)>5:
        f=RBFInterpolator(C[:,:2]*10,C[:,2]); r=pts[:,2]-f(pts[:,:2]*10); ok=np.abs(r-np.median(r))<.008; A=np.r_[B(pts[ok]),np.diag([4,8.])]; c=np.linalg.lstsq(A,np.r_[r[ok],0,0],rcond=None)[0]
    C[:,2]+=B(C)@np.clip(c,-.006,.006)
    zt,zr=shadow_heights(first,q0)
    D=np.array([[.411,-.063,zt],[.288,.012,zr],[.35,-.026,(zt+zr)/2],[.291,-.025,zr-.004],[.43,-.10,zt-.004],[.45,-.04,zt],[.445,.018,(zt+.05)/2],[.36,.022,(zt+zr)/2+.002]])
    C=np.r_[C,D]; f=RBFInterpolator(C[:,:2]*10,C[:,2],smoothing=.01)
    return (*c,zt,zr),lambda X:np.minimum(f(X[:,:2]*10)+P.SURFZ,.066),pts,nf

def simulate(ind,log=False,limit=1e9):
    t0=time.time()
    rb=np.load(f'{ind}/robot.npz'); first=cv2.imread(f'{ind}/first.png'); region=cv2.imread(f'{ind}/region.png',0)
    tr=fit_tray(first,region); TQ=tray(*tr)
    T,fr=poses(rb)
    c,zs,pts,nf=surface(first,rb['joints'][0])
    if log: print('tray',tr.round(4),'surface',np.round(c,4),len(pts),nf)
    X=np.load(HERE+'/packing.npy').astype(float)
    X=X[X[:,2]+.4*P.RP<zs(X)]
    E.init(X,P.RP,P.MP,P.PAR)
    for q in [TABLE]+BOX+TQ: E.poly(q)
    for f in SF: E.poly(SCOOP[f],True)
    E.run(np.tile(T[0],(81,1)),0,80,P.TP)
    out=[E.get()]
    M=rot('z',tr[2])[:2,:2]
    for i in range(1,len(fr)):
        if time.time()-t0>limit:            # far too slow computer: stop here, the last state is shown until the end
            out+=[out[-1]]*(len(fr)-i); print('time limit reached at frame',i); break
        if fr[i]>fr[i-1]: E.run(T,fr[i-1],fr[i],P.TP)
        out.append(E.get())
    XX=np.array(out); L=(XX[...,:2]-TCEN-tr[:2])@M
    intray=(np.abs(L[...,0])<.108)&(np.abs(L[...,1])<.074)&(XX[...,2]>TZ0-.004)&(XX[...,2]<TZ1+.004)
    # grams: weight of the peas that lie in the tray (those still in the scoop above it are left out)
    Rs=T[fr,:9].reshape(-1,3,3); ps=T[fr,9:]
    for i in range(len(XX)):
        a=np.where(intray[i])[0]
        if len(a):
            l=(XX[i,a]-ps[i])@Rs[i]; ins=np.ones(len(a),bool)
            for f in SF:
                v=SCOOP[f]; n=np.cross(v[1]-v[0],v[2]-v[0]); n/=np.linalg.norm(n)
                if (np.array([.04,0,-.05])-v[0])@n<0: n=-n
                ins&=(l-v[0])@n>-.001
            ins&=l[:,2]<-.02
            intray[i,a[ins]]=False
    return dict(X=XX.astype(np.float32),T=T[fr],tray=tr,TQ=TQ,grams=intray.sum(1)*P.MP*1e3,region=region>0,first=first,joints=rb['joints'])

def static_tris(TQ):
    A=[fan(q) for q in BOX]+[fan(q) for q in TQ]
    return np.concatenate(A)
def masks(S):
    st=static_tris(S['TQ']); z0,i0=E.buf(W,H); E.tris(st,np.zeros(len(st)),CAMV,z0,i0)
    out=np.zeros((len(S['X']),H,W),bool)
    for i,X in enumerate(S['X']):
        zb,ib=z0.copy(),i0.copy(); Rh,p=S['T'][i,:9].reshape(3,3),S['T'][i,9:]
        E.tris((SCOOP@Rh.T+p)[SF],np.ones(4),CAMV,zb,ib); E.spheres(X,P.RP*P.RVIS,CAMV,zb,ib,10)
        m=(ib>=10).astype(np.uint8); out[i]=(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))>0)&S['region']
    return out

if __name__=='__main__':
    t0=time.time(); ind,outd=sys.argv[1:3]; os.makedirs(outd,exist_ok=True)
    S=simulate(ind,limit=330 if '--render' in sys.argv else 150); t1=time.time()
    np.savez_compressed(f'{outd}/masks.npz',peas=masks(S)); np.savez_compressed(f'{outd}/scale.npz',grams=S['grams'].astype(float))
    print('simulated',round(t1-t0,1),'s, masks',round(time.time()-t1,1),'s',flush=True)
    if '--render' in sys.argv:
        import render; render.render(S,outd); print('total',round(time.time()-t0,1),'s')
