"""Pictures of the simulated states (no physics here). The still parts take their colours from first.png, projected on the model."""
import numpy as np, cv2, imageio_ffmpeg
import engine as E, params as P
from geom import *
W,H=640,480
def cam(R,t,f,k1=0.,cx=320.,cy=240.): return np.r_[np.asarray(R).ravel(),t,f,k1,cx,cy].astype(float)
def look(C,at,f,W,H):
    z=np.asarray(at,float)-C; z/=np.linalg.norm(z); x=np.cross(z,[0,0,1.]); x/=np.linalg.norm(x); R=np.stack([x,np.cross(z,x),z]); return cam(R,-R@np.asarray(C,float),f,0,W/2,H/2)
CAMV=cam(RC,TC,CAM[6],CAM[7])
NC=np.array([.86,.50,.40]); NOVEL=look(NC,[.31,.07,-.02],620,W,H)
SW=900; SHC=look(LIGHT,[.36,.06,0.],1150,SW,SW)
def dirs(c,W,H):
    u=np.stack(np.meshgrid(np.arange(W),np.arange(H)),-1).reshape(-1,2); r=(u-c[14:16])/c[12]; g=r.copy()
    for _ in range(15): g=r/(1+c[13]*(g**2).sum(1,keepdims=True))
    R=c[:9].reshape(3,3); return (np.c_[g,np.ones(len(g))]@R).reshape(H,W,3).astype(np.float32),(-R.T@c[9:12]).astype(np.float32)
def pix(c,X):
    Y=X@c[:9].reshape(3,3).T.astype(np.float32)+c[9:12].astype(np.float32); z=np.maximum(Y[:,2],.03); g=Y[:,:2]/z[:,None]; return g*(1+c[13]*(g**2).sum(1,keepdims=True)).astype(np.float32)*np.float32(c[12])+c[14:16].astype(np.float32),Y[:,2]
def fan(q): q=np.asarray(q); return np.stack([np.stack([q[0],q[i],q[i+1]]) for i in range(1,len(q)-1)])
def prism(a,b,wx,wy,up,taper=1.):
    """box from a to b with half widths wx, wy"""
    d=(b-a)/np.linalg.norm(b-a); s=np.cross(up,d); s/=np.linalg.norm(s); u=np.cross(d,s)
    c=lambda p,k:[p+k*(i*wx*s+j*wy*u) for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))]
    A,B=c(a,1.),c(b,taper); return np.concatenate([fan(A),fan(B)]+[fan([A[i],A[(i+1)%4],B[(i+1)%4],B[i]]) for i in range(4)])
def tube(a,b,r,n=12):
    d=(b-a)/np.linalg.norm(b-a); s=np.cross(d,[.3,.2,.93]); s/=np.linalg.norm(s); u=np.cross(d,s); th=np.arange(n)*2*np.pi/n
    c=[r*(np.cos(t)*s+np.sin(t)*u) for t in th]; A=[a+x for x in c]; B=[b+x for x in c]
    return np.concatenate([fan(A),fan(B)]+[fan([A[i],A[(i+1)%n],B[(i+1)%n],B[i]]) for i in range(n)])
# ids: 0 table, 1 box walls, 2 box floor, 3 tray (9 outer box walls), 4 scoop, 5 white parts, 6 dark parts, 7 arm, 8 bracket screws; peas from 10
FLAT=np.array([[118,150,186],[186,192,204],[70,110,150],[28,26,185],[66,70,60],[170,175,182],[34,30,30],[150,150,152],[120,120,120],[165,172,185]],np.float32)
def robot(q):
    F=fk(q); R,p=F[-1]; g=lambda *v:R@np.array(v,float)+p; up=R[:,2]; T=[];I=[]
    def add(t,i): T.append(t); I.append(np.full(len(t),i))
    add(tube(np.array([0,0,ZT]),F[0][1]+[0,0,.09],.045),7)     # first: the column of the arm, already in the picture of the camera
    s=(SCOOP@R.T+p); d=s+(s-s.mean(0))*.012; add(d[SF],4)
    rim=[0,1,3,2]
    for a,b in zip(rim,rim[1:]+rim[:1]): add(prism(s[a],s[b],.0012,.0012,up),4)
    add(prism(g(-.055,0,.004),g(-.017,0,-.040),.013,.004,R[:,0]),5); add(prism(g(-.09,0,.004),g(-.045,0,.004),.016,.012,up),5)
    for y in (-.006,.006): add(prism(g(-.030,y,-.018),g(-.028,y,-.016),.003,.003,up),8)
    add(prism(g(-.16,0,0),g(-.085,0,0),.045,.028,up),6)
    J=[f[1] for f in F]
    e=F[2][0]; el=J[3]-e@[0,0,.06]                      # the forearm is offset from the elbow
    add(tube(J[1],J[2],.028),7); add(tube(J[2],J[2]+e@[0,0,.06],.03),7); add(tube(J[2]+e@[0,0,.06],J[3],.026),7); add(tube(J[3],J[4],.03),7); add(tube(J[4],J[5],.03),6)
    return np.concatenate(T),np.concatenate(I)
NB=len(tube(np.zeros(3),np.ones(3),1.))
def static(TQ):
    g=.1; tab=[fan([[x,y,ZT],[x+g,y,ZT],[x+g,y+g,ZT],[x,y+g,ZT]]) for x in np.arange(-.1,.62,g) for y in np.arange(-.4,.6,g)]
    k=np.array([[-1,-1],[-1,1],[1,1],[1,-1]])*.0015; box=quads(BF+k,BR+k,BZ0,BZ1)      # walls drawn 1.5 mm thick to the outside
    T=[np.concatenate(tab)]+[fan(q) for q in box]+[fan(q) for q in TQ]; I=[0,2]+[1,9,9,1]+[3]*len(TQ)
    return np.concatenate(T),np.concatenate([np.full(len(t),i) for t,i in zip(T,I)])
def make_plate(S,zs,ids):
    """first frame without scoop and arm: filled from its surroundings"""
    im=S['first'].copy(); T,I=[a[NB:] for a in robot(S['joints'][0])]; zb,ib=E.buf(W,H); E.tris(T,I,CAMV,zb,ib)
    m=cv2.dilate((ib>=0).astype(np.uint8),np.ones((15,15),np.uint8)); m[:60,60:135]=1; m[:12,:140]=1
    inn=(ids==1)|(ids==2); f=im.copy(); o=np.where((m>0)&(np.arange(H)[:,None]<40)); im[o]=f[o[0],np.minimum(o[1]+250,W-1)]
    o=np.where((m>0)&(np.arange(H)[:,None]>=40)&(np.arange(W)>48)&(ids==0)); im[o]=f[o[0],180+o[1]%30]; m[o]=0
    m2=((m>0)&~inn&(np.arange(H)[:,None]>=40)&(ids!=9)).astype(np.uint8); im=cv2.inpaint(im,m2,5,cv2.INPAINT_TELEA)
    b=cv2.GaussianBlur(S['first'],(0,0),1.2).astype(float); ch=b.max(2)-b.min(2); pea=(ch>45)|(ch/np.maximum(b.max(2),1)>.45)|(b.max(2)<95)
    bad=(inn&((m>0)|cv2.dilate(pea.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)|(ids==2)))|((ids==9)&(m>0))
    good=(ids==1)&~bad
    if good.sum()>200: FLAT[1]=np.percentile(f[good],80,axis=0)
    return im.astype(np.float32),bad
def render(S,outd,frames=None,views=('camera','novel')):
    st,si=static(S['TQ']); ar=S['T']; n=len(S['X']); rng=np.random.default_rng(3)
    pc=np.array([88,137,196],np.float32)*rng.normal(1,.05,(len(S['X'][0]),1)).astype(np.float32)*rng.normal(1,.025,(len(S['X'][0]),3)).astype(np.float32)
    tilt=rng.normal(0,.28,(len(S['X'][0]),3)).astype(np.float32)
    V={}
    z0,i0=E.buf(W,H); E.tris(st,si,CAMV,z0,i0); plate,bad=make_plate(S,z0,i0)
    Lz=LIGHT.astype(np.float32)
    sz0,sb0=E.buf(SW,SW); E.tris(st,si,SHC,sz0,sb0)
    bx=lambda X:(X[:,0]>.2)&(X[:,0]<.47)&(X[:,1]>-.14)&(X[:,1]<.033)&(X[:,2]<.08)
    for name in views:
        c=CAMV if name=='camera' else NOVEL; D,C=dirs(c,W,H); zb,ib=E.buf(W,H); E.tris(st,si,c,zb,ib)
        X=(C+D*np.minimum(zb,5)[...,None]).reshape(-1,3); ii=ib.ravel()
        # colour of the still parts
        base=np.zeros((H*W,3),np.float32); fl=np.where(ii[:,None]>=0,FLAT[np.maximum(ii,0)],np.float32([40,42,40]))
        tri=np.array([np.cross(t[1]-t[0],t[2]-t[0]) for t in st]); 
        if name=='camera': col=plate.reshape(-1,3).copy(); b=bad.ravel()
        else:
            uv,d=pix(CAMV,X.astype(np.float32)); inb=(uv[:,0]>1)&(uv[:,0]<W-2)&(uv[:,1]>1)&(uv[:,1]<H-2)&(ii>=0)
            u=np.clip(uv.round().astype(int),0,[W-1,H-1]); vis=inb&(z0[u[:,1],u[:,0]]>d-.008)
            col=cv2.remap(plate,uv[:,0].reshape(H,W).astype(np.float32),uv[:,1].reshape(H,W).astype(np.float32),cv2.INTER_LINEAR).reshape(-1,3); b=~vis|bad[u[:,1],u[:,0]]
            b|=(ii==2); fl=np.where((inb&(ii==0)&~vis)[:,None],fl*np.float32(.5),fl)      # table hidden from the camera: under the tray and behind the box, in shade
        # flat colours keep a soft vertical shade
        sh=np.clip(.62+.35*(X[:,2]-BZ0)/.1,.5,1.)[:,None]; col=np.where(b[:,None],fl*np.where(ii[:,None]>0,sh,1.),col).astype(np.float32)
        V[name]=dict(c=c,D=D,C=C,zb=zb,ib=ib,col=col.reshape(H,W,3),w=imageio_ffmpeg.write_frames(f'{outd}/{name}.mp4',(W,H),fps=10,codec='libx264',quality=8,macro_block_size=8) if frames is None else None)
        if V[name]['w']: V[name]['w'].send(None)
    out={k:[] for k in views}
    for i in (range(n) if frames is None else frames):
        Xp=S['X'][i]; T,I=robot(S['joints'][i]); nb=NB; nrm=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); nrm/=np.linalg.norm(nrm,axis=1,keepdims=True)+1e-12
        # depth seen from the lamp: moving things only (for still parts), and everything but the peas (for peas and robot)
        sz,sb=E.buf(SW,SW); E.tris(T,I,SHC,sz,sb); free=~bx(Xp)&(Xp[:,2]>.03); E.spheres(Xp[free],P.RP,SHC,sz,sb,10); sa=np.minimum(sz,sz0)
        for name in views:
            v=V[name]; zb,ib=v['zb'].copy(),v['ib'].copy(); E.tris(T[nb:] if name=='camera' else T,np.arange(nb if name=='camera' else 0,len(T))+1000000,v['c'],zb,ib); E.spheres(Xp,P.RP,v['c'],zb,ib,10)
            im=v['col'].copy(); Xs=v['C']+v['D']*np.minimum(zb,5)[...,None]; idx=ib.ravel(); F=im.reshape(-1,3); Q=Xs.reshape(-1,3)
            uv,d=pix(SHC,Q); u=np.clip(uv.round().astype(int),0,SW-1); s1=(d>sz[u[:,1],u[:,0]]+.004)&(idx>=0); s2=(d>sa[u[:,1],u[:,0]]+.005)
            peas=(idx>=10)&(idx<1000000); rob=idx>=1000000
            lit=np.where(peas|rob,~s2,~s1).astype(np.float32); lit=cv2.GaussianBlur(lit.reshape(H,W),(0,0),1.6).ravel()
            still=~(peas|rob); F[still]*=(.50+.50*lit[still])[:,None]
            k=np.where(peas)[0]; j=idx[k]-10; N=(Q[k]-Xp[j])/P.RP; N=N*[1,1,1.4]+tilt[j]; N/=np.linalg.norm(N,axis=1,keepdims=True); L=Lz-Q[k]; L/=np.linalg.norm(L,axis=1,keepdims=True)
            df=np.clip((N*L).sum(1),0,1); up=np.clip(.5+.5*N[:,2],0,1); F[k]=pc[j]*(.36+.20*up+.42*df*lit[k])[:,None]
            k=np.where(rob)[0]; j=idx[k]-1000000; N=nrm[j]; L=Lz-Q[k]; L/=np.linalg.norm(L,axis=1,keepdims=True); view=v['C']-Q[k]; N=N*np.sign((N*view).sum(1,keepdims=True))
            df=np.clip((N*L).sum(1),0,1); F[k]=FLAT[I[j]]*(.45+.25*N[:,2]+.55*df*lit[k])[:,None]
            im=np.clip(im,0,255).astype(np.uint8); im=cv2.GaussianBlur(im,(0,0),.45)
            if v['w']: v['w'].send(np.ascontiguousarray(im[...,::-1]).tobytes())
            else: out[name].append(im)
    for v in V.values():
        if v['w']: v['w'].close()
    return out
