"""camera.mp4 and novel.mp4: textured software rendering of the simulated states.
Colours and wood texture come from first.png of the same run; surfaces that it does not show get plain materials."""
import os, numpy as np, cv2, imageio_ffmpeg
from model import *
from geom import box_mesh, hull_mesh, prism
from arm import arm_parts, bx, disc
from raster import Raster

SS=2                                                            # supersampling
def tube(P, r, n=6):
    """tube along points P"""
    from scipy.interpolate import CubicSpline
    P=np.asarray(P,float); P=CubicSpline(np.linspace(0,1,len(P)),P)(np.linspace(0,1,14)); T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]
    a=np.cross(T,[.3,.5,.8]); a/=np.linalg.norm(a,axis=1)[:,None]; b=np.cross(T,a); w=np.linspace(0,2*np.pi,n,endpoint=False)
    V=(P[:,None]+r*(a[:,None]*np.cos(w)[None,:,None]+b[:,None]*np.sin(w)[None,:,None])).reshape(-1,3); F=[]
    for i in range(len(P)-1):
        for j in range(n): k=(j+1)%n; F+=[(i*n+j,i*n+k,(i+1)*n+k),(i*n+j,(i+1)*n+k,(i+1)*n+j)]
    return V,np.array(F)
def quad(o, a, b, na=8, nb=8):
    """grid on o + s a + t b, s,t in 0..1"""
    s,t=np.meshgrid(np.linspace(0,1,na+1),np.linspace(0,1,nb+1),indexing='ij'); V=np.array(o,float)+s.reshape(-1,1)*np.array(a,float)+t.reshape(-1,1)*np.array(b,float)
    i=(np.arange(na)[:,None]*(nb+1)+np.arange(nb)).ravel(); q=np.stack([i,i+nb+1,i+nb+2,i+1],1); return V,np.r_[q[:,[0,1,2]],q[:,[0,2,3]]],np.stack([s.ravel(),t.ravel()],1)
def outward(V, F):
    T=V[F]-V.mean(0); return F if np.einsum('ij,ij->i',T[:,0],np.cross(T[:,1],T[:,2])).sum()>0 else F[:,::-1]
def corner_normals(V, F, deg=50):
    n=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); A=np.linalg.norm(n,axis=1)+1e-12; u=n/A[:,None]; N=np.zeros((len(F),3,3)); c=np.cos(np.radians(deg)); by={}
    key=np.round(V*1e5).astype(int); ids={}; vid=np.array([ids.setdefault(tuple(k),len(ids)) for k in key]); 
    for i,f in enumerate(F):
        for v in f: by.setdefault(vid[v],[]).append(i)
    for i,f in enumerate(F):
        for j,v in enumerate(f): L=np.array(by[vid[v]]); L=L[u[L]@u[i]>c]; w=n[L].sum(0); N[i,j]=w/(np.linalg.norm(w)+1e-12)
    return N

# colours (BGR 0..1) of what first.png cannot give
COL=dict(black=(.085,.075,.075),servo2=(.13,.115,.11),bracket=(.135,.117,.112),steel=(.74,.71,.69),label=(.09,.17,.24),hole=(.70,.66,.62),wire=(.10,.09,.16),wireg=(.52,.48,.47),
         card=(.275,.345,.465),cardedge=(.26,.36,.50),inner=(.30,.42,.55),edge=(.165,.225,.33),dark=(.10,.13,.17),strap=(.74,.80,.84),red=(.05,.05,.27))
LIGHT=np.array([.75,.35,.55]); LIGHT=LIGHT/np.linalg.norm(LIGHT)        # window: from the camera side, above
def light(n): return .50+.50*np.clip(n@LIGHT,0,1)+.12*np.clip(n[...,2],-1,1)

class Look:
    """textures taken out of first.png with the box at its start pose"""
    def __init__(s, cal, pose, img, orange):
        s.cal=cal; s.d=d=cal.dim; s.R=box_R(pose[2]); s.o=np.array([pose[0],pose[1],0.]); s.img=img
        W,H=d['W'],d['H']; DB=PHYS['depth']; k=1500                    # texture pixels per metre
        # clean picture: straps painted over so that they are not baked into the wood
        m=np.zeros(img.shape[:2],np.uint8); dr=np.array([0,d['vp'],d['np']]); V,_,_=strap_mesh(cal,PHYS); P=cal.project((V*[1.1,1,1]+dr-[W*.05,0,0])@s.R.T+s.o)[:,:2]; s.uhull=cv2.convexHull(P.astype(np.float32)); cv2.fillConvexPoly(m,s.uhull.astype(np.int32),1)
        LV,_=lower_strap(cal); P=cal.project(LV@s.R.T+s.o)[:,:2]; cv2.fillConvexPoly(m,cv2.convexHull(P.astype(np.float32)).astype(np.int32),1); s.strapmask=cv2.dilate(m,np.ones((7,7)))
        c=s.clean=cv2.inpaint(img,s.strapmask,4,cv2.INPAINT_TELEA)
        def tex(o,a,b):                                                # rectified picture of the rectangle o + s a + t b
            na,nb=int(np.linalg.norm(a)*k),int(np.linalg.norm(b)*k); S,T=np.meshgrid((np.arange(na)+.5)/na,(np.arange(nb)+.5)/nb,indexing='ij'); X=np.array(o)+S[...,None]*np.array(a)+T[...,None]*np.array(b)
            P=cal.project(X.reshape(-1,3)@s.R.T+s.o).reshape(na,nb,3); x=P[...,0]; xe=np.maximum(x.max(0,keepdims=True)-4,12) if a[2]>0 else np.full((1,nb),1e4); p=xe-2; y_=np.mod(x-2,2*p); x=np.where(x<2,2+np.where(y_>p,2*p-y_,y_),x); return cv2.remap(c,x.astype(np.float32),P[...,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)/255
        e=.0015; s.t={}; s.t['side']=tex((0,e,-DB),(0,0,DB-e),(0,H-2*e,0)); s.t['front']=tex((e/2,e,0),(W-e,0,0),(0,H-2*e,0))
        u0,u1=d['t']+d['ga'],W-d['t']-d['gb']; s.t['door']=tex((u0+e,d['vp']+d['l0']+e,d['np']+d['fn']),(u1-u0-2*e,0,0),(0,d['l1']-d['l0']-2*e,0))
        b=tex((d['t']+.004,d['tb']+.004,d['blue_n']),(W-2*d['t']-.008,0,0),(0,d['vd1']-d['tb']-.008,0)); s.t['blue']=s.blue(b)
        w=s.t['side'].reshape(-1,3); s.wood=np.median(w,0); s.orange=orange
        self_=s.t['side']; s.t['top']=np.clip(self_.transpose(1,0,2)[:, :]*1.05,0,1)
    def blue(s, b):
        """drawer front: smooth colour field + the lettering"""
        n,m=b.shape[:2]; X,Y=np.meshgrid(np.linspace(-1,1,n),np.linspace(-1,1,m),indexing='ij'); A=np.stack([X*0+1,X,Y,X*Y,X*X,Y*Y],-1); med=np.median(b.reshape(-1,3),0); g=(np.abs(b-med).max(-1)<.16); o=np.zeros_like(b)
        for c in range(3): o[...,c]=A@np.linalg.lstsq(A[g],b[...,c][g],rcond=None)[0]
        t=np.zeros((400,900),np.uint8); x=60                     # thin type writer letters, drawn stroke by stroke
        for ch in 'Tea box':
            for q in STROKES[ch]: cv2.polylines(t,[np.round((np.array(q,float)*[.92,1]*100+[x,120])*16).astype(np.int32)],False,255,9,cv2.LINE_AA,4)
            x+=112
        w=int(n*.58); h=int(w*400/900); a=np.zeros((m,n),np.float32); a[(m-h)//2-int(.02*m):(m-h)//2-int(.02*m)+h,int(n*.24):int(n*.24)+w]=cv2.resize(t,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255*.5
        a=a[::-1].T; return np.clip(o*(1-a[...,None])+np.array([.93,.90,.84])*a[...,None],0,1).astype(np.float32)
_c=lambda x,y,r,a,b:[(x+r*np.cos(t),y+r*np.sin(t)) for t in np.linspace(a,b,14)]
STROKES={'T':[[(.0,.15),(.0,0),(.8,0),(.8,.15)],[(.4,0),(.4,1)],[(.22,1),(.58,1)]],'e':[[(.1,.68)]+[(.68,.68)]+_c(.39,.68,.30,0,-np.pi*1.72)],'a':[[(.15,.45),(.3,.38),(.5,.38),(.6,.5),(.6,.92),(.72,1)],_c(.36,.80,.22,0,2*np.pi)],' ':[],
         'b':[[(.02,0),(.14,0),(.14,1)],_c(.42,.68,.29,0,2*np.pi)],'o':[_c(.4,.68,.31,0,2*np.pi)],'x':[[(.12,.38),(.68,1)],[(.68,.38),(.12,1)],[(.05,.38),(.22,.38)],[(.58,.38),(.75,.38)],[(.05,1),(.22,1)],[(.58,1),(.75,1)]]}

def loop_mesh(C, U, th):
    """ribbon loop: C (n,m,3) grid of its middle surface -> closed shell of thickness th"""
    n,m=C.shape[:2]; a=np.gradient(C,axis=0); b=np.gradient(C,axis=1); N=np.cross(a,b); N/=np.linalg.norm(N,axis=2)[...,None]+1e-12
    V=np.r_[(C+N*th/2).reshape(-1,3),(C-N*th/2).reshape(-1,3)]; q=n*m; F=[]
    i=(np.arange(n-1)[:,None]*m+np.arange(m-1)).ravel(); A=np.stack([i,i+m,i+m+1,i+1],1); F+=[A[:,[0,1,2]],A[:,[0,2,3]],A[:,[2,1,0]]+q,A[:,[3,2,0]]+q]
    for j in(0,m-1): i=np.arange(n-1)*m+j; B=np.stack([i,i+m,i+m+q,i+q],1); F+=[B[:,[0,1,2]],B[:,[0,2,3]]] if j else [B[:,[2,1,0]],B[:,[3,2,0]]]
    return V,np.concatenate(F),np.r_[N.reshape(-1,3),-N.reshape(-1,3)]
def fine(C, n=44):
    from scipy.interpolate import CubicSpline
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,C.shape[1]//2],axis=0),axis=1)+1e-6)]; return CubicSpline(s,C,axis=0)(np.linspace(0,s[-1],n))
def lower_strap(cal):
    """strap of the drawer (never touched): the same loop, fixed to the top of the blue front"""
    ph=dict(PHYS); d=cal.dim; V,_,_=strap_mesh(cal,ph); n1,n2=ph['s_n'],ph['s_m']; V=V.copy(); l0,n0=d['l1'],d['fn']; l=V[:,1]-l0; n=V[:,2]-n0; a=np.radians(33); V[:,1]=d['vd1']-.001+l*np.cos(a)+n*np.sin(a); V[:,2]=d['blue_n']-l*np.sin(a)+n*np.cos(a)
    C=fine(V.reshape(n1,n2,3)); M=loop_mesh(C,None,.0016); return M[0],M[1]

class World:
    def __init__(s, cal, m, look, novel):
        s.cal=cal; s.look=look; s.L=[]; d=cal.dim; W,H,t=d['W'],d['H'],d['t']; DB=PHYS['depth']; T=look.t; s.tex=[]; e=.0015
        def tx(name): s.tex.append(T[name]); return len(s.tex)-1
        A=lambda b,V,F,col,tex=-1,uv=None,deg=30,gain=1.,ref=None: s.L.append(dict(body=b,V=V,F=(F if tex>=0 else outward(V,F)),col=np.array(col,np.float32),tex=tex,uv=uv if uv is not None else np.zeros((len(V),2)),N=corner_normals(V,F if tex>=0 else outward(V,F),deg),gain=gain,ref=ref))
        nn=np.array([0,0,1.]); fl=lambda V,F:(V,F[:,::-1])
        # box: textured faces (light relative to the start pose, first.png already holds the shading) and plain inner faces
        tf,ts,td_,tb,tt=tx('front'),tx('side'),tx('door'),tx('blue'),tx('top')
        def face(o,a,b,tex,n,body='box',uvs=((0,1),(0,1)),gain=1.,dn=None):
            V,F,uv=quad(o,a,b); N=np.cross(a,b); F=F if N@np.array(n)>0 else F[:,::-1]; uv=np.stack([uvs[0][0]+uv[:,0]*(uvs[0][1]-uvs[0][0]),uvs[1][0]+uv[:,1]*(uvs[1][1]-uvs[1][0])],1); A(body,V,F,(1,1,1),tex,uv,gain=gain,ref=np.array(dn if dn is not None else n,float))
        for u0,u1,v0,v1 in((0,W,0,d['tb']),(0,W,d['vd1'],d['vd2']),(0,W,H-t,H),(0,t+.0005,d['tb'],d['vd1']),(W-t-.0005,W,d['tb'],d['vd1']),(0,t,d['vd2'],H-t),(W-t,W,d['vd2'],H-t)): far=u0>.1; y0,y1=(v0/H,v1/H) if v1<H else (d['vd1']/H,d['vd2']/H); face((u0,v0,0),(u1-u0,0,0),(0,v1-v0,0),ts if far else tf,(0,0,1),gain=.85 if far else 1.,uvs=((.90,.94) if far else (.0045,.016) if u1<.1 else (.004,.80),(y0,y1)))
        face((0,0,-DB),(0,0,DB),(0,H,0),ts,(-1,0,0)); face((W,0,-DB),(0,0,DB),(0,H,0),ts,(1,0,0),gain=.8,dn=(-1,0,0)); face((0,H,-DB),(0,0,DB),(W,0,0),tt,(0,1,0),gain=1.0,dn=(-1,0,0)); face((0,0,-DB),(W,0,0),(0,H,0),ts,(0,0,-1),gain=.8,dn=(-1,0,0)); face((0,0,-DB),(0,0,DB),(W,0,0),tt,(0,-1,0),gain=.6,dn=(-1,0,0))
        face((t,d['tb'],d['blue_n']),(W-2*t,0,0),(0,d['vd1']-d['tb'],0),tb,(0,0,1))
        I=COL['inner']
        for c,q in(((W/2,H-t/2,-DB/2-.0005),(W-.001,t-.001,DB-.001)),((t/2,H/2,-DB/2-.0005),(t-.001,H-.002,DB-.001)),((W-t/2,H/2,-DB/2-.0005),(t-.001,H-.002,DB-.001)),((W/2,(d['vd1']+d['vd2'])/2,-DB/2-.0005),(W-2*t,d['vd2']-d['vd1']-.001,DB-.001))): A('box',*box_mesh(c,q),I,gain=.55)
        A('box',*box_mesh((W/2,H/2,-DB+.0015),(W-2*t,H-2*t,.002)),COL['dark'])
        LV,LF=lower_strap(cal); A('box',LV,LF,COL['strap'],deg=60)
        # door with cardboard compartments
        fn,td=d['fn'],d['td']; u0,u1=t+d['ga'],W-t-d['gb']; b=fn-td; l0,l1=d['l0'],d['l1']
        V,F=box_mesh(((u0+u1)/2,(l0+l1)/2,fn-td/2-.0002),(u1-u0,l1-l0,td-.0004)); A('door',V,F,COL['edge'])
        face((u0,l0,fn),(u1-u0,0,0),(0,l1-l0,0),td_,(0,0,1),body='door')
        rr=l1-.006; a=np.linspace(0,np.pi/2,20); pol=np.r_[[(.002,b)],np.stack([.002+rr*np.cos(a),b-rr*np.sin(a)],1)]
        for k,u in enumerate(np.linspace(u0+.001,u1-.0025,4)): A('door',*prism(pol,u,u+.0015,0),COL['card'],gain=1. if k==0 else .75)
        A('door',*box_mesh((W/2,.002,b-rr/2),(u1-u0,.0015,rr)),COL['card'],gain=.7)
        # arm
        for bdy,mat,V,F in arm_parts(cal):
            if bdy=='base' and not novel: continue
            A(bdy,V,F,look.orange if mat=='orange' else COL[mat],deg=48 if mat in('orange','steel') else 25)
        for pts,bdy,r,c in((((-.028,.010,.015),(-.034,.012,-.003),(-.027,.012,-.017),(-.010,.010,-.016)),'hand',.0008,'wireg'),(((-.006,-.018,.012),(-.012,-.028,.004),(-.020,-.030,-.010),(-.026,-.020,-.022)),'hand',.0008,'wireg')): A(bdy,*tube(pts,r),COL[c],deg=60)
        h,L1,L2=cal.p['h'],cal.p['L1'],cal.p['L2']; e=np.array; s.wires=[]                   # cables between two links: (body, point, tangent) x 2
        for dy,c in((0,'wire'),(.0022,'red'),(-.0022,'wire')): s.wires+=[(m.body('pan').id,e([.011,dy-.004,h-.024]),e([.020,0,.012]),m.body('upper').id,e([.0125,dy-.004,.044]),e([.018,0,-.016]),COL[c]),(m.body('upper').id,e([.011,dy-.004,L1-.024]),e([.018,0,.012]),m.body('fore').id,e([.0125,dy-.004,.044]),e([.016,0,-.016]),COL[c]),(m.body('fore').id,e([.011,dy-.004,L2-.024]),e([.018,0,.010]),m.body('wrist').id,e([-.022,dy-.010,-.010]),e([.004,0,-.022]),COL[c])]
        s.basebody=m.body('base').id
        if novel: s.base(A)
        s.bid=[m.body(l['body']).id for l in s.L]; o=0; F=[]; own=[]
        for i,l in enumerate(s.L): F.append(l['F']+o); o+=len(l['V']); own+=[i]*len(l['F'])
        s.own=np.array(own); s.F=np.concatenate(F); s.nv=o; s.N=np.concatenate([l['N'] for l in s.L]); s.uv=np.concatenate([l['uv'][l['F']] for l in s.L]).astype(np.float32); s.col=np.array([l['col']*l['gain'] for l in s.L],np.float32)[s.own]; s.txi=np.array([l['tex'] for l in s.L])[s.own]
        R0=np.stack([look.R[:,0],look.R[:,1],look.R[:,2]],1); s.refl=np.array([light(R0@l['ref']) if l['ref'] is not None else 1. for l in s.L])[s.own]; s.texgain=np.array([l['gain'] for l in s.L],np.float32)[s.own]
        s.isb=np.array([l['body'] in('box','door') for l in s.L])
    def base(s, A):
        """foot of the arm: two clamp brackets around the pan servo"""
        T=s.cal.p['h']-.0655
        for y in(-.034,.028): A('base',*bx(-.012,.012,y,y+.003,T,T+.026),COL['bracket']); 
        for y in(-.034,.020): A('base',*bx(-.012,.012,y,y+.012,T,T+.003),COL['bracket'])
    def frame(s, st, extra=None):
        """world triangles of a state: positions, corner normals, colours, texture"""
        xp,xm,fl=st[:3]; V=np.concatenate([l['V']@xm[b].T+xp[b] for l,b in zip(s.L,s.bid)]); Rf=xm[np.array(s.bid)][s.own]; N=np.einsum('nij,nkj->nki',Rf,s.N)
        X=[];XF=[];XN=[];XC=[];o=len(V)
        for a,pa,ta,b,pb,tb,c in s.wires:                      # Bezier curve between the two links
            A0=xp[a]+xm[a]@pa; A1=A0+xm[a]@ta; B0=xp[b]+xm[b]@pb; B1=B0+xm[b]@tb; u=np.linspace(0,1,9)[:,None]; q,qf=tube((1-u)**3*A0+3*u*(1-u)**2*A1+3*u*u*(1-u)*B1+u**3*B0,.0008,5)
            ctr=q.reshape(-1,5,3).mean(1); nn=q-np.repeat(ctr,5,0); nn/=np.linalg.norm(nn,axis=1)[:,None]+1e-9; X.append(q);XF.append(qf+o);XN.append(nn[qf]);XC.append(np.tile(np.array(c,np.float32),(len(qf),1))); o+=len(q)
        V=np.concatenate([V]+X); C=fine(fl.reshape(PHYS['s_n'],PHYS['s_m'],3)); SV,SF,SN=loop_mesh(C,None,.0016); SF=outward(SV,SF); XF=np.concatenate(XF); s.nstrap=len(SF); n=len(SF)+len(XF)
        F=np.r_[s.F,XF,SF+len(V)]; return np.r_[V,SV],F,np.r_[N,np.concatenate(XN),SN[SF]],np.r_[s.col,np.concatenate(XC),np.tile(np.array(COL['strap'],np.float32),(len(SF),1))],np.r_[s.txi,np.full(n,-1)],np.r_[s.uv,np.zeros((n,3,2),np.float32)],np.r_[s.refl,np.ones(n)],np.r_[s.texgain,np.ones(n)]

def sample(t, x, y):
    """bilinear texture lookup at points"""
    n=len(x); m=1024; k=-(-n//m); g=lambda u:np.pad(u,(0,k*m-n)).reshape(k,m).astype(np.float32); return cv2.remap(t,g(x),g(y),cv2.INTER_LINEAR).reshape(-1,3)[:n]
def shade(P, V, G, tex, w, h, flip=False):
    """draw projected vertices P -> colour image, coverage"""
    F,N,col,txi,uv,ref,tg=G; T3=P[F]; a2=(T3[:,1,0]-T3[:,0,0])*(T3[:,2,1]-T3[:,0,1])-(T3[:,2,0]-T3[:,0,0])*(T3[:,1,1]-T3[:,0,1]); sel=(a2<0)&(T3[...,0].max(1)>=0)&(T3[...,0].min(1)<w)&(T3[...,1].max(1)>=0)&(T3[...,1].min(1)<h) if not flip else (a2>0); F_=F[sel]; tri,iz,b=Raster(w,h).draw(P,F_); q=tri>=0; T=tri[q]; T=np.nonzero(sel)[0][T]
    B=np.stack([b[q][:,0],b[q][:,1],1-b[q].sum(1)],1); z=P[F[T],2]; B=B/z; B/=B.sum(1)[:,None]; n=np.einsum('nk,nkj->nj',B,N[T]); n/=np.linalg.norm(n,axis=1)[:,None]+1e-9
    L=light(n); c=col[T]*L[:,None]; e=np.einsum('nk,nkj->nj',B,uv[T]); ti=txi[T]
    for k in np.unique(ti):
        if k<0: continue
        i=ti==k; t=tex[k]; a,d=t.shape[:2]; x=sample(t,np.clip(e[i,1]*d-.5,0,d-1),np.clip(e[i,0]*a-.5,0,a-1)); c[i]=x*(tg[T][i]*np.sqrt(L[i]/ref[T][i]))[:,None]
    I=np.zeros((h,w,3),np.float32); I[q]=c; return I,q

def background(cal, look, w0, st0, img):
    """first.png without the box and without the moving part of the arm (smooth wall and table colours are filled in)"""
    I=look.img.astype(np.float32)/255; h,w=I.shape[:2]; V,F,*_=w0.frame(st0); P=cal.project(V); tri,_,_=Raster().draw(P,F); own=np.r_[w0.own,np.full(len(F)-len(w0.F),-1)]; ob=np.where(tri>=0,own[tri],-9)
    isb=np.isin(ob,np.nonzero(w0.isb)[0])|((ob==-1)&(tri>=len(F)-w0.nstrap)); arm=(tri>=0)&~isb; box=cv2.dilate(isb.astype(np.uint8),np.ones((9,9)))>0; box[:, :40]|=box[:, 40:41]; box|=look.strapmask>0
    yy,xx=np.mgrid[:h,:w].astype(np.float32); R=xx*0
    # wall / table border: far edge of the table, measured in columns that show it
    g=cv2.GaussianBlur(cv2.cvtColor(look.img,cv2.COLOR_BGR2GRAY),(0,0),1.2).astype(float); xs=[];ys=[]
    amask=cv2.dilate(arm.astype(np.uint8),np.ones((15,15)))>0
    for x in range(180,w,4):
        c=g[290:390,x]; y=int(np.argmax(c[:-6]-c[6:]))+293
        if not box[y,x] and not amask[y-8:y+9,x].any() and c[max(y-290-6,0)]>95: xs.append(x); ys.append(y)
    xs,ys=np.array(xs,float),np.array(ys,float); e=np.polyfit(xs,ys,4) if len(xs)>12 else np.array([0,0,0,0,325.])
    for _ in range(3):
        r=np.abs(np.polyval(e,xs)-ys); k=r<max(2.,1.5*np.median(r)); e=np.polyfit(xs[k],ys[k],4) if k.sum()>12 else e
    edge=np.polyval(e,np.arange(w)); edge[:180]=np.interp(np.arange(180),[0,180],[edge[180]+8,edge[180]]); table=yy>edge[None]+1
    arm2=cv2.dilate(arm.astype(np.uint8),np.ones((13,13)))>0; base=(xx>403)&(xx<535)&(yy>293)&(yy<364)
    out=I.copy(); wall=~table&~box; feat=(xx>175)&(xx<282)&(yy>55)&(yy<175)      # shelf and plant
    dark=(I.max(-1)<.42); near=cv2.dilate(arm.astype(np.uint8),np.ones((45,45)))>0
    hole=((arm2|(near&(cv2.dilate((np.abs(I-cv2.medianBlur(I,5)).max(-1)>.04).astype(np.uint8),np.ones((5,5)))>0)))|(dark&near))&~table&~base&~box&~feat; hole|=cv2.morphologyEx(hole.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9)))>0; hole&=~table&~base&~box&~feat; hole|=arm2&base&(yy<320)&(xx>495)
    for x0,x1 in((0,411),(411,544),(544,w)):                                  # three pieces of wall, smooth in each
        q=(xx>=x0)&(xx<x1); k=q&wall&~feat&~hole&~amask&(I.min(-1)>.25)&~base&(yy<edge[None]-6); X,Y=(xx-(x0+x1)/2)/200,(yy-160)/160; A=np.stack([X*0+1,X,Y,X*Y,X*X,Y*Y,Y**3],-1)
        if k.sum()<200: continue
        S=A[k][::7]; fill=np.stack([A[q]@np.linalg.solve(S.T@S+1e-3*np.eye(7)*len(S)/100,S.T@I[...,c][k][::7]) for c in range(3)],-1); f=np.zeros_like(I); f[q]=np.clip(fill,.05,.95); u=q&~table&(hole|box|((yy>edge[None]-6)&box)); out[u]=f[u]
    # table: a mirror of the wall. Colour by row from the free part, the reflections of box and arm in first.png are taken out
    fr=table&~box&~amask&~base&(xx>290)&(xx<400)&(yy>edge[None]+3); row=np.array([np.median(I[y][fr[y]],0) if fr[y].sum()>12 else [np.nan]*3 for y in range(h)]); ok=~np.isnan(row[:,0]); wallc=np.median(I[220:300,300:400].reshape(-1,3),0); row0=wallc*.55
    if ok.sum()>5:
        for c in range(3): row[:,c]=np.interp(np.arange(h),np.nonzero(ok)[0],row[ok,c])
        row=cv2.GaussianBlur(row.astype(np.float32),(1,9),0)
    else: row=np.tile(row0,(h,1)).astype(np.float32)
    rr=np.median(I[400:470,605:638].reshape(-1,3),0)/np.median(row[400:470],0); fac=np.ones((w,3),np.float32); fac[411:548]=.20; fac[548:]=np.clip(rr,.2,1); fac=cv2.GaussianBlur(fac.reshape(1,w,3),(25,1),0)
    P=cal.project(np.r_[V,V]*[1,1,-1]); m0,_,_=Raster().draw(P[:len(V)],F); mir=cv2.dilate((m0>=0).astype(np.uint8),np.ones((25,17)))>0; mir|=(xx>398)&(xx<600)
    soft=cv2.GaussianBlur((mir|box|(arm2&~base)).astype(np.float32),(15,15),0)[...,None]; full=row[:,None]*fac; under=table&~base; mix=out*(1-soft)+full*soft; mix[box|mir]=np.broadcast_to(full,mix.shape)[box|mir]; out[under]=mix[under]; s_k=np.clip(row.mean(1)/wallc.mean(),.05,.8)
    out=np.where((hole|box)[...,None],out+np.random.default_rng(0).normal(size=(h,w,1)).astype(np.float32)*.004,out); s=cv2.GaussianBlur(hole.astype(np.float32),(0,0),1.5)[...,None]; out=out*(1-s*0)+0*s
    return np.clip(out,0,1).astype(np.float32),table&~base,s_k.astype(np.float32)

def writer(fn):
    w=imageio_ffmpeg.write_frames(fn,(640,480),fps=10,codec='libx264',quality=None,macro_block_size=8,ffmpeg_log_level='error',output_params=['-crf','17','-preset','veryfast','-pix_fmt','yuv420p','-threads','1']); w.send(None); return w
def put(w, I): w.send(np.ascontiguousarray((np.clip(I,0,1)*255+.5).astype(np.uint8)[...,::-1]))

class Camera:
    """view of the recorded camera"""
    def __init__(s, cal, world, look, st0, img):
        s.cal,s.w,s.look=cal,world,look; s.bg,s.table,s.k=background(cal,look,world,st0,img); p=cal.p['h']-.0655
        B=[bx(-.012,.012,-.034,.031,p-.008,p+.027)]; s.baseV,s.baseF=B[0]                       # foot of the arm, for its mirror image only
    def draw(s, st):
        fr=s.w.frame(st); P=s.cal.project(fr[0]); P2=P.copy(); P2[:,:2]=P[:,:2]*SS+(SS-1)/2; I,q=shade(P2,fr[0],fr[1:],s.w.tex,640*SS,480*SS)
        R,a=shade(s.cal.project(fr[0]*[1,1,-1]),fr[0],fr[1:],s.w.tex,640,480,True); b=s.w.basebody; t,_,_=Raster().draw(s.cal.project((s.baseV@st[1][b].T+st[0][b])*[1,1,-1]),s.baseF); a=a|(t>=0); a=cv2.GaussianBlur(a.astype(np.float32),(13,61),0)[...,None]; R=cv2.GaussianBlur(R,(13,61),0)
        B=np.where(s.table[...,None],s.bg*(1-a)+s.k[:,None,None]*R*.9+a*.012,s.bg); B=cv2.resize(B,None,fx=SS,fy=SS,interpolation=cv2.INTER_LINEAR)
        B[q]=I[q]; return cv2.resize(B,(640,480),interpolation=cv2.INTER_AREA)


class Novel:
    """the same states from the front, higher and further to the side; table, wall and foot of the arm are modelled"""
    def __init__(s, cal, world, look, img):
        s.cal,s.w,s.look=cal,world,look; c=np.array([.30,.40,.30]); a=np.array([.055,-.12,.075]); z=(a-c)/np.linalg.norm(a-c); x=np.cross(z,[0,0,1]); x/=np.linalg.norm(x); y=np.cross(z,x); s.R=np.stack([x,y,z]); s.c=c; s.f=610.
        yy,xx=np.mgrid[:480,:640]; ray=np.stack([(xx-319.5)/s.f,(yy-239.5)/s.f,np.ones((480,640))],-1)@s.R; s.ray=ray/np.linalg.norm(ray,axis=-1,keepdims=True)
        t=np.where(s.ray[...,2]<-1e-4,-c[2]/np.minimum(s.ray[...,2],-1e-4),1e3); H=c+t[...,None]*s.ray
        s.table=(t<50)&(H[...,0]>-.62)&(H[...,1]>-.62)&(H[...,0]<.9)&(H[...,1]<.75); e=s.ray; w=np.stack([.70-.10*(yy/480),.62-.10*(yy/480),.58-.11*(yy/480)],-1)*(.92+.12*(xx/640))[...,None]
        wallx=(c+((-1.0-c[1])/np.minimum(e[...,1],-1e-3))[...,None]*e); w=np.where((wallx[...,0]<-.55)[...,None],w*.86,w); w=np.where((np.abs(wallx[...,0]+.55)<.006)[...,None],w*.8,w)
        tb=np.array([.135,.115,.115])*(1-.35*np.clip(np.linalg.norm(H[...,:2],axis=-1),0,1))[...,None]+.045; s.bg=np.where(s.table[...,None],tb,w).astype(np.float32); s.bg=cv2.GaussianBlur(s.bg,(3,3),0)
    def project(s, X): Y=(X-s.c)@s.R.T; z=Y[:,2]; zz=np.where(z>.02,z,1.); return np.stack([s.f*Y[:,0]/zz+319.5,s.f*Y[:,1]/zz+239.5,z],1)
    def draw(s, st):
        fr=s.w.frame(st); P=s.project(fr[0]*[1,1,-1]); R,_=shade(P,fr[0],fr[1:],s.w.tex,640,480,True); R=cv2.GaussianBlur(R,(7,7),0); B=s.bg+s.table[...,None]*R*.16
        P=s.project(fr[0]); P[:,:2]=P[:,:2]*SS+(SS-1)/2; I,q=shade(P,fr[0],fr[1:],s.w.tex,640*SS,480*SS); B=cv2.resize(B,None,fx=SS,fy=SS,interpolation=cv2.INTER_LINEAR); B[q]=I[q]; return cv2.resize(B,(640,480),interpolation=cv2.INTER_AREA)

def orange_colour(img):
    h=cv2.cvtColor(img,cv2.COLOR_BGR2HSV); o=((h[...,0]<14)|(h[...,0]>174))&(h[...,1]>150)&(h[...,2]>70); return np.median(img[o],0)/255*np.array([.80,1.08,1.18])/.80 if o.sum()>300 else np.array([.11,.26,.72])

def render_videos(cal, m, states, pose, img, mask, ph, out, budget=400.):
    global SS
    import time; t0=time.time(); n=2*len(states); done=0
    look=Look(cal,pose,img,orange_colour(img)); A=Camera(cal,World(cal,m,look,False),look,states[0],img); B=Novel(cal,World(cal,m,look,True),look,img)
    for V,fn in((A,'camera.mp4'),(B,'novel.mp4')):
        w=writer(os.path.join(out,fn)); last=None
        for st in states:
            if last is None or max(np.abs(st[0]-last[0]).max(),np.abs(st[1]-last[1]).max()*.1,np.abs(st[2]-last[2]).max())>2e-5: I=V.draw(st); last=st
            put(w,I); done+=1
            if SS>1 and done>10 and (time.time()-t0)/done*n>budget: SS=1       # slow computer: no supersampling
        w.close()
