"""camera.mp4 and novel.mp4: everything is drawn from the simulated poses; the still background comes from first.png."""
import numpy as np,cv2,imageio_ffmpeg
from scene import *
from render import *
LDIR=np.array([.30,.05,-1.])*[-1,1,1]          # light travels down and towards the robot
# table-top map: 1 px = 1 mm, x 0.25..1.05, y -.55..+.55
MX0,MY0,MW,MH=.20,-.60,900,1200
def tmap(P): return np.stack([(P[...,1]-MY0)*1000,(P[...,0]-MX0)*1000],-1)
def nblur(a,m,k): 
    w=cv2.blur(m,k,borderType=cv2.BORDER_REFLECT)+1e-6; return cv2.blur(a*m[...,None],k,borderType=cv2.BORDER_REFLECT)/w[...,None],w
def weave(img,known,L=241):
    """fill unknown cloth: a plaid is (stripe across) + (stripe along) - mean, in coordinates along its own stripes"""
    H,W=known.shape; a=img.astype(np.float32); m=known.astype(np.float32); sm=(cv2.resize(a.mean(2),(W//3,H//3),interpolation=cv2.INTER_AREA),cv2.resize(m,(W//3,H//3),interpolation=cv2.INTER_AREA))
    yy,xx=np.mgrid[0:H//3,0:W//3]; ok=sm[1]>.99; best=[]
    for ax in (0,1):   # direction of the stripes that run along columns (0) / rows (1)
        sc_=[]
        for sl in np.linspace(-.13,.13,53):
            k=(xx+sl*yy if ax==0 else yy+sl*xx)[ok]; k=np.round(k-k.min()).astype(int); v=sm[0][ok]; n=np.bincount(k); mu=np.bincount(k,v)/np.maximum(n,1); hp=mu-cv2.blur(mu.astype(np.float32)[None],(41,1))[0]; g=n>12; sc_.append((n[g]*hp[g]**2).sum()/n[g].sum())
        best.append(np.linspace(-.13,.13,53)[int(np.argmax(sc_))])
    A=np.array([[1,best[0]],[best[1],1]]); c=np.array([W/2,H/2]); Mf=np.c_[A,c-A@c]  # forward: picture -> plaid coordinates
    a2=cv2.warpAffine(a,Mf,(W,H)); m2=(cv2.warpAffine(m,Mf,(W,H))>.98).astype(np.float32)
    r,wr=nblur(a2,m2,(L,1)); q,wc=nblur(a2,m2,(1,L)); g,_=nblur(a2,m2,(L,L)); wr=np.clip(wr*12,0,1)[...,None]; wc=np.clip(wc*12,0,1)[...,None]
    return np.clip(cv2.warpAffine(g+(r-g)*wr+(q-g)*wc,Mf,(W,H),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR),0,255)
def table_uv():
    """image -> table lookup grids"""
    y,x=np.meshgrid(MY0+np.arange(MH)/1000,MX0+np.arange(MW)/1000); return np.stack([x,y,np.full_like(x,ZT)],-1)
def seg_mask(c,L_):
    b=buffers(c); draw(c,b,L_); return b['id']>=0
def plate(img,o):
    """clean background: remove racket, ball, hands and their shadows from the first frame"""
    c=camera(); K=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n)); u8=lambda m:m.astype(np.uint8)
    rk=u8(seg_mask(c,rack_prims(o['racket'][0]))); hands=cv2.dilate(u8(seg_mask(c,hand_prims('left',o['left'][0],True)+hand_prims('right',o['right'][0],True))),K(31))
    # white hand pixels at the borders next to the modelled hands
    big=cv2.dilate(hands,K(61)); hands|=cv2.dilate(big&u8((img.min(2)>105)&((np.arange(640)<30)|(np.arange(640)>585))[None]),K(9))
    ball=u8(seg_mask(c,[('s',o['ball'][0][0],RB*1.10,0)])); ball|=np.roll(ball,18,0)|np.roll(ball,9,0); ball|=np.roll(ball,-10,1)
    ring=cv2.dilate(rk,K(9)); ring|=np.roll(ring,9,0); cnt=cv2.findContours(u8(seg_mask(c,rack_prims(o['racket'][0])[:48])),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]; disc=np.zeros((480,640),np.uint8); cv2.drawContours(disc,cnt,-1,1,-1)
    mesh=disc&(1-ring); ring_=ring
    # work in table space, where the plaid lines are straight
    G=table_uv(); uv,_=project(G); mp=uv.reshape(MW,MH,2).astype(np.float32); W=lambda a,f=cv2.INTER_LINEAR:cv2.remap(a,mp[...,0],mp[...,1],f,borderValue=0)
    T=W(img); inside=W(np.ones((480,640),np.uint8),cv2.INTER_NEAREST); cloth=(cv2.boxFilter(T,-1,(5,5)).min(2)>62)&(G[...,0]<ray(320,34,ZT)[0])
    bad=W(ring|ball|mesh|hands|props_mask(),cv2.INTER_NEAREST); F=weave(T,(inside>0)&(bad==0)&cloth)
    out=img.astype(np.float32).copy(); D=c['D']; t=(ZT-c['C'][2])/D[...,2]; q=tmap(c['C']+t[...,None]*D).astype(np.float32); fill=cv2.remap(F,q[...,0],q[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    dark=cv2.inpaint(img,cv2.dilate(hands|ring|ball,K(3)),5,cv2.INPAINT_TELEA).astype(np.float32); edge=cv2.GaussianBlur((img.min(2)<50).astype(np.float32),(0,0),6)[...,None]
    bl=cv2.GaussianBlur(img,(0,0),4).astype(np.float32); mm=mesh>0
    if mm.any():
        for k in range(3): a,b=bl[...,k][mm],fill[...,k][mm]; bl[...,k]=(bl[...,k]-a.mean())*1.7+b.mean()
    soft=lambda m,s=1.5:cv2.GaussianBlur(m.astype(np.float32),(0,0),s)[...,None]
    leftdark=np.clip((90-cv2.GaussianBlur(dark,(0,0),3).mean(2))/40,0,1)[...,None]*((np.arange(640)<140)|(np.arange(640)>570))[None,:,None]; fill2=fill*(1-leftdark)+dark*leftdark
    out=out*(1-soft(mesh))+(.55*bl+.45*fill)*soft(mesh); w=soft(cv2.dilate(ring|ball,K(5))); out=out*(1-w)+fill2*w; w=soft(hands,3); out=out*(1-w)+dark*w
    # full table texture for the other view
    Tn=np.where((bad|(1-inside)|(1-cloth.astype(np.uint8)))[...,None]>0,weave(T,(inside>0)&(bad==0)&cloth,401),T).astype(np.float32); near=(cv2.blur(inside.astype(np.float32),(3,3))<1)
    return np.clip(out,0,255),Tn
# ---------------------------------------------------------------- still objects (seen in every first frame): foot point in the picture, shape
PROPS=[('cake',148,98,(60,120,205),(40,190,235)),('box',212,82,(45,45,170),None),('disc',293,97,(110,160,205),(.016,.010)),('disc',354,88,(95,140,85),(.019,.036)),('tri',411,84,(170,110,30),(.021,.010,.3)),('cake',497,86,(40,110,205),(40,40,190)),
('disc',538,412,(35,30,185),(.021,.034)),('tri',478,452,(70,120,40),(.028,.012,.15)),('tri',72,420,(40,190,225),(.028,.012,.5)),('box',134,468,(40,40,190),None),('disc',192,472,(35,40,60),(.021,.010)),('disc',238,470,(60,190,170),(.021,.010))]
def props_mask():
    m=np.zeros((480,640),np.uint8)
    for (k,u,v,_,s) in PROPS: r=dict(cake=52,box=40,disc=30,tri=46)[k]; cv2.ellipse(m,(u,v-(28 if k=='cake' else 8 if k!='disc' or s[1]<.02 else 22)),(r,r+(12 if k=='cake' else 4)),0,0,360,1,-1)
    return m
def poly(c,b,N,d,i,cen,rad,smooth=None):
    sl=bbox(c,cen[None],rad)
    if sl is None: return
    D=c['D'][sl]; o=c['C']; den=D@N.T; num=d-N@o; den=np.where(np.abs(den)<1e-9,1e-9,den); t=num/den; lo=np.where(den<0,t,-np.inf); hi=np.where(den>0,t,np.inf); j=lo.argmax(-1); tn=lo.max(-1); hit=tn<hi.min(-1)
    put(b,sl,tn,hit,lambda m:N[j[m]],i)
def prism(c,b,foot,ang,rads,h,i):
    a=np.asarray(ang); N=np.r_[np.c_[np.cos(a),np.sin(a),0*a],[[0,0,1],[0,0,-1]]]; d=np.r_[N[:-2]@foot+rads,foot[2]+h,-foot[2]]; poly(c,b,N,d,i,foot+[0,0,h/2],2.1*np.max(rads)+h/2)
def draw_props(c,b,cols):
    for (k,u,v,col,s) in PROPS:
        f=ray(u,v,ZT); i=len(cols)
        if k=='disc': cols.append(col); prism(c,b,f,np.arange(28)*2*np.pi/28,s[0],s[1],i)
        if k=='tri': cols.append(col); prism(c,b,f,s[2]+np.arange(3)*2*np.pi/3,s[0]*.62,s[1],i)
        if k=='box': cols.append(col); prism(c,b,f,.45+np.arange(4)*np.pi/2,np.array([.012,.027,.012,.027]) if u==212 else np.array([.012,.024,.012,.024]),.024 if u==212 else .012,i)
        if k=='cake':
            cols+= [col,(225,235,240),s]; prism(c,b,f,np.arange(28)*2*np.pi/28,.026,.034,i); sphere(c,b,f+[0,0,.038],.026,i+1); 
            for dx,dy in ((.008,.01),(-.008,.006),(0,-.01)): sphere(c,b,f+[dx,dy,.062],.011,i+2)
# ---------------------------------------------------------------- shading
def shadow_map(L_):
    lay=[np.zeros((MW//2,MH//2),np.uint8) for _ in range(3)]
    for q in L_:
        if q[0]=='b': 
            p,M,h=q[1:4]; cs=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*h@M.T+p; H=p[2]-ZT; s=cs+LDIR*(cs[:,2:]-ZT); g=(tmap(s)/2).astype(np.int32); cv2.fillConvexPoly(lay[int(np.clip(H/.05,0,2))],cv2.convexHull(g),255); continue
        A,B,r=(q[1],q[1],q[2]) if q[0]=='s' else q[1:4]; H=(A[2]+B[2])/2-ZT; 
        if H>.6: continue
        g=(tmap(np.stack([A+LDIR*(A[2]-ZT),B+LDIR*(B[2]-ZT)]))/2); g=np.clip(g,-2000,3000).astype(np.int32); cv2.line(lay[int(np.clip(H/.05,0,2))],tuple(map(int,g[0])),tuple(map(int,g[1])),255,max(1,int(r*1000)))
    o=np.ones((MW//2,MH//2),np.float32)
    for l,s,k in zip(lay,(2.5,7,14),(.55,.42,.32)): o*=1-k*cv2.GaussianBlur(l,(0,0),s).astype(np.float32)/255
    return o
def shade(c,b,o,i,img,cols):
    """colour the hit pixels. white fingers with a dark inner side, light blue frame with rivets, dark blue grip"""
    ids,n=b['id'],b['n']; m=ids>=0; v=-c['D']/np.linalg.norm(c['D'],axis=-1,keepdims=True); l=np.array([.30,-.1,.95]); l/=np.linalg.norm(l)
    dif=np.clip(n@l,0,1); hv=v+l; hv/=np.linalg.norm(hv,axis=-1,keepdims=True); sp=np.clip((n*hv).sum(-1),0,1)**40
    X=c['C']+np.where(m,b['z'],0)[...,None]*c['D']; A=np.zeros(ids.shape+(3,),np.float32); A[m]=np.asarray(cols,np.float32)[ids[m]]; ks=np.full(ids.shape,.10,np.float32)
    p,M=o['racket'][i]; q=(X-p)@M; r=ids==1; a=np.arctan2(q[...,1],q[...,0]); 
    da=(a/(2*np.pi/12)+.5)%1-.5; d2=(da*(2*np.pi/12)*RING)**2+(np.hypot(q[...,0],q[...,1])-RING-.001)**2; A[r&(q[...,2]>0)&(d2<.0021**2)]=(95,70,50)
    g=ids==3; A[g]*=(.88+.12*np.cos(2*np.pi*q[...,0][g]/.006))[...,None]
    for s in ('left','right'):
        W=o[s][i][0][1]; z,Mh,pt,ax=hand_def(s); pc=o[s][i][0][0]
        w=W@Mh[:,0]; near=((X-pc)**2).sum(-1)<.32**2; f=near&((ids==5)|(ids==6)); inner=(n@w)>(.15 if s else 0); A[f&inner]=(38,38,40)
    ks[(ids==5)|(ids==1)|(ids==2)]=.22; ks[ids==0]=.05
    amb=.50+.16*n[...,2]; C=A*(amb+.58*dif)[...,None]+255*(ks*sp)[...,None]; img[m]=np.clip(C,0,255)[m]
def strings(c,b,o,i,img,col=(222,226,228)):
    p,M=o['racket'][i]; D=c['D']; nz=M[:,2]; den=D@nz; t=((p-c['C'])@nz)/np.where(np.abs(den)<1e-6,1e-6,den); X=c['C']+t[...,None]*D-p; q=X@M; r=np.hypot(q[...,0],q[...,1]); m=(r<RING-.003)&(t>0)&(t<b['z'])
    k=2*np.pi/.0041; x,y=q[...,0],q[...,1]; v=np.cos(k*x)+np.cos(k*(.5*x+.866*y))+np.cos(k*(.5*x-.866*y)); a=np.clip((.25-v)*1.2,0,1)*.78*m
    bc=o['ball'][i][0]; h=(bc-p)@nz; w=X-(bc-p); foot=w-(w@nz)[...,None]*nz; occ=1-.55*np.exp(-(foot**2).sum(-1)/(2*.013**2))*np.clip(1-(h-RB)/.06,0,1)
    img[:]=img*(1-a[...,None])+np.asarray(col)*occ[...,None]*a[...,None]
    img*=(1-m*(1-occ)*.6)[...,None]
COLS=[(25,205,240),(212,186,158),(206,176,146),(150,98,28),(200,170,140),(226,226,224),(218,218,216),(44,42,42),(205,205,204)]
def sample_cols(img,o):
    c=camera(); b=buffers(c); draw(c,b,prims(o,0)); cols=[list(x) for x in COLS]
    for i in (0,1):
        m=cv2.erode((b['id']==i).astype(np.uint8),np.ones((5,5)))>0
        if m.sum()>200: cols[i]=(np.percentile(img[m],70,axis=0)/ .98).clip(0,250).tolist()
    cols[2]=(np.array(cols[1])*.97).tolist(); return cols
def frame(c,o,i,bg_fn,cols,extra=False):
    L_=prims(o,i,True); sm=shadow_map(L_); b=buffers(c); draw(c,b,L_); cc=[tuple(x) for x in cols]; ex=cc
    if extra: draw_props(c,b,ex)
    img=bg_fn(sm).copy(); shade(c,b,o,i,img,ex); strings(c,b,o,i,img); s=c['ss']; f=img.astype(np.float32)
    f=cv2.resize(f,(c['W'],c['H']),interpolation=cv2.INTER_AREA) if s>1 else f; return f
def writer(path,fps=10): w=imageio_ffmpeg.write_frames(path,(640,480),fps=fps,codec='libx264',quality=8,macro_block_size=16); w.send(None); return w
def camera_video(path,o,img,frames=None):
    P0,T=plate(img,o); c=camera(ss=2); D=c['D']; t=(ZT-c['C'][2])/D[...,2]; q=(tmap(c['C']+t[...,None]*D)/2).astype(np.float32); big=cv2.resize(P0,(1280,960),interpolation=cv2.INTER_CUBIC); cols=sample_cols(img,o)
    tab=np.clip((cv2.GaussianBlur(big,(0,0),6).mean(2)-40)/40,0,1)
    bg=lambda sm:big*(1-tab*(1-cv2.remap(sm,q[...,0],q[...,1],cv2.INTER_LINEAR,borderValue=1.)))[...,None]
    out=[]; rng=np.random.default_rng(0)
    for i in (range(len(o['ball'])) if frames is None else frames):
        f=cv2.GaussianBlur(frame(c,o,i,bg,cols),(0,0),.7)+rng.normal(size=(480,640,1))*1.5; out.append(np.clip(f,0,255).astype(np.uint8))
    if path is None: return out,P0
    w=writer(path); [w.send(np.ascontiguousarray(f[...,::-1])) for f in out]; w.close()
def novel_cam():
    C=np.array([1.12,-.62,1.46]); at=np.array([.60,.03,1.00]); z=at-C; z/=np.linalg.norm(z); x=np.cross(z,[0,0,1]); x/=np.linalg.norm(x); y=np.cross(z,x); return (900.,R.from_matrix(np.stack([x,y,z])),C)
def novel_video(path,o,img,frames=None):
    P0,T=plate(img,o); c=camera(novel_cam(),ss=2); D=c['D']; t=(ZT-c['C'][2])/np.minimum(D[...,2],-1e-6); X=c['C']+t[...,None]*D; q=tmap(X).astype(np.float32); cols=sample_cols(img,o)
    # cloth outline from the two table edges in the first frame
    a,b2=ray(100,60,ZT),ray(20,470,ZT); e,f_=ray(548,30,ZT),ray(636,300,ZT); x=X[...,0]; yl=a[1]+(b2[1]-a[1])*(x-a[0])/(b2[0]-a[0]); yr=e[1]+(f_[1]-e[1])*(x-e[0])/(f_[0]-e[0]); xf=ray(320,22,ZT)[0]
    on=(D[...,2]<0)&(X[...,1]<yl+.01)&(X[...,1]>yr-.01)&(x<xf)&(x>MX0+.12); tex=cv2.remap(np.clip(T,0,255),q[...,0],q[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT); g=np.linspace(70,28,D.shape[0])[:,None,None]*np.array([1.,1.02,1.05]); base=np.where(on[...,None],tex,np.broadcast_to(g,tex.shape)).astype(np.float32); on=on.astype(np.float32); on_=cv2.GaussianBlur(on,(0,0),1)
    bg=lambda sm:base*(1-on_*(1-cv2.remap(sm,q[...,0]/2,q[...,1]/2,cv2.INTER_LINEAR,borderValue=1.)))[...,None]
    out=[np.clip(frame(c,o,i,bg,cols,True),0,255).astype(np.uint8) for i in (range(len(o['ball'])) if frames is None else frames)]
    if path is None: return out
    w=writer(path); [w.send(np.ascontiguousarray(f[...,::-1])) for f in out]; w.close()
