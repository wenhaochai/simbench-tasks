"""camera.mp4: the simulated bodies drawn over the static picture of the first frame, with their shadows.
novel.mp4: the same 3D state from another viewpoint, everything drawn."""
import subprocess,ctypes,numpy as np,cv2,imageio_ffmpeg
import scene as S, sim
fp,ip=sim.fp,sim.ip
def writer(path,W=640,H=480):
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','10','-i','-','-an','-c:v','libx264','-preset','veryfast','-threads','1','-crf','17','-pix_fmt','yuv420p',path],stdin=subprocess.PIPE)
def tube(a,b,ra,rb,n=10):
    a,b=np.asarray(a,float),np.asarray(b,float);d=b-a;d/=np.linalg.norm(d)+1e-9;u=np.cross(d,[0,0,1.] if abs(d[2])<.9 else [1.,0,0]);u/=np.linalg.norm(u);v=np.cross(d,u)
    t=np.arange(n)*2*np.pi/n;c=np.cos(t)[:,None]*u+np.sin(t)[:,None]*v;A,B=a+ra*c,b+rb*c
    cap=lambda P,o:np.stack([np.repeat(o[None],n,0),P,np.roll(P,-1,0)],1)
    return np.concatenate([S.band(A,B),cap(A,a),cap(B,b)])
def box(c,h,R=np.eye(3)):
    s=np.array([[x,y,z] for x in(-1,1) for y in(-1,1) for z in(-1,1)])*h@R.T+c
    return s[np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])]
BLACK,DARK,WHITE=(30,28,27),(44,42,40),(196,200,205)
def robot(q,V):
    """arm, gripper, printed holder and scoop; returns triangles and colours"""
    p,R=S.chain(q);h=p[-1];w=lambda x:h+R@np.array(x,float);T=[];C=[]
    def add(t,c): T.append(t);C.append(np.repeat(np.array([c],float),len(t),0))
    add(tube([0,0,S.BOARD],p[1],.05,.05),DARK);add(tube(p[1],p[2],.045,.045),DARK)
    add(tube(p[2],p[3],.032,.030),BLACK);k=p[3]+(p[4]-p[3])*.25+np.array([0,0,.02]);add(tube(p[3],p[4],.032,.026),WHITE);add(tube(p[4],p[5],.03,.028),BLACK)
    add(tube(p[5],w((-.105,0,0)),.027,.026),BLACK);add(box(w((-.105,0,0)),np.array([.022,.045,.022]),R),BLACK)
    for s in(-1,1): add(box(w((-.066,s*.018,0)),np.array([.022,.007,.011]),R),BLACK)
    add(tube(w((-.085,0,.0)),w((-.040,.004,.0)),.014,.014),WHITE);add(tube(w((-.045,.004,.004)),w((-.026,.006,-.036)),.015,.012),WHITE)
    c=np.array((70,70,56.));t=V[S.SCOOP_TRI];T.append(t);C.append(np.array([c*.62,c*.7,c*1.3,c*1.35,c*1.3]))
    # outer face, 2.5 mm below the inner one
    n=np.cross(V[2]-V[1],(V[4]+V[5])/2-V[0]);n/=np.linalg.norm(n);n*=np.sign(n@(V[3]-V[0]));o=V.copy();m=V[[0,1,2,4,5]].mean(0);d=o-m;d-=np.outer(d@n,n);d/=np.linalg.norm(d,axis=1)[:,None]+1e-9
    o+=d*.002;o[3]=V[3]+n*.0035;t=o[S.SCOOP_TRI];T.append(t);C.append(np.array([c*.62,c*.7,c*1.3,c*1.35,c*1.3]))
    # rolled edge of the scoop
    for a,b in((0,1),(0,2),(1,4),(2,5),(4,5)): add(tube(V[a],V[b],.0016,.0016,5),(84,84,70))
    return np.concatenate(T).astype(np.float32),np.concatenate(C).astype(np.float32)
def look(pos,tgt):
    z=np.asarray(tgt,float)-pos;z/=np.linalg.norm(z);x=np.cross(z,[0,0,1.]);x/=np.linalg.norm(x);return np.array([x,np.cross(z,x),z])
B=lambda x0,x1,y0,y1,z:np.array([[[x0,y0,z],[x1,y0,z],[x1,y1,z]],[[x0,y0,z],[x1,y1,z],[x0,y1,z]]],float)
BOARD=B(-.06,.665,-.32,.62,S.BOARD)
def clean_plate(first,V,q):
    """first frame without the scoop: rows are filled across the hole (rails and board run along the rows)"""
    b=sim.buffers();T,_=robot(q,V);T=np.concatenate([T,box(S.chain(q)[0][-1]+[0,0,.06],np.array([.09,.09,.05]))[:0]])
    sim.draw(b,sim.CAMP,S.CAMR,S.CAM[:3],tri=T);m=cv2.dilate((b[1]!=-1).astype(np.uint8),np.ones((9,9)));m[:34,85:165]=1
    out=first.astype(np.float32).copy()
    for y in np.flatnonzero(m.any(1)):
        r=m[y];xs=np.flatnonzero(np.diff(np.r_[0,r,0]));
        for a,e in zip(xs[::2],xs[1::2]):
            l=out[y,max(0,a-6):a].mean(0) if a>2 else None;g=out[y,e:e+6].mean(0) if e<638 else None
            if l is None:l=g
            if g is None:g=l
            t=np.linspace(0,1,e-a)[:,None];out[y,a:e]=l*(1-t)+g*t
    g=cv2.GaussianBlur(out,(3,3),0);out[m>0]=g[m>0]+np.random.default_rng(0).normal(0,1.5,(int((m>0).sum()),3));return np.clip(out,0,255).astype(np.float32),m
def board_texture(plate):
    """top view of the board, taken from the clean first frame where the board is visible"""
    s=500.;x0,y0=-.06,-.32;W,H=int(.725*s),int(.94*s);X,Y=np.meshgrid(x0+(np.arange(W)+.5)/s,y0+(np.arange(H)+.5)/s)
    P=np.stack([X,Y,np.full_like(X,S.BOARD)],-1).reshape(-1,3);c=(P-S.CAM[:3])@S.CAMR.T;x,y=c[:,0]/c[:,2],c[:,1]/c[:,2];k=1+S.CAM[7]*(x*x+y*y)
    u=(S.CXY[0]+S.CAM[6]*x*k).astype(np.float32).reshape(H,W);v=(S.CXY[1]+S.CAM[6]*y*k).astype(np.float32).reshape(H,W)
    b=sim.buffers();sim.draw(b,sim.CAMP,S.CAMR,S.CAM[:3],tri=np.concatenate([S.WALLS,CARD]));occ=cv2.dilate((b[1]!=-1).astype(np.uint8),np.ones((9,9)))
    occ[228:300,245:375]=1;occ[215:300,0:165]=1;occ[70:190,165:190]=1;occ[70:95,290:335]=1  # shadows of the containers: drawn anew
    t=cv2.remap(plate,u,v,cv2.INTER_LINEAR);bad=(cv2.remap(occ,u,v,cv2.INTER_NEAREST,borderValue=1)>0)|(u<1)|(v<45)|(u>638)|(v>478)|(Y<-.13)
    wood=np.median(t[(~bad)&(t[...,2]>120)],0) if (~bad).any() else np.array([110,150,190.])
    n=np.random.default_rng(1).normal(0,1,(H//40+2,W//8+2)).astype(np.float32);n=cv2.resize(n,(W,H),interpolation=cv2.INTER_CUBIC)[...,None]
    t[bad]=(wood*(1+.02*n))[bad];return np.ascontiguousarray(t*1.08,np.float32),np.array([x0,y0,s],np.float32)
CARD=box(np.array([.300,.500,-.010]),np.array([.075,.055,.045]))
def shot(cp,R0,pos,ss,W,H,x,R,colS,tri,colT,mode,smA,smD,smS,L,bg,tex,tp):
    W2,H2=W*ss,H*ss;c2=np.array([cp[0]*ss,(cp[1]+.5)*ss-.5,(cp[2]+.5)*ss-.5,cp[3]],np.float32)
    b=sim.buffers(W2,H2);sim.draw(b,c2,R0,pos,x,R*1.14,tri);cam=np.r_[c2,pos,R0.ravel()].astype(np.float32);out=np.empty((H2,W2,3),np.float32)
    colT=np.ascontiguousarray(colT,np.float32);mode=np.ascontiguousarray(mode,np.int32);sky=np.array([70,66,62],np.float32)
    sim.RL.shade(W2,H2,fp(cam),fp(b[0]),ip(b[1]),fp(b[2]),fp(colS),fp(colT),ip(mode),SM,fp(L),fp(smA),fp(smD),fp(smS),fp(bg) if bg is not None else None,tex.shape[1],tex.shape[0],fp(tex),fp(tp),ctypes.c_float(.52),ctypes.c_float(.55),fp(sky),fp(out))
    return np.clip(cv2.resize(out,(W,H),interpolation=cv2.INTER_AREA),0,255).astype(np.uint8)
SM=1100
def render(OUT,first,X,R,V,Q,only=None):
    rng=np.random.default_rng(0);n=len(R)
    # pea colours from the first picture
    b=sim.buffers();sim.draw(b,sim.CAMP,S.CAMR,S.CAM[:3],X[0],R,np.concatenate([V[0][S.SCOOP_TRI],S.WALLS]));pk=first[(b[1]>=0)].reshape(-1,3).astype(float);br=pk.sum(1)
    pk=pk[(br>np.percentile(br,60))&(br<np.percentile(br,98))] if len(pk)>500 else np.array([[95,150,195.]])
    colS=(np.median(pk,0)*.55+pk[rng.integers(0,len(pk),n)]*.45)*1.22;colS=np.minimum(colS*[.87,1.0,1.03],250);colS=np.ascontiguousarray(colS,np.float32)
    plate,_=clean_plate(first,V[0],Q[0]);bg=np.ascontiguousarray(cv2.resize(plate,(1280,960),interpolation=cv2.INTER_LINEAR),np.float32);tex,tp=board_texture(plate)
    def mats(M,ci,co,cr,mode):
        T=[];C=[];D=[]
        for k,c,m in(('inner',ci,mode[0]),('floor',ci,mode[0]),('outer',co,mode[1]),('rim',cr,mode[1])): T.append(M[k]);C.append(np.repeat([c],len(M[k]),0));D+=[m]*len(M[k])
        return np.concatenate(T),np.concatenate(C),np.array(D)
    w=(200,214,224);r=(42,34,205)
    def static(cam):
        a=mats(S.MBIN,(203,218,230) if cam else w,w,(225,232,238),(0,1) if cam else (0,0));t=mats(S.MTRAY,r,r,(50,42,220),(1,1) if cam else (0,0))
        g=(B(.115,.665,-.32,.62,S.BOARD) if cam else BOARD,np.repeat([[120,160,200]],2,0),np.array([1 if cam else 2]*2));cd=(CARD,np.repeat([[88,122,150]],12,0),np.array([1 if cam else 0]*12))
        return [np.concatenate(z) for z in zip(a,t,g,cd)]
    Sc,Sn=static(True),static(False);casters=np.concatenate([S.WALLS,CARD])
    Lp=S.LIGHT;LR=look(Lp,[.35,.10,.0]);Lf=np.linalg.norm(Lp-[.35,.1,0])/.80*SM;L=np.r_[Lf,SM/2,Lp,LR.ravel()].astype(np.float32);lcp=np.array([Lf,SM/2,SM/2,0],np.float32)
    np_=np.array([.80,-.36,.50]);nR=look(np_,[.30,.07,.02]);ncp=np.array([540,320,240,0],np.float32)
    if only is None: wc,wn=writer(f'{OUT}/camera.mp4'),writer(f'{OUT}/novel.mp4')
    smS=sim.buffers(SM,SM);sim.draw(smS,lcp,LR,Lp,tri=casters)
    res=[]
    for i in(range(len(X)) if only is None else only):
        rt,rc=robot(Q[i],V[i]);x=X[i]
        smD=sim.buffers(SM,SM);sim.draw(smD,lcp,LR,Lp,tri=rt[80:]);smA=(smD[0].copy(),smD[1],smD[2]);sim.draw(smA,lcp,LR,Lp,x,R,casters)
        im=[]
        for cam,(T,C,M) in((1,Sc),(0,Sn)):
            k=80 if cam else 0;tri=np.concatenate([rt[k:],T]);col=np.concatenate([rc[k:],C]);mode=np.r_[np.zeros(len(rt)-k,int),M] # the foot of the arm is in the picture already
            im.append(shot(sim.CAMP if cam else ncp,S.CAMR if cam else nR,S.CAM[:3] if cam else np_,2,640,480,x,R,colS,tri,col,mode,smA[0],smD[0],smS[0],L,bg if cam else None,tex,tp))
        if only is None: wc.stdin.write(im[0].tobytes());wn.stdin.write(im[1].tobytes())
        else: res.append(im)
    if only is None:
        for w_ in(wc,wn): w_.stdin.close();w_.wait()
    return res
