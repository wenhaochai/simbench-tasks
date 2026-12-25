"""camera.mp4 and novel.mp4: the simulated bodies drawn over a background that is made from the first frame of the run."""
import numpy as np, cv2, imageio_ffmpeg
from model import arm_fk_all, hand_prims, Robot
from render import Cam, cast, bbox, SG, W, HH
BLACK,WHITE,ARM,GREY,DARK,PLATE=(38,34,33),(236,242,242),(300,298,294),(186,182,180),(52,50,49),(92,90,88)
SHADES=((30,27,26),(62,56,54),(40,36,35),(52,47,45))   # motor blocks
RINGS=((2,.045,.075,.0475),(3,-.160,-.132,.0505),(5,-.217,-.193,.0475),(7,-.070,-.004,.0395))   # silver rings: link, from, to (along its joint axis), radius
def arm_prims(P,q):
    """links of the arm as capsules around fitted centre lines"""
    from model import arm_fk
    F=arm_fk(q);out=[];S=P['arm_shape']
    for (l,pts) in S:
        A,p=F[l];X=np.array(pts)[:,:3]@A.T+p;r=np.array(pts)[:,3]
        for a in range(len(X)-1):
            out.append((('cone',X[a],X[a+1],float(r[a]),float(r[a+1])),GREY if l==0 else ARM))
    for l,z0,z1,r in RINGS:A,p=F[l];out.append((('cyl',p+A[:,2]*z0,p+A[:,2]*z1,r),GREY))
    out.append((('box',np.array([-.005,0,P['zt']+.005]),np.eye(3),np.array([.075,.07,.005])),PLATE));return out
def hand_all(P,m,x,X,A,p):
    out=[]
    for k,q in enumerate(hand_prims(m,x,X)):
        if k==0: q=('box',q[1],q[2],q[3]*np.array([1.05,1.0,1.0]));out.append((q,DARK))
        else: out.append((q,WHITE if q[0]=='cap' else SHADES[k%4]))
    b=[i for i in range(m.nbody) if m.body(i).name=='palm'][0];c=x[b]+X[b]@np.array([-.055,-.03,.02]);n=p-c;h=np.linalg.norm(n)/2   # bracket between flange and palm
    out.append((('box',(p+c)/2,A,np.array([.04,.045,max(h*.8,.008)])),BLACK))
    t=[i for i in range(m.nbody) if m.body(i).name=='t0'][0];out.append((('cap',x[b]+X[b]@np.array([-.06,.015,0]),x[t],.011),BLACK));return out
LIGHT=np.array([.35,.25,.9]);LIGHT/=np.linalg.norm(LIGHT)
PANEL=([[275,201],[314,206],[314,227],[273,221]],[[290,223],[295,223],[299,273],[294,273]])   # grey panel on a stand behind the arm (pixels of the fixed camera)
def clean_plate(img,cam,prims,box_pr,P):
    """first frame without robot and box: the curtain is continued downwards from above the arm, the table is filled smoothly, panel and tape are redrawn"""
    K=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n));I,_,_,_=cast(cam,prims);rob=cv2.dilate((I>=0).astype(np.uint8),K(23))>0
    ys=np.arange(HH)[:,None]*np.ones((1,W));ed=table_edge(cam,P);back=ys<ed[None,:]-1;near=cv2.dilate(rob.astype(np.uint8),K(61))>0;hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    pan=np.zeros((HH,W),np.uint8);[cv2.fillPoly(pan,[np.array(q,np.int32)],1) for q in PANEL];pan=pan>0
    lit=cv2.dilate(((hsv[...,2]>105)&(hsv[...,1]<95)&near&(ys>66)).astype(np.uint8),K(7))>0;m1=(rob|lit|(cv2.dilate(pan.astype(np.uint8),K(7))>0))&back;f=img.astype(np.float32)
    free=~m1&back;col=np.arange(W);x0,x1=max(np.where(m1.any(0))[0].min()-60,5),min(np.where(m1.any(0))[0].max()+60,W-5);side=free[:,x0:x1]&~(hsv[:,x0:x1,2]>150)
    prof=np.array([f[y,x0:x1][side[y]].mean() if side[y].sum()>8 else np.nan for y in range(HH)]);g=np.isfinite(prof);prof=np.interp(np.arange(HH),np.where(g)[0],prof[g]);prof=cv2.GaussianBlur(prof[:,None].astype(np.float32),(1,41),0)[:,0]
    top=np.where(m1.any(0),m1.argmax(0),60).clip(24,66);T=np.stack([f[max(t-22,0):t-2,x].mean(0) for x,t in zip(col,top)]);T=cv2.GaussianBlur(T[None],(5,1),0)[0];cur=T[None]*np.clip(prof[:,None]/np.array([prof[max(t-22,0):t-2].mean() for t in top])[None],0,1.2)[...,None]
    a=cv2.GaussianBlur(m1.astype(np.float32),(9,9),0)[...,None]*back[...,None];a=np.maximum(a,m1[...,None]);out=f*(1-a)+cur*a
    pa=cv2.GaussianBlur((pan&m1).astype(np.float32),(3,3),0)[...,None];out=out*(1-pa)+pa*np.array([98,97,95.])
    I,_,_,_=cast(cam,[box_pr]);bm=cv2.dilate((I>=0).astype(np.uint8),K(33))>0;blue=(hsv[...,1]>70)&(hsv[...,0]>95)&(hsv[...,0]<125);zone=cv2.dilate(bm.astype(np.uint8),K(91))>0;brown=(hsv[...,0]<30)&(hsv[...,1]>60)&zone
    m2=((rob&~back)|bm|(cv2.dilate(((blue|brown)&zone).astype(np.uint8),K(7))>0))&~back
    s=8;w=cv2.resize((~m2&~back).astype(np.float32),(W//s,HH//s),interpolation=cv2.INTER_AREA);z=cv2.resize(f*(~m2&~back)[...,None],(W//s,HH//s),interpolation=cv2.INTER_AREA);A,B=z.copy(),w.copy();fill=np.zeros_like(z);ok=np.zeros_like(w)
    for r in(1.5,3,6,12,24,48):   # hole filling: every pixel takes the finest smoothing that has data
        b=cv2.GaussianBlur(w,(0,0),r);c=cv2.GaussianBlur(z,(0,0),r)/np.maximum(b,1e-6)[...,None];k=(1-ok)*np.clip(b*6-.3,0,1);fill+=k[...,None]*c;ok+=k
    fill=cv2.resize(cv2.GaussianBlur(fill/np.maximum(ok,1e-3)[...,None],(0,0),1.),(W,HH),interpolation=cv2.INTER_CUBIC)
    a=cv2.GaussianBlur(m2.astype(np.float32),(11,11),0);a=np.maximum(a,m2)[...,None]*(~back)[...,None];out=out*(1-a)+fill*a
    lay=np.zeros((HH,W),np.uint8)   # tape: stripes lying on the table (fixed to the scene)
    for a,b in P['tape']:
        q=np.array(a+b,float).reshape(-1,2);d=q[1]-q[0];d/=np.linalg.norm(d);n=np.array([-d[1],d[0]])*P['tape_w']/2;c=np.array([q[0]+n,q[1]+n,q[1]-n,q[0]-n]);uv=cam.proj(np.c_[c,np.full(4,P['zt'])])[0];cv2.fillConvexPoly(lay,np.round(uv*16).astype(np.int32),255,cv2.LINE_AA,4)
    a=(lay/255.)[...,None];return np.clip(out*(1-a)+a*np.array(P['tape_bgr'],float),0,255).astype(np.uint8)
def table_edge(cam,P):
    """image row of the far edge of the table for every column"""
    (x0,y0),(x1,y1)=P['table_edge'];return np.interp(np.arange(W),[x0,x1],[y0,y1])
def box_textures(img,cam,pr,dims):
    """textures of the three faces seen in the first frame; the others get plain cardboard with flap lines"""
    _,p,A,h=pr;T={};res=400;mean=None
    for ax in range(3):
        for s in(-1,1):
            n=A[:,ax]*s;c=p+n*h[ax]
            if n@(cam.e-c)>.02:
                a,b=[k for k in range(3) if k!=ax];g=np.array([[-1,-1],[1,-1],[1,1],[-1,1]],float);X=c+g[:,:1]*h[a]*A[:,a]+g[:,1:]*h[b]*A[:,b];uv=cam.proj(X)[0].astype(np.float32);wd,ht=int(2*h[a]*res*4),int(2*h[b]*res*4)
                M=cv2.getPerspectiveTransform(uv,np.array([[0,0],[wd,0],[wd,ht],[0,ht]],np.float32));T[ax,s]=cv2.warpPerspective(img,M,(wd,ht),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    top=T.get((2,1));mean=np.median((top if top is not None else img).reshape(-1,3),0)
    for ax in range(3):
        for s in(-1,1):
            if (ax,s) not in T:
                a,b=[k for k in range(3) if k!=ax];wd,ht=int(2*h[a]*1600),int(2*h[b]*1600);t=np.full((ht,wd,3),mean,np.uint8)
                if ax==2: [cv2.line(t,q,r,tuple(float(v)*.62 for v in mean),3) for q,r in(((0,ht//4),(wd//4,ht//2)),((wd//4,ht//2),(3*wd//4,ht//2)),((3*wd//4,ht//2),(wd,ht//4)))]
                T[ax,s]=t
            else:
                g=T[ax,s].astype(float);T[ax,s]=np.clip(g*(mean/np.maximum(np.median(g.reshape(-1,3),0),1)),0,255).astype(np.uint8)
    return T
def draw(cam,bg,Z0,prims,box,tex,dims,P,shadow=True):
    """bodies over the background; Z0: depth of the background's table for the shadow"""
    allp=[q for q,_ in prims]+[box];col=np.array([c for _,c in prims]+[(0,0,0)],float);im=bg.astype(np.float32).copy()
    if shadow:
        zt=P['zt'];L=np.zeros((HH//4,W//4),np.float32)
        for q,w in [(box,1.)]+[(q,.5) for q,_ in prims]:
            X=q[1]+(SG*q[3])@q[2].T if q[0]=='box' else np.concatenate([q[1]+SG*q[3]*.7,q[2]+SG*q[3]*.7])
            hgt=max(X[:,2].min()-zt,0)
            if hgt>.35:continue
            Y=X-LIGHT*((X[:,2]-zt)/LIGHT[2])[:,None];Y[:,2]=zt;uv,z=cam.proj(Y)
            if z.min()<.1:continue
            m=np.zeros((HH//4,W//4),np.float32);cv2.fillConvexPoly(m,cv2.convexHull(np.round(np.clip(uv,-2000,3000)/4).astype(np.int32)),1.);m=cv2.GaussianBlur(m,(0,0),(3+90*hgt)/4);L=np.maximum(L,m*w*.34*np.exp(-hgt*4))
        L=cv2.resize(L,(W,HH),interpolation=cv2.INTER_LINEAR);im*=(1-(L*Z0))[...,None]
    I,Z,N,Lp=cast(cam,allp);k=len(allp)-1;fg=I>=0;sh=.66+.36*np.clip(N@LIGHT,-.35,1);C=np.zeros(im.shape,np.float32);h=fg&(I<k);C[h]=col[I[h]]*sh[h][:,None]
    b=I==k
    if b.any():
        l=Lp[b]/box[3];ax=np.abs(l).argmax(1);s=np.sign(l[np.arange(len(l)),ax]).astype(int);out=np.zeros((len(l),3))
        for a in range(3):
            for g in(-1,1):
                w=(ax==a)&(s==g)
                if not w.any():continue
                t=tex[a,g];c=[q for q in range(3) if q!=a];u=np.clip((l[w][:,c[0]]+1)/2*(t.shape[1]-1),0,t.shape[1]-1).astype(int);v=np.clip((l[w][:,c[1]]+1)/2*(t.shape[0]-1),0,t.shape[0]-1).astype(int);out[w]=t[v,u]*(.80+.26*np.clip(box[2][:,a]@LIGHT*g,-.6,1))
        C[b]=out
    a=cv2.GaussianBlur(fg.astype(np.float32),(3,3),0)[...,None];Cb=cv2.GaussianBlur(C,(3,3),0)/np.maximum(a,1e-3);C=np.where(fg[...,None],C,Cb);return np.clip(im*(1-a)+C*a,0,255).astype(np.uint8)
def novel_background(cam0,plate,cam,P):
    """the plate seen from another place: the table planes and curtains around them carry the pixels of the plate"""
    D=cam.rays(0,W,0,HH);im=np.full((HH,W,3),20,np.uint8);tab=np.zeros((HH,W),np.float32);far=P['curtain_x'];side=-1.7;X=lambda t:cam.e+t[...,None]*D
    with np.errstate(divide='ignore',invalid='ignore'):
        tw=(far-cam.e[0])/D[...,0];ts=(side-cam.e[1])/D[...,1];tz=(P['zt']-cam.e[2])/D[...,2];tf=(P['zt']-.75-cam.e[2])/D[...,2]
    tw,ts,tz,tf=[np.where(t>0,t,1e3) for t in(tw,ts,tz,tf)];cur=plate[4:200,20:440];nh,nw=cur.shape[:2];s0=cam0.f/(cam0.e[0]-far);refl=lambda a,n:(n-1-np.abs(a%(2*n)-n)).clip(0,n-1).astype(np.float32)
    A=X(np.minimum(tw,ts));h=np.where(tw<ts,A[...,1],-A[...,0]-2.3);cur=cv2.GaussianBlur(cur,(3,3),0);wall=cv2.remap(cur,refl(h*s0+320,nw),refl((1.75-A[...,2])*s0*.3,nh),cv2.INTER_LINEAR);im[:]=wall
    fl=tf<np.minimum(tw,ts);im[fl]=(30,29,28)
    Y=X(tz);uv,z=cam0.proj(Y);u=uv.astype(np.float32);(xa,xb),(ya,yb)=P['table_x'],P['table_y'];see=(u[...,0]>1)&(u[...,0]<W-2)&(u[...,1]>1)&(u[...,1]<HH-2)&(z>0);t=cv2.remap(plate,u[...,0],u[...,1],cv2.INTER_LINEAR)
    front=tz<np.minimum(tw,ts);T=front&(Y[...,0]>xa)&(Y[...,0]<xb)&(Y[...,1]>ya)&(Y[...,1]<yb);im[T]=np.where(see[T][:,None],t[T],np.array([224,221,220],np.uint8));tab[T]=1
    wood=np.median(plate[285:330,60:150].reshape(-1,3),0);V=front&(Y[...,0]>xa+.05)&(Y[...,0]<xb)&(Y[...,1]>-1.15)&(Y[...,1]<=ya);grain=1+.02*np.sin(Y[...,1]*90+3*np.sin(Y[...,0]*4));im[V]=np.where((see&(u[...,0]<205)&(u[...,0]>40)&(u[...,1]<330))[V][:,None],t[V],np.clip(wood[None]*grain[V][:,None],0,255)).astype(np.uint8);tab[V]=1
    return im,tab
def writer(path): w=imageio_ffmpeg.write_frames(path,(W,HH),pix_fmt_in='bgr24',fps=10,codec='libx264',macro_block_size=1,output_params=['-crf','18','-threads','1']);w.send(None);return w
def make(P,npz,first,m,xp,xm,out,frames=None):
    cam=Cam(P['cam']);rb=Robot(npz,P);T=rb.n;q=rb.at(rb.q,np.arange(T,dtype=float));FA,Fp=arm_fk_all(q);bi=[i for i in range(m.nbody) if m.body(i).name=='box'][0];h=np.array(P['dims'])/2
    pr=lambda k:arm_prims(P,q[k])+hand_all(P,m,xp[k],xm[k],FA[k],Fp[k]);bx=lambda k:('box',xp[k,bi],xm[k,bi],h)
    plate=clean_plate(first,cam,[a for a,_ in pr(0)],bx(0),P);tex=box_textures(first,cam,bx(0),P['dims']);c2=Cam.look(P['novel_eye'],P['novel_at'],P['novel_f']);bg2,tab2=novel_background(cam,plate,c2,P)
    tab=(np.arange(HH)[:,None]>table_edge(cam,P)[None,:]).astype(np.float32);ks=range(T) if frames is None else frames;res=[]
    if frames is None: w1,w2=writer(out+'/camera.mp4'),writer(out+'/novel.mp4')
    for k in ks:
        p=pr(k);a=draw(cam,plate,tab,p,bx(k),tex,h,P);b=draw(c2,bg2,tab2,p,bx(k),tex,h,P)
        if frames is None:w1.send(a.tobytes());w2.send(b.tobytes())
        else:res.append((a,b))
    if frames is None:w1.close();w2.close()
    return res
