"""camera.mp4 and novel.mp4: static surfaces are modelled boxes/planes that take their colours from first.png
(projected from the camera); peas, scoop and arm are drawn from the simulated and recorded state."""
import numpy as np,cv2,imageio_ffmpeg
from raster import *
S0=raster_lib=L
S0.shade.argtypes=[P,I,I,P,P,P,P,P,P,P,P,I,P,P,P,I,P,P,I,I,P,P,P,I,F,F,P];S0.shade.restype=None
S0.finish.argtypes=[I,I,I,P,F,P];S0.finish.restype=None
AMB,BL=.22,.05
ID0=1<<20
lin=lambda a:(np.asarray(a,np.float32)/255)**2.2
def ground(u,v,z):
    r=np.array([(u-W_/2)/F_,(v-H_/2)/F_,1.])@RC;return EYE+r*(z-EYE[2])/r[2]
def boxmesh(lo,hi,R=np.eye(3),t=np.zeros(3)):
    x0,y0,z0=lo;x1,y1,z1=hi;c=np.array([[x,y,z] for x in(x0,x1) for y in(y0,y1) for z in(z0,z1)])@np.asarray(R).T+t
    return [c[list(f)] for f in ((0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3))]
def tube(P_,r,n=14,cap=True):
    """swept circle (radius r or list) along the points P_"""
    P_=np.asarray(P_,float);r=np.broadcast_to(np.asarray(r,float),(len(P_),));out=[];T=np.gradient(P_,axis=0);T/=np.linalg.norm(T,axis=1)[:,None]
    a=np.array([0,0,1.]) if abs(T[0][2])<.8 else np.array([1.,0,0]);ring=[]
    for p,t,q in zip(P_,T,r):
        u=np.cross(t,a);u/=np.linalg.norm(u);w=np.cross(t,u);h=np.linspace(0,2*np.pi,n,endpoint=False);ring.append(p+q*(np.cos(h)[:,None]*u+np.sin(h)[:,None]*w))
    for A,B in zip(ring[:-1],ring[1:]):
        for i in range(n):out.append(np.array([A[i],A[(i+1)%n],B[(i+1)%n],B[i]]))
    if cap:out+=[ring[0],ring[-1][::-1]]
    return out
def sweep(P_,w,h):
    """rectangular bar: width w along y, thickness h, along points in the x-z plane"""
    P_=np.asarray(P_,float);T=np.gradient(P_,axis=0);T/=np.linalg.norm(T,axis=1)[:,None];Y=np.array([0,1.,0]);out=[];S=[]
    for p,t,b,k in zip(P_,T,np.broadcast_to(w,(len(P_),)),np.broadcast_to(h,(len(P_),))):
        n=np.cross(t,Y);n/=np.linalg.norm(n);S.append(np.array([p+Y*b/2+n*k/2,p-Y*b/2+n*k/2,p-Y*b/2-n*k/2,p+Y*b/2-n*k/2]))
    for A,B in zip(S[:-1],S[1:]):
        for i in range(4):out.append(np.array([A[i],A[(i+1)%4],B[(i+1)%4],B[i]]))
    return out+[S[0],S[-1]]
BLACK=(.030,.034,.034);WHITE=(.62,.68,.74);PINK=(.42,.49,.60);SCOOP=(.085,.092,.075);STEEL=(.35,.36,.37)
def arm_parts():
    """list of (link, polygons in the zero pose frame of that link, colour); link 6 = hand frame, 7/8 = the two fingers"""
    A=[]
    A.append((-1,tube([(0,0,-.0),(0,0,.055)],.048),BLACK))
    A.append((0,tube([(0,0,.055),(0,0,.085)],.042)+boxmesh((-.03,-.035,.08),(.05,.035,.128)),BLACK))
    A.append((1,tube([(.02,-.05,.104),(.02,.05,.104)],.032),BLACK));A.append((1,tube([(.0,0,.104),(-.225,0,.104)],.026),WHITE))
    A.append((1,tube([(-.244,-.048,.104),(-.244,.048,.104)],.031),BLACK))
    A.append((2,tube([(-.225,0,.112),(-.19,0,.150),(-.14,0,.164),(-.03,0,.164)],[.024,.025,.025,.024]),WHITE))
    A.append((2,tube([(.001,-.042,.164),(.001,.042,.164)],.029),BLACK))
    A.append((3,boxmesh((.015,-.026,.139),(.058,.026,.189)),BLACK));A.append((3,tube([(.075,0,.120),(.075,0,.205)],.027),BLACK))
    A.append((4,tube([(.09,0,.164),(.125,0,.164)],.026),BLACK))
    h=[]
    h+=boxmesh((-.135,-.058,-.030),(-.080,.032,.032));A.append((6,h,BLACK));A.append((6,boxmesh((-.088,-.075,-.018),(-.072,.040,.016)),BLACK))
    y=Y0+.002
    f=[(-.085,y-.020,-.004),(-.070,y-.014,-.008),(-.058,y-.006,-.016),(-.048,y,-.030),(-.040,y,-.044),(-.030,y,-.056)]
    A.append((7,sweep(f,[.026,.026,.025,.024,.023,.022],[.020,.019,.018,.018,.018,.020]),PINK))
    A.append((7,boxmesh((-.046,y-.012,-.066),(-.0205,y+.012,-.046)),WHITE))
    for dy in(-.0055,.0055):A.append((7,tube([(-.033,y+dy,-.0655),(-.033,y+dy,-.0695)],.0036,8),STEEL))
    A.append((6,boxmesh((-.078,-.100,-.010),(-.056,-.045,.012)),PINK));A.append((6,tube([(-.083,-.060,-.012),(-.083,-.060,.016)],.008,10),WHITE))
    return A
def scoop_mesh():
    """scoop as a thin shell: inner and outer sheet plus the rim"""
    c=np.mean([SC[k] for k in 'QPLRBC'],axis=0);out=[]
    v={k:np.array(SC[k]) for k in SC}
    inn={k:v[k]+(np.array([.055,Y0,-.034])-v[k])/np.linalg.norm(np.array([.055,Y0,-.034])-v[k])*(.0022 if k!='A' else .003) for k in v}
    o=np.array([.04,Y0,-.050]);v={k:v[k]+(v[k]-o)/np.linalg.norm(v[k]-o)*(.0011 if k!='A' else .002) for k in v}
    for f in SCOOP_FACES:out+=[np.array([v[k] for k in f]),np.array([inn[k] for k in f])]
    rim='QLRPCB'
    for a,b in zip(rim,rim[1:]+rim[:1]):out.append(np.array([v[a],v[b],inn[b],inn[a]]))
    return out
class Robot:
    def __init__(s,joints,grip,t):
        tt=np.clip(t+LAG,t[0],t[-1]);from scipy.interpolate import PchipInterpolator as Pc
        q=Pc(t,joints,axis=0)(tt);s.g=np.interp(tt,t,grip);s.L=links(q);s.M,s.p=hand(q);s.parts=arm_parts()
        s.tri=[(l,polys_to_tris(p)) for l,p,_ in s.parts]+[(7,polys_to_tris(scoop_mesh()))]
        s.col=np.concatenate([np.tile(c,(len(t_),1)) for (l,t_),c in zip(s.tri,[p[2] for p in s.parts]+[SCOOP])]).astype(np.float32)
    def __call__(s,k):
        out=[]
        for l,T in s.tri:
            if l<0:out.append(T)
            elif l<6:M,t=s.L[l];out.append(T@M[k].T+t[k])
            else:
                o=FINGER*s.g[k]*{6:0,7:1,8:-1}[l];out.append((T+o)@s.M[k].T+s.p[k])
        return np.concatenate(out)
def normals(T):
    n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);return (n/np.maximum(np.linalg.norm(n,axis=1),1e-12)[:,None]).astype(np.float32)
def static_scene(tray_pose):
    """[(polygons, material index)], materials are only used where first.png did not see the surface"""
    S=[];z=TABLE
    tb=[ground(52,38,z),ground(440,41,z),ground(612,405,z)];w=ground(320,405,z)
    fl=np.array([tb[2][0],-.42,z]);bl=np.array([tb[0][0],-.30,z]);board=[bl,tb[1],tb[2],fl]
    S.append(([np.array(board)],0));S.append(([np.array([a,b,b-[0,0,.02],a-[0,0,.02]]) for a,b in zip(board,board[1:]+board[:1])],1))
    S.append((shell(BOX,BOX_POSE,5),2))
    T=ring(BOX['a'],BOX['b'],BOX['r'],5);Ti=ring(BOX['a']-.0015,BOX['b']-.0015,BOX['r'],5);n=len(T);q=lambda R:place(np.c_[R,np.full(n,BOX['zr'])],BOX_POSE)
    S.append(([np.array([q(T)[i],q(T)[(i+1)%n],q(Ti)[(i+1)%n],q(Ti)[i]]) for i in range(n)],2))
    S.append((shell(TRAY,tray_pose,6,.004),3))
    q=lambda R:place(np.c_[R,np.full(len(R),TRAY['zr'])],tray_pose);T=ring(TRAY['a'],TRAY['b'],TRAY['r'],6);Ti=ring(TRAY['a']-.004,TRAY['b']-.004,TRAY['r'],6);n=len(T)
    S.append(([np.array([q(T)[i],q(T)[(i+1)%n],q(Ti)[(i+1)%n],q(Ti)[i]]) for i in range(n)],3))
    a=TRAY['a'];zr=TRAY['zr']
    for s_ in(-1,1):S.append(([place(np.array([(s_*a,-.017,zr),(s_*a,.017,zr),(s_*(a+.018),.012,zr),(s_*(a+.018),-.012,zr)]),tray_pose)],3))
    c=place(np.array([[0,0,0]]),tray_pose)[0];S.append((boxmesh((-.05,-.03,TABLE),(.05,.03,TRAY['zb']-.001),t=np.array([c[0],c[1],0])),4))   # load cell stand
    x0=ground(200,21,0.)[0];x1=ground(200,38,TABLE)[0];y1=ground(392,30,0.)[1]
    S.append((boxmesh((x0-.075,-.6,TABLE),(min(x0,x1),y1,-.0005)),5))
    # cardboard box beside the board
    f=[(475,103),(560,91),(610,198),(515,202)];b=ground(493,237,TABLE)
    zz=min(np.linspace(0,.15,151),key=lambda h:np.linalg.norm(project(np.array([b[0],b[1],h]))[0]-[515,202]));top=[ground(u,v,zz) for u,v in f];bot=[np.array([p[0],p[1],TABLE]) for p in top]
    S.append(([np.array(top)]+[np.array([top[i],top[(i+1)%4],bot[(i+1)%4],bot[i]]) for i in range(4)],6))
    S.append(([np.array([[-1.2,-1.2,TABLE-.1],[1.6,-1.2,TABLE-.1],[1.6,1.6,TABLE-.1],[-1.2,1.6,TABLE-.1]])],7))
    return S
MATS=np.array([(.24,.38,.60),(.10,.16,.24),(.25,.36,.52),(.012,.02,.46),(.05,.05,.05),(.32,.36,.38),(.17,.29,.40),(.06,.066,.07)],np.float32)
class Movie:
    def __init__(s,first,tray_pose,rob,region_peas,r,n,ss=2):
        s.rob=rob;s.ss=ss;st=static_scene(tray_pose);T=[];m=[]
        for p,k in st:t=polys_to_tris(p);T.append(t);m+=[k]*len(t)
        s.T=np.concatenate(T);s.m=np.array(m);s.n0=len(s.T)
        s.stat=np.r_[np.ones(s.n0),np.where((rob.col==np.float32(SCOOP)).all(1),2,0)].astype(np.uint8);s.ax=axes(n,r)  # stat: 1 static, 2 scoop, 0 arm
        g=np.random.default_rng(3);pl=lin(first)
        # white balance / exposure of this clip from the peas in the first frame
        ref=np.array([.0566,.1407,.2977]);wb=np.ones(3)
        if region_peas is not None and region_peas.any():
            a=pl[region_peas];l=a.sum(1);a=a[l>np.quantile(l,.4)].mean(0);wb=np.clip(a/ref/1.0,.6,1.5)
        s.wb=wb
        base=np.array([.094,.198,.390])*wb;t=g.normal(size=(n,1));y=g.normal(size=(n,1))
        s.pc=(base*(1+.06*t)*np.exp(y*np.array([-.11,-.04,.01]))).astype(np.float32);k=g.random(n)<.0015;s.pc[k]=np.array([.10,.24,.22])*wb
        s.plate=pl;s.known=np.ones((H_,W_),np.uint8);s.mat=MATS.copy();s.c0=cam(RC,TC,F_,W_/2,H_/2)
        s.lamp=look(LIGHT,(.32,.06,0),2100,1500,1500,up=(0,1,0))
        Ls=View(s.lamp,1500,1500).clear();Ls.tris(s.T,np.arange(s.n0));s.lz=Ls.z.copy();s.li=Ls.id.copy();s.L=Ls
        s.make_plate(first)
        s.views={}
    def make_plate(s,first):
        v=View(s.c0,W_,H_).clear().tris(s.T,np.arange(s.n0));z=v.z.copy();ids=v.id.copy();s.z0=z
        sm=v.lamp(s.L,.006,2.5);R0=s.rob(0)
        d=View(s.c0,W_,H_).clear().tris(R0,np.zeros(len(R0),int));hid=(d.z<z).astype(np.uint8);hid=cv2.dilate(hid,np.ones((9,9),np.uint8))
        s.L.z[:]=s.lz;s.L.id[:]=s.li;s.L.tris(R0,np.full(len(R0),1));sh=v.lamp(s.L,.006,2.5)<sm-.15;hid|=cv2.dilate(sh.astype(np.uint8),np.ones((9,9),np.uint8))
        N=normals(s.T);yy,xx=np.mgrid[:H_,:W_];q=np.stack([(xx-W_/2)/F_*z,(yy-H_/2)/F_*z,z],-1)-TC;X=q@RC;l=LIGHT-X;ll=np.linalg.norm(l,axis=-1);l/=ll[...,None]
        n=N[np.maximum(ids,0)];e=EYE-X;sg=np.sign((n*e).sum(-1));nl=np.clip((n*l).sum(-1)*sg,0,None);E=AMB+nl*sm*1.7**2/ll**2;ok=(hid==0)&(ids>=0);mt=s.m[np.maximum(ids,0)]
        fill=np.zeros_like(s.plate)
        for k in range(len(s.mat)):
            a=ok&(mt==k)
            if k==2:   # only bare plastic of the box, not the peas
                a&=(s.plate[...,0]>.5*s.plate[...,2]*.75)
            if a.sum()>200:s.mat[k]=np.clip(np.median((s.plate[a]+BL)/E[a][:,None],axis=0),.01,.95)
        a=ids>=0;fill[a]=np.clip(s.mat[mt[a]]*E[a][:,None]-BL,0,1)
        for k in range(len(s.mat)):   # never brighter than the brightest seen part of the same thing
            b_=ok&(mt==k)&((k!=2)|(s.plate[...,0]>.5*s.plate[...,2]))
            if b_.sum()>200:c_=a&(mt==k);fill[c_]=np.minimum(fill[c_],np.quantile(s.plate[b_],.93,axis=0))
        # inner walls of the box behind the scoop: colour of the seen part of the same wall at the same height
        lc=local(X,BOX_POSE);k0=(BOX['zr']-X[...,2])/(BOX['zr']-BOX['zb'])
        for w_ in(np.abs(lc[...,1]+BOX['b']-BOX['tb']*k0)<.005,np.abs(lc[...,0]+BOX['a']-BOX['ta']*k0)<.005):
            w_=w_&(mt==2)&(ids>=0)&(k0>0);sn=w_&ok&(s.plate[...,0]>.5*s.plate[...,2]);zb=np.round(X[...,2]/.004).astype(int);last=None
            for b_ in range(int(BOX['zr']/.004)+1,-10,-1):
                a=sn&(zb==b_)
                if a.sum()>12:last=np.median(s.plate[a],axis=0)
                if last is not None:fill[w_&(zb==b_)]=last
        # rail and what lies behind it: the same along each image row
        for j in range(0,40):
            row=ok[j]|((ids[j]<0)&(hid[j]==0));c=np.where(row[252:330])[0]+252
            if len(c):fill[j]=np.median(s.plate[j,c],axis=0)
        cb=np.zeros((H_,W_),np.uint8);cv2.fillPoly(cb,[np.array([[54,22],[62,36],[0,135],[0,100]])],1);fill[cb>0]=(.045,.085,.15)
        dk=np.zeros((H_,W_),np.uint8);cv2.fillPoly(dk,[np.array([[0,33],[48,33],[0,98]])],1);fill[dk>0]=(.012,.014,.012)
        # handle slot in the back wall of the box
        sl=np.zeros((H_,W_),np.uint8);cv2.line(sl,(98,67),(128,68),1,12);sl&=(ids>=0)&(mt==2);fill[sl>0]=np.clip(s.mat[0]*.42-.01,0,1);hid|=sl
        h=hid>0;w=cv2.GaussianBlur(cv2.erode(hid,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),1.2)[...,None]
        s.plate=(np.where(h[...,None],fill*w+s.plate*(1-w)*(~h[...,None])+fill*(1-w)*h[...,None],s.plate)).astype(np.float32)
        mk=np.where(ids>=0,mt+1,0).astype(np.uint8);e=np.ones((5,5),np.uint8);edge=cv2.dilate(mk,e)!=cv2.erode(mk,e);zz=np.where(z>1e8,9,z);edge|=(cv2.dilate(zz,e)-cv2.erode(zz,e))>.03
        s.known2=((~edge)&(ids>=0)).astype(np.uint8)
    def view(s,name,c,W,H):
        v=View(c,W,H,True);v.clear().tris(s.T,np.arange(s.n0));v.zs=v.z.copy();v.ids=v.id.copy();v.vis0=v.lamp(View_like(s),.005,2.5);v.op0=v.open(.007);v.same=int(name=='camera');s.views[name]=v
    def frame(s,k,x,q,names=('camera','novel')):
        R=s.rob(k);T=np.concatenate([s.T,R]);N=normals(T);C_=np.concatenate([s.mat[s.m],s.rob.col*np.sqrt(s.wb).astype(np.float32)]).astype(np.float32);idr=np.arange(s.n0,len(T));kp=x[:,2]>-.2
        s.L.z[:]=s.lz;s.L.id[:]=s.li;s.L.tris(R,idr);s.L.ells(x,q,s.ax,ID0);lp=f32(LIGHT);out=[]
        for nme in names:
            v=s.views[nme];v.z[:]=v.zs;v.id[:]=v.ids;v.tris(R,idr);v.ells(x,q,s.ax,ID0);vis=v.lamp(s.L,.005,2.5);op=v.open(.007)
            o=np.empty((v.H,v.W,3),np.float32);p=lambda a:a.ctypes.data
            S0.shade(p(v.c),v.W,v.H,p(v.z),p(v.id),p(v.n),p(vis),p(v.vis0),p(op),p(v.op0),p(lp),len(T),p(N),p(C_),p(s.stat),ID0,p(s.pc),p(s.c0),W_,H_,p(s.z0),p(s.plate),p(s.known if v.same else s.known2),v.same,AMB,BL,p(o))
            im=np.empty((v.H//s.ss,v.W//s.ss,3),np.uint8);S0.finish(v.W,v.H,s.ss,p(o),1.,p(im));out.append(im)
        return out
def View_like(s):
    l=View.__new__(View);l.c=s.lamp;l.W=l.H=1500;l.z=s.lz;l.id=s.li;l.n=None;return l
def novel_camera(ss,W=640,H=480):
    c=look((.80,.52,.40),(.29,.055,.045),480*ss,W*ss,H*ss);return c,W*ss,H*ss
def writer(path,W=W_,H=H_,fps=10):
    w=imageio_ffmpeg.write_frames(path,(W,H),pix_fmt_in='bgr24',pix_fmt_out='yuv420p',fps=fps,codec='libx264',macro_block_size=1,output_params=['-crf','17','-preset','veryfast','-threads','1']);w.send(None);return w
