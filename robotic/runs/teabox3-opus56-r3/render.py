"""Pictures of a simulated state: door mask, recorded camera, novel camera. Textures come from first.png of the same run."""
import numpy as np, cv2, scene as S
from physics import hand_geo
def prism(poly,z0,z1):
    n=len(poly); f=lambda z: np.array([z(p[0]) for p in poly]) if callable(z) else np.full(n,z)
    a=np.c_[poly,f(z0)]; b=np.c_[poly,f(z1)]
    return [('lo',a),('hi',b)]+[('s',np.array([a[i],a[(i+1)%n],b[(i+1)%n],b[i]])) for i in range(n)]
rect=lambda x0,x1,y0,y1: np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],float)
BLK,ORG,WHT,GRY='blk','org','wht','gry'
q=S.P['cal']; zc=-q['fb']; g0=q['mn0']+q['mg']*.15; pv=np.array([q['pl'],q['pn']])
def mv(p): # hand-plane outline at the closed gripper -> jaw frame
    c,s=np.cos(g0),np.sin(g0); return (np.array(p)-pv)@np.array([[c,-s],[s,c]])
disc=lambda x,y,r: np.array([[x+r*np.cos(t),y+r*np.sin(t)] for t in np.linspace(0,2*np.pi,14)[:-1]])
def parts():
    L1,L2=q['L1'],q['L2']; ye,ys,yw=q['yhe'],q['yh'],q['yhw']; o=[]
    A=lambda fr,poly,z0,z1,c,tex=False: o.append((fr,prism(np.asarray(poly,float),z0,z1),c,tex))
    # base (static), shoulder block (pans)
    A('B0',rect(-.028,.120,.004,.064),-.040,.005,BLK,True); A('B0',rect(.142,.157,0,.062),-.045,-.030,BLK,True); A('B0',rect(-.03,.12,0,.006),-.043,.008,BLK)
    A('B',rect(.049,.110,.064,.143),-.030,.0,BLK,True)
    n0,n1=-.0145,.0165
    A('F1',rect(-.018,L1+.012,n0,n1),-ye-.001,.004,BLK,True); A('F1',rect(.0,L1-.0,n0,n1),.008,.034,BLK)
    A('F1',disc(0,0,.0115),-ye-.004,-ye-.001,WHT); A('F1',disc(L1*.5,0,.004),-ye-.002,-ye-.001,WHT)
    A('F2',rect(-.014,L2+.014,n0,n1+.002),-ye-.003,.004,BLK,True); A('F2',rect(-.012,.062,n0,n1),.004,.036,BLK); A('F2',rect(.12,L2+.012,n0,n1),.004,.040,BLK); A('F2',rect(.06,.125,n0,n1),.018,.038,BLK)
    A('F2',disc(0,0,.0115),-ye-.007,-ye-.003,WHT); A('F2',disc(L2*.47,0,.004),-ye-.004,-ye-.003,WHT)
    A('FW',rect(-.014,.014,-.012,.03),-yw-.001,.030,BLK,True); A('FW',disc(0,0,.0105),-yw-.005,-yw-.001,WHT)
    A('H',rect(-.050,.028,-.024,.030),-.026,.026,BLK,True)
    half=lambda x: np.interp(x,[.08,.15,.188],[.021,.013,.0065]); a=lambda x: zc-half(x); b=lambda x: zc+half(x)
    # orange body with the black gripper servo inside, fixed finger
    A('H',[(.028,-.030),(.05,-.040),(.0977,-.0541),(.0977,-.022),(.028,-.022)],-.050,.024,ORG,True)
    A('H',rect(.028,.046,-.03,.052),-.050,.024,ORG,True); A('H',rect(.044,.092,-.02,.046),-.040,.021,BLK)
    A('H',[(.0977,-.0541),(.131,-.049),(.125,-.0254),(.1056,-.0185),(.09,-.0165)],a,b,ORG,True)
    A('H',[(.131,-.049),(.178,-.0405),(.1865,-.036),(.1865,-.031),(.181,-.0265),(.1524,-.0235),(.125,-.0254)],a,b,ORG,True)
    # moving finger
    A('M',mv([(.098,.0425),(.0698,.0577),(.036,.066),(.034,.05),(.074,.0225)]),-.055,-.040,ORG,True)
    A('M',mv([(.1159,.031),(.092,.045),(.074,.0225),(.0803,.0195),(.1114,.0098)]),a_:=(lambda x:zc-.021),lambda x:zc+.024,ORG,True)
    f=lambda x: half(x+pv[0]+.0)
    A('M',mv([(.187,-.0145),(.184,-.009),(.1605,.0129),(.1159,.031),(.1114,.0098),(.1564,-.0054),(.183,-.0185)]),lambda x:zc-f(x),lambda x:zc+f(x),ORG,True)
    A('M',disc(*mv([(.052,.045)])[0],.011),-.058,-.055,GRY)
    for dx,dy in((.006,.006),(-.006,.006),(.006,-.006),(-.006,-.006)): A('M',disc(*(mv([(.052,.045)])[0]+[dx,dy]),.0022),-.0595,-.058,WHT)
    return o
PARTS=parts()
def frames(fk0,k,st=None):
    """body frames; with a simulated state the hand and jaw are taken from the simulation"""
    q_=k; up=lambda Rb: Rb@np.stack([[1,0,0],[0,0,1.],[0,-1,0]],1)
    F=dict(B0=(up(fk0['base'][0]),np.zeros(3)),B=(up(k['base'][0]),np.zeros(3)),F1=(k['F1'],k['S']),F2=(k['F2'],k['E']),FW=(k['F3'],k['W0']))
    if st is None: H,W,g=k['H'],k['W'],None; Mj=k['Mj']
    else: H,W=st['hR'],st['hW']; Mj=H@S.rz(st['jaw'])
    F['H']=(H,W); F['M']=(Mj,W+H@np.r_[pv,0]); return F
def planeH(cam,O,u,v,w=S.W_,h=S.H_):
    """3x3: (a,b,1) on plane O+a u+b v -> homogeneous pixel"""
    K=np.array([[cam.f,0,w/2],[0,cam.f,h/2],[0,0,1]]); return K@cam.M@np.stack([u,v,O-cam.c],1)
def loop_strands(st):
    """the cord loop drawn around the simulated chain"""
    p=S.P['phys']; L=p['hlen']/len(st['loop']); C=[];N=[];Y=[]
    for o,R in st['loop']: C.append(o); N.append(R[:,2]); Y.append(R[:,1])
    o,R=st['loop'][-1]; C.append(o-R[:,0]*L); N.append(R[:,2]); Y.append(R[:,1]); w=np.array([.001,.55,1,.9,0])*.006
    if len(C)!=5: w=np.interp(np.linspace(0,1,len(C)),np.linspace(0,1,5),w)
    up=[c+n*x for c,n,x in zip(C,N,w)]; dn=[c-n*x for c,n,x in zip(C,N,w)]; out=[]
    for P_ in(up,dn):
        for i in range(len(P_)-1):
            a,b=P_[i],P_[i+1]; d=(b-a)/(np.linalg.norm(b-a)+1e-9); y=Y[i]; n=np.cross(d,y); r,h=.0013,.0028
            for s1,s2 in(((r,h),(r,-h)),((-r,h),(-r,-h)),((r,h),(-r,h)),((r,-h),(-r,-h))):
                o1=n*s1[0]+y*s1[1]; o2=n*s2[0]+y*s2[1]; out.append(np.array([a+o1,b+o1,b+o2,a+o2]))
    return out
def quarter(y,n=10):
    """side panel of the tilting bin (door frame): sector around the hinge"""
    b=S.P['box']; c=np.array([b['x0']+b['th'],b['zb']+.004]); r=b['zt']-b['zb']-.008; t=np.linspace(np.pi/2,.12,n)
    return np.array([[c[0],y,c[1]]]+[[c[0]+r*np.cos(a),y,c[1]+r*np.sin(a)] for a in t])
LIGHT=np.array([-.35,.75,.55]); LIGHT/=np.linalg.norm(LIGHT)
def shade(X,R=None):
    n=np.cross(X[1]-X[0],X[2]-X[0]); n/=np.linalg.norm(n)+1e-12; return n
class Pic:
    def __init__(s,first=None,mask=None,st0=None,fk0=None):
        s.cam=S.real_cam(); s.first=first; s.st0=st0; s.fk0=fk0
        if first is not None: s.prep(mask)
    # ---------------------------------------------------------------- mask
    def mask(s,st,k):
        r=S.Raster(s.cam); s.geom(r,st,k,False); return r.id==2
    def boxpolys(s):
        b=S.P['box']
    def geom(s,r,st,k,full,robot=True):
        """draw everything; ids: 1 cabinet 2 door 3 loop 4 robot 5 bin"""
        R,o=st['R'],st['o']; w=lambda X:np.asarray(X)@R.T+o; b=S.P['box']; c=r.cam
        see=lambda X:True
        def P(X,i,mat,fr=None,bias=0.):
            X=np.asarray(X,float)
            if not full: r.poly(X,i,bias=bias); return
            n=shade(X); 
            if n@(X[0]-c.c)>0: n=-n
            col,tex,l=s.mats.get(mat,(None,None,1)); sh=(.72+.28*(n@LIGHT))/(.72+.28*l) if tex is not None else .62+.5*max(0,n@LIGHT)
            if fr is not None:   # textured from the first frame through the initial pose
                O,u,v,O0,u0,v0,img=fr; A=planeH(s.cam,O0,u0,v0)@np.linalg.inv(planeH(c,O,u,v,r.w,r.h)); A=(np.array([[1,0,600.],[0,1,0],[0,0,1]])@A) if img is s.tside else A; r.poly(X,i,col,(img,A),bias,np.clip(sh,.6,1.25)); return
            r.poly(X,i,col,None,bias,sh)
        R0,o0=(s.st0['R'],s.st0['o']) if s.st0 else (R,o); w0=lambda x:R0@np.asarray(x)+o0; ex,ey,ez=np.eye(3)
        for name,(lo,hi) in S.box_parts().items():
            V=S.boxv(lo,hi); inner=name in('back',)
            for j,f in enumerate(S.FACES):
                X=w(V[list(f)]); fr=None; mat='inner' if name in('back','mid') else 'wood'
                if full and j==0 and name!='back':
                    p=V[list(f)].mean(0); fr=(w(p),R[:,1],R[:,2],w0(p),R0[:,1]*.985,R0[:,2]*.985,s.tfront); mat='wtex'
                if full and j==3 and name=='near':
                    p=np.array([0,b['W']/2,b['H']/2]); fr=(w(p),R[:,0],R[:,2],w0(p),R0[:,0],R0[:,2]*.98,s.tside); mat='wtex'
                P(X,1,mat,fr,bias=0)
        Rd,t=S.door_T(st['a']); d=lambda X:w(np.asarray(X)@Rd.T+t); V=S.boxv(*S.door_lohi())
        for j,f in enumerate(S.FACES):
            fr=None; mat='mdf'
            if full and j==0:
                p=V[list(f)].mean(0); RD=R@Rd; fr=(d(p),RD[:,1],RD[:,2],w0(p),R0[:,1]*.985,R0[:,2]*.985,s.tdoor); mat='wtex'
            P(d(V[list(f)]),2,mat,fr,bias=1e-4)
        if st['a']>.01:
            y=b['W']/2-b['ym']-.004
            for yy in(y,y/3,-y/3,-y): P(d(quarter(yy)),5,'mdf2')
            x0=b['x0']+b['th']; P(d([[x0,-y,b['zb']+.004],[x0,y,b['zb']+.004],[x0+.12,y,b['zb']+.02],[x0+.12,-y,b['zb']+.02]]),5,'mdf2')
        for X in loop_strands(st): P(X,3,'cord',bias=2e-3)
        # loop of the lower door: part of the cabinet
        lc=np.array([[0,.001,.1512],[-.012,.001,.1545],[-.026,.001,.1565],[-.040,.001,.1555],[-.047,.001,.1515],[-.042,.001,.148],[-.028,.001,.1475],[-.013,.001,.1495],[0,.001,.1508]])
        for i in range(8):
            a,b_=lc[i],lc[i+1]; e=np.array([0,.003,0]); m=np.cross(b_-a,e); m=m/np.linalg.norm(m)*.0013
            for u in(m,-m): P(w([a+u-e,b_+u-e,b_+u+e,a+u+e]),3,'cord',bias=1e-3)
            for u in(e,-e): P(w([a+u-m,b_+u-m,b_+u+m,a+u+m]),3,'cord',bias=1e-3)
        if not robot: return
        F=frames(s.fk0 or k,k,st); F0=frames(s.fk0,s.fk0) if full and s.fk0 else None
        for fr_,faces,col,tx in PARTS:
            Rf,of=F[fr_]
            for tag,X in faces:
                XX=X@Rf.T+of; fr=None
                if full and tx and tag=='lo' and s.usetex:
                    Rq,oq=F0[fr_]; ce=X.mean(0); 
                    fr=(Rf@ce+of,Rf[:,0],Rf[:,1],Rq@ce+oq,Rq[:,0]*.9,Rq[:,1]*.9,s.trob[col]); 
                P(XX,4,col if fr is None else 'rtex',fr)
    # ---------------------------------------------------------------- textures and background plate
    usetex=True
    def prep(s,mask):
        im=s.first; st=s.st0; b=S.P['box']; cam=s.cam; r=S.Raster(cam); s.geom(r,st,s.fk0,False); id0=r.id
        hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); wt=lambda x:(st['R']@np.asarray(x)+st['o'])
        # door front without the loop
        lo,hi=S.door_lohi(); p=S.P['phys']; a=cam.proj(np.array([wt([0,p['hy'],p['hz']])]))[0]
        m=np.zeros(im.shape[:2],np.uint8); L=np.array([[a[0]-5,a[1]-9],[a[0]+42,a[1]+22],[a[0]+42,a[1]+42],[a[0]+22,a[1]+30],[a[0]+10,a[1]+36],[a[0]-5,a[1]+34]]); cv2.fillPoly(m,[np.round(L).astype(np.int32)],255)
        dq=cam.proj(np.array([wt([0,y,z]) for y,z in((lo[1],lo[2]),(hi[1],lo[2]),(hi[1],hi[2]),(lo[1],hi[2]))])); dm=np.zeros_like(m); cv2.fillConvexPoly(dm,np.round(dq).astype(np.int32),255)
        near=cv2.dilate(m,np.ones((3,3))); inside=cv2.erode(dm,np.ones((5,5)))
        t=cv2.inpaint(im,((near>0)|(inside==0)).astype(np.uint8)*255,5,cv2.INPAINT_TELEA) if False else im.copy()
        far=cv2.erode(dm,np.ones((7,7)))&~near; t=cv2.inpaint(im,((far==0)&(cv2.dilate(dm,np.ones((9,9)))>0)).astype(np.uint8),6,cv2.INPAINT_TELEA); s.tdoor=t
        sm=cv2.morphologyEx(((id0==1)|(id0==2)|(id0==3)).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5)))
        fr=cv2.erode(sm,np.ones((5,5))); s.tfront=im.copy()
        # frame wood hidden behind the loop: take the inpainted colour
        s.tfront=cv2.inpaint(im,cv2.dilate((id0==3).astype(np.uint8),np.ones((5,5))),4,cv2.INPAINT_TELEA)
        # side panel: mirrored beyond the picture border
        w=int(max(20,cam.proj(np.array([wt([0,b['W']/2,.15])]))[0,0]-3)); side=im[:, :w-2]; s.tside=np.hstack([im[:,:w-2]]+[im[:,w-3:w-2]]*(640-w+2))
        pad=side[:,::-1]; s.sidepad=w; s.tside=cv2.copyMakeBorder(side,0,0,600,0,cv2.BORDER_REFLECT); s.tside=np.hstack([s.tside,np.repeat(s.tside[:,-1:],60,1)])
        wood=np.median(im[60:330,10:max(20,w-15)].reshape(-1,3),0)
        rm=(((hsv[...,0]<14)|(hsv[...,0]>172))&(hsv[...,1]>150)&(hsv[...,2]>60)); rm[:,:380]=0; org=np.median(im[rm],0)*np.array([1.0,1.25,1.4]) if rm.sum()>200 else np.array([30,75,205.])
        s.mats=dict(wood=(wood*1.02,None,1),inner=(wood*.35,None,1),wtex=(wood,1,.3),mdf=(np.array([38,50,78.]),None,1),mdf2=(np.array([44,58,88.]),None,1),cord=(np.array([215,222,226.]),None,1),
            blk=(np.array([38,33,31.]),None,1),org=(org,None,1),wht=(np.array([205,208,210.]),None,1),gry=(np.array([120,122,130.]),None,1),rtex=(np.array([38,33,31.]),1,.7))
        # robot texture: first frame, background coloured pixels replaced
        rob=np.zeros(im.shape[:2],bool); g=im.astype(float).mean(2); rob|=(g<92)|rm; rob[:, :380]=0; rob[364:]=0; rob=cv2.morphologyEx(rob.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3)))
        lab=cv2.dilate(rob,np.ones((5,5)))
        lbl=(cv2.morphologyEx(rob,cv2.MORPH_CLOSE,np.ones((9,9)))>0); s.trob={}
        for col,own in((BLK,lbl&~cv2.dilate(rm.astype(np.uint8),np.ones((3,3))).astype(bool)),(ORG,rm)):
            e=cv2.erode(own.astype(np.uint8),np.ones((3,3))); T=im.copy(); T[e==0]=s.mats[col][0]; s.trob[col]=T
        # clean plate
        bm=cv2.dilate(sm,np.ones((9,9))); bm[:,int(min(639,dq[:,0].max()+14)):]=0
        rmask=cv2.dilate((lab>0).astype(np.uint8),np.ones((13,13))); rmask[:, :385]=0; rmask|=cv2.dilate((id0==4).astype(np.uint8),np.ones((9,9)))
        s.plate=s.clean(im,bm,rmask)
    @staticmethod
    def edge(x):
        """upper edge of the table in the picture (static camera and table)"""
        return np.interp(x,[0,176,205,255,300,345,380,410,470,560,640],[332,325,321,319,320,325,331,338,350,366,380])
    def clean(s,im,bm,rmask):
        """remove box, reflection of the box and robot from the first frame: smooth fit of each wall face and of the table"""
        out=im.astype(np.float32).copy(); miss=(bm>0)|(rmask>0); yy,xx=np.mgrid[0:480,0:640]; e=s.edge(xx[0])[None]; f=im.astype(np.float32); s.tab=yy>e
        def B(x,y,d): x=(x-320)/320.; y=(y-160)/160.; return np.stack([x**i*y**j for i in range(d+1) for j in range(d+1-i)],-1)
        for x0,x1,d in((0,412,2),(412,545,1),(545,640,1)):
            reg=(xx>=x0)&(xx<x1)&(yy<e-1); fit=reg&~miss&(yy<e-5)&(f.mean(2)>95)
            if x0==0: fit&=~((xx>165)&(xx<275)&(yy>55)&(yy<170))
            if x0: fit&=(xx>x0+4)&(xx<x1-4)
            idx=np.nonzero(fit); sel=np.arange(0,len(idx[0]),max(1,len(idx[0])//6000)); X=B(idx[1][sel],idx[0][sel],d); Y=f[idx][sel]; w=np.ones(len(sel),bool)
            for _ in range(4): k=np.linalg.lstsq(X[w],Y[w],rcond=None)[0]; r=np.abs(Y-X@k).sum(1); w=r<max(12,2.5*np.median(r))
            m=reg&miss; out[m]=B(xx[m],yy[m],d)@k
        t=s.tab; free=t&~miss&(xx>262)&(xx<400)&(yy>e+4); prof=np.array([np.median(f[y][free[y]],0) if free[y].sum()>8 else [np.nan]*3 for y in range(480)]); ok=~np.isnan(prof[:,0]); prof=np.stack([np.interp(np.arange(480),np.nonzero(ok)[0],prof[ok,c]) for c in range(3)],1); prof=cv2.GaussianBlur(prof[:,None].astype(np.float32),(1,31),0)[:,0]
        wx=np.clip((212-xx)/40.,0,1); wx[~t]=0; wx=np.where(t&(miss)&(xx<380),1,wx)[...,None]
        out=out*(1-wx)+prof[yy]*wx
        low=np.repeat(cv2.GaussianBlur(f[378:392].mean(0)[None],(31,1),0),480,0); m=t&miss&(xx>=380)&(yy<385); out[m]=low[m]
        soft=cv2.GaussianBlur(miss.astype(np.float32),(9,9),0)[...,None]; b=cv2.GaussianBlur(out,(5,5),0); g=np.random.default_rng(0).normal(0,.8,(480,640,1))
        return np.clip(np.where(soft>.02,b+g,out),0,255).astype(np.uint8)
    # ---------------------------------------------------------------- the two views
    def camera(s,st,k,ss=2):
        big=S.Cam(s.cam.M,s.cam.c,s.cam.f); r=Super(big,ss); r.rgb=cv2.resize(s.plate,None,fx=ss,fy=ss,interpolation=cv2.INTER_LINEAR).astype(np.float32)
        s.reflect(r,st,ss); s.geom(r,st,k,True); return cv2.resize(np.clip(r.rgb,0,255).astype(np.uint8),(S.W_,S.H_),interpolation=cv2.INTER_AREA)
    def reflect(s,r,st,ss):
        """glossy table: mirror image of the box, blurred and faint"""
        m=S.Raster(s.cam); m.rgb=np.zeros((S.H_,S.W_,3),np.float32); M=np.diag([1,1,-1.]); s.geom(m,dict(st,R=M@st['R'],o=M@st['o'],loop=[(M@o,M@R) for o,R in st['loop']]),None,True,robot=False)
        a=((m.id>0)&s.tab).astype(np.float32); a=cv2.GaussianBlur(a,(15,9),0)*s.tab; c=cv2.GaussianBlur(m.rgb,(15,9),0); fade=np.clip(1.05-(np.arange(480)-330)/300.,0,1)[:,None]
        k=.07+.40*np.clip((c[...,0]-c[...,2])/70.,0,1); up=lambda z:cv2.resize(z.astype(np.float32),(r.w,r.h),interpolation=cv2.INTER_LINEAR); a=up(np.clip(a*1.1,0,1)*(.35+.65*fade))[...,None]
        r.rgb[:]=r.rgb*(1-a)+up(c*k[...,None])*a
    def novel(s,st,k,cam,ss=2):
        r=Super(cam,ss); r.rgb=np.zeros((S.H_*ss,S.W_*ss,3),np.float32); r.rgb[:]=(214,203,196)
        T=lambda *p:np.array(p,float)
        wall=T([-3,-.75,-.8],[3,-.75,-.8],[3,-.75,2.5],[-3,-.75,2.5]); r.poly(wall,9,(222,208,198)); 
        r.poly(T([-3,3,-.8],[3,3,-.8],[3,-3,-.8],[-3,-3,-.8]),9,(150,158,165))
        n=28; t=np.linspace(0,2*np.pi,n+1)[:-1]; top=np.stack([.12+.85*np.sign(np.cos(t))*abs(np.cos(t))**.6,.05+.62*np.sign(np.sin(t))*abs(np.sin(t))**.6,0*t],1)
        r.poly(top,8,(44,40,38))
        for i in range(n):
            a,b=top[i],top[(i+1)%n]; r.poly(np.array([a,b,b-[0,0,.03],a-[0,0,.03]]),8,(28,26,25))
        # soft contact shadows on the table
        for c0,sx,sy in((st['o']+st['R']@[.1,0,0],.15,.24),(np.array([.06,0,0]),.14,.09)):
            for f,cl in((1.0,(36,33,31)),(.85,(28,26,24))):
                a=np.linspace(0,2*np.pi,25)[:-1]; r.poly(np.stack([c0[0]+sx*f*np.cos(a),c0[1]+sy*f*np.sin(a),np.full(24,.0004*(2-f))],1),8,cl)
        s.shelf(r); s.geom(r,st,k,True); return cv2.resize(np.clip(r.rgb,0,255).astype(np.uint8),(S.W_,S.H_),interpolation=cv2.INTER_AREA)
    def shelf(s,r):
        def bx(lo,hi,col):
            V=S.boxv(lo,hi)
            for f in S.FACES:
                X=V[list(f)]; n=shade(X); n=-n if n@(X[0]-r.cam.c)>0 else n; r.poly(X,7,np.array(col)*(.62+.5*max(0,n@LIGHT)))
        bx((.12,-.75,.33),(.36,-.6,.345),(140,165,190)); bx((.2,-.72,.345),(.29,-.63,.43),(40,36,34))
        g=np.random.default_rng(3)
        for i in range(16):
            a=g.uniform(0,6.28); c=np.array([.245,-.675,.44]); d=np.array([np.cos(a)*.06,np.sin(a)*.05,g.uniform(.01,.06)]); n=np.cross(d,[0,0,1]); n=n/np.linalg.norm(n)*.012
            r.poly(np.array([c,c+d*.6+n,c+d,c+d*.6-n]),7,(60,g.uniform(80,115),62))
class Super(S.Raster):
    """raster at ss times the resolution, same field of view"""
    def __init__(s,cam,ss):
        c=S.Cam(cam.M,cam.c,cam.f*ss); super().__init__(c,S.W_*ss,S.H_*ss); s.ss=ss
    def poly(s,X,ident,color=None,tex=None,bias=0.,shade=1.):
        super().poly(X,ident,color,tex,bias,shade)
