"""Camera, arm and scene geometry (fitted to the dev videos), and the software renderer."""
import os,numpy as np,cv2,ctypes
from scipy.spatial import ConvexHull
from kin import fk,q2R,Rz,JAW
HERE=os.path.dirname(os.path.abspath(__file__))
X=np.loadtxt(os.path.join(HERE,'calib.txt'))
LAG=X[58]                 # the video is this many frames behind (-) the joint log
GAIN=1+X[[59,61,62,63,60]]
JOFF=X[9:14].copy();ZF=X[21];YAW=X[22];XW=X[27]
RS,RC,XA,XB=X[54:58];PILYZ=X[48:54].reshape(3,2)
YL,YR,XT,XS,YC=X[23],X[24],X[25],X[26],X[28]
_c,_s=np.cos(YAW),np.sin(YAW)
BOARD=np.array([[_c,-_s,0],[_s,_c,0],[0,0,1.]])      # board axes (x to wall, y, z) in base frame
CAM=(cv2.Rodrigues(X[:3])[0],X[3:6],X[6],X[7],X[8],0)
def project(P,cam=CAM):
    R,t,f,k1,k2=cam[:5];q=(P-t)@R.T;z=np.maximum(q[:,2:],1e-3)
    x=q[:,:2]/z;r=np.minimum((x**2).sum(1,keepdims=True),1.0)
    return np.c_[x*f*(1+k1*r+k2*r*r)+[320,240],q[:,2]]
class Mesh:
    def __init__(s,V,T,col,link,name=''): s.V=np.asarray(V,float);s.T=np.asarray(T,int);s.col=col;s.link=link;s.name=name
def subdiv(V,T,h):
    V=[tuple(v) for v in V];T=[tuple(t) for t in T];out=[];st=T
    V=list(V)
    while st:
        a,b,c=st.pop();P=np.array([V[a],V[b],V[c]]);e=[np.linalg.norm(P[1]-P[0]),np.linalg.norm(P[2]-P[1]),np.linalg.norm(P[0]-P[2])];k=int(np.argmax(e))
        if e[k]<h: out.append((a,b,c));continue
        i,j,l=((a,b,c),(b,c,a),(c,a,b))[k];V.append(tuple((np.array(V[i])+np.array(V[j]))/2));m=len(V)-1
        st+=[(i,m,l),(m,j,l)]
    return np.array(V),np.array(out)
def hull(P,col,link,h=.03,name=''):
    P=np.asarray(P,float);H=ConvexHull(P);T=H.simplices.copy();c=P.mean(0)
    for t in T:
        n=np.cross(P[t[1]]-P[t[0]],P[t[2]]-P[t[0]])
        if n@(P[t[0]]-c)<0:t[1],t[2]=t[2],t[1]
    V,T=subdiv(P,T,h);V=V[T.ravel()];return Mesh(V,np.arange(len(V)).reshape(-1,3),col,link,name)
def box(lo,hi,col,link,h=.03,name=''):
    lo,hi=np.array(lo),np.array(hi);return hull([[ (lo,hi)[i][0],(lo,hi)[j][1],(lo,hi)[k][2]] for i in(0,1) for j in(0,1) for k in(0,1)],col,link,h,name)
def cyl(c,ax,r,l,col,link,n=20,name=''):
    ax=np.array(ax,float);ax/=np.linalg.norm(ax);u=np.cross(ax,[0.3,.5,.81]);u/=np.linalg.norm(u);w=np.cross(ax,u);th=np.linspace(0,2*np.pi,n,endpoint=False)
    ring=np.array([r*(np.cos(t)*u+np.sin(t)*w) for t in th]);return hull(np.r_[ring+c,ring+c+ax*l],col,link,.05,name)
PUR=(255,96,116);PUR2=(246,80,102);BLK=(38,34,30);WHT=(235,235,235);GRN=(72,190,28);GRY=(170,170,170)   # BGR
# --- jaws: outline half width (y') and thickness (x') along the finger; T frame: -z' = to the tip, +x' = to the moving jaw
XCON=-.0165; YC0=.004; ZTIP=-.093; PADZ=-.080
def jaw_pts(s):
    """two convex pieces per jaw (tip pad and blade), in the closed pose; s=-1 fixed, +1 moving"""
    f=lambda a,y0,y1,z:[[XCON+s*d,y+YC0,z] for d in a for y in(y0,y1)]
    tip=f((0,.0035),-.0035,.0025,ZTIP)+f((0,.005),-.0065,.005,ZTIP+.006)+f((0,.007),-.0085,.007,PADZ)
    bl=f((.0012,.007),-.0085,.007,PADZ)+f((.006,.016),-.011,.011,-.055)+f((.010,.022),-.012,.013,-.034)
    return tip,bl
CLOSED=1.35                       # recorded opening at which the pads touch
JAWDEG=1.1
def jaw_T(g):
    """pose of the moving jaw relative to its closed pose, in the T frame (turn about the hinge axis y')"""
    a=np.radians(JAWDEG*(g-CLOSED));c,s=np.cos(-a),np.sin(-a);R=np.array([[c,0,s],[0,1,0],[-s,0,c]]);h=np.array(JAW[0]);return R,h-R@h
def link_frames(j,g):
    """0 base,1 shoulder,2 upper,3 lower,4 wrist,5 hand(T),6 moving jaw"""
    F=fk(np.asarray(j)*GAIN+JOFF);R,p=F[4];T=(R@Rz(-np.pi/2),p);Rj,tj=jaw_T(g)
    return [(np.eye(3),np.zeros(3))]+F[:4]+[T,(T[0]@Rj,T[1]+T[0]@tj)]
def robot_at(rob,t):
    """joints, gripper at video time t (in frames), with the fitted delay"""
    n=np.arange(len(rob['t']));return np.array([np.interp(t+LAG,n,rob['joints'][:,a]) for a in range(5)]),np.interp(t+LAG,n,rob['gripper'])
def arm():
    M=[]
    M.append(box([-.045,-.035,-.02],[.045,.035,.06],PUR,0))
    M.append(box([-.03,-.03,-.055],[.035,.03,.0],PUR,1)); M.append(box([-.045,-.022,-.075],[-.005,.022,-.03],BLK,1))
    Z=.024
    B=lambda lo,hi,c,l:M.append(box([lo[0],lo[1],lo[2]+Z],[hi[0],hi[1],hi[2]+Z],c,l))
    B([-.105,-.02,-.022],[.022,.022,.022],PUR,2); B([-.137,-.05,-.017],[-.09,-.005,.017],PUR,2); B([-.135,-.045,-.0225],[-.09,-.012,.0225],BLK,2)
    B([-.1,-.02,-.02],[.015,.018,.02],PUR,3); B([-.155,-.012,-.019],[-.10,.02,.019],PUR,3); B([-.153,-.008,-.0235],[-.112,.018,.0235],BLK,3)
    B([-.018,-.045,-.018],[.018,.018,.018],PUR,4); B([-.02,-.062,-.020],[.02,-.02,.020],PUR,4)
    M+=hand()
    return M
def hand():
    M=[];T=5
    M.append(box([-.040,-.016,-.036],[-.010,.024,.012],PUR,T,.03,'body'))
    M.append(box([-.010,-.016,-.040],[.018,.008,-.004],BLK,T,.03,'motor')); M.append(cyl([.004,.008,-.026],[0,1,0],.010,.005,GRY,T))
    BL,BR,TL,TR,SD=[X[33+3*i:36+3*i] for i in range(5)];d=SD-BR
    TR=TL+BR-BL
    M.append(hull([BL,BR,TL,TR,BL+d,BR+d,TL+d,TR+d],PUR,T,.02,'mount'))
    M.append(hull([[-.034,.018,-.03],[.0,.018,-.03],[-.034,.018,.004],[.0,.018,.004],TL+d*.9,TR+d*.9,TL*.7+BL*.3+d,TR*.7+BR*.3+d],PUR,T,.03,'neck'))
    e1=BR-BL;e2=TL-BL;up=-d/np.linalg.norm(d);q=lambda a,b,h=0.:BL+a*e1+b*e2+up*h
    M.append(hull([q(a,b,h) for a in(.07,.93) for b in(.06,.90) for h in(-.0005,.0006)],PUR2,T,.02,'recess'))
    for a in(.22,.70): M.append(hull([q(a+x,b,h) for x in(0,.13) for b in(.36,.60) for h in(0,.005)],PUR,T,.02))
    for a in (.0,.93): M.append(hull([q(a+x,b,h) for x in(0,.07) for b in(0,1) for h in(-.001,.003)],PUR,T,.02))
    for b in (.0,.92): M.append(hull([q(a,b+y,h) for a in(0,1) for y in(0,.07) for h in(-.001,.003)],PUR,T,.02))
    c=X[30:33];u=(BR-BL)/np.linalg.norm(BR-BL);v=(BL-TL)/np.linalg.norm(BL-TL);n=np.cross(v,u);n*=np.sign(n@(TL-(TL+d)))
    M.append(hull([c+a*u*.007+b*v*.0035+e*n*.004 for a in(-1,1) for b in(-1,1) for e in(0,1)],WHT,T,.05,'conn'))
    M.append(cyl((BL+BR+TL+TR)/4+d,d,.008,.013,BLK,T,name='lens'))
    for s,l in ((-1,5),(1,6)):
        a,b=jaw_pts(s);M.append(hull(a,PUR,l,.03,'tip'));M.append(hull(b,PUR,l,.03,'blade'))
    M.append(box([-.006,-.013,-.040],[.018,-.009,-.012],PUR,6)); M.append(box([-.006,.009,-.040],[.018,.015,-.012],PUR,6))
    return M
def details():
    """screws and motor horns, only for the pictures"""
    M=[];Z=.024
    for l,x,y in ((2,-.112,-.028),(3,-.135,.005)):
        for z,a in ((Z+.0235,1),(Z-.0235,-1)):
            M.append(cyl([x,y,z],[0,0,a],.0105,.002,GRY,l))
            for k in range(4): M.append(cyl([x+.0065*np.cos(k*np.pi/2),y+.0065*np.sin(k*np.pi/2),z],[0,0,a],.0016,.003,(225,225,225),l,8))
    for x in(-.029,-.021): M.append(cyl([x,.024,-.016],[0,1,0],.0026,.0016,(215,215,215),5,10))
    for z in(-.030,-.018): M.append(cyl([.0085,.015,z],[0,1,0],.0024,.0014,(215,215,215),6,10))
    for s,l in ((-1,5),(1,6)):                       # row of small holes in the jaws
        for z,o in ((-.070,.0075),(-.060,.0105),(-.050,.0130),(-.040,.0155)): M.append(cyl([XCON+s*o*.93,YC0+.0092 if z>-.056 else YC0+.0076,z],[0,1,0],.0009,.0022,(120,30,50),l,8))
    return M
def pillars():
    M=[]
    for y,z in PILYZ:
        for x0,x1,r in ((XA,XB,RC),(XB,XW,RS)):
            th=np.linspace(0,2*np.pi,36,endpoint=False);ns=1+int((x1-x0)/.012)
            V=[[x0+(x1-x0)*i/ns,y+r*np.cos(t),z+r*np.sin(t)] for i in range(ns+1) for t in th];n=36
            T=[t for i in range(ns) for k in range(n) for t in ((i*n+k,i*n+(k+1)%n,(i+1)*n+k),((i+1)*n+k,i*n+(k+1)%n,(i+1)*n+(k+1)%n))]
            T=[(a,c,b) for a,b,c in T]
            m=Mesh(np.array(V)@BOARD.T,T,GRN,0,'pillar');M.append(m)
            V2=[[x0,y,z]]+[[x0,y+r*np.cos(t),z+r*np.sin(t)] for t in th];M.append(Mesh(np.array(V2)@BOARD.T,[(0,(k+1)%n+1,k+1) for k in range(n)],GRN,0,'face'))
    return M
_L=None
def lib():
    global _L
    if _L is None:
        import native;_L=native.load()
    return _L
LIGHT=np.array([-.45,.15,.9]);LIGHT/=np.linalg.norm(LIGHT)
def normals(V,T,flat):
    n=np.cross(V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]]);N=np.zeros_like(V)
    for k in range(3): np.add.at(N,T[:,k],n)
    return N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-15)
def shade(V,T,col,eye,two=False,amb=.45):
    N=normals(V,T,True);v=eye-V;v/=np.linalg.norm(v,axis=1,keepdims=True)
    l=N@LIGHT; 
    if two: s=np.sign((N*v).sum(1));l=l*s
    d=amb+(1-amb)*np.clip(l,0,1)+.12*np.clip((N*v).sum(1),0,1)
    h=LIGHT+v;h/=np.linalg.norm(h,axis=1,keepdims=True);sp=np.clip((N*h).sum(1),0,1)**30*.18
    return np.clip(np.array(col)[None]*d[:,None]+255*sp[:,None],0,255)
class Scene:
    """z-buffer picture of a list of (V,T,label,vertex colours)"""
    def __init__(s,W=640,H=480,bg=None): s.W,s.H=W,H;s.z=np.full(W*H,1e9,np.float32);s.i=np.zeros(W*H,np.int32);s.c=np.zeros(W*H*3,np.float32) if bg is None else bg.astype(np.float32).ravel().copy()
    def add(s,V,T,lab,C=None,cam=CAM,sc=1):
        P=project(V,cam);P[:,:2]*=sc;T=np.ascontiguousarray(T,np.int32);P=np.ascontiguousarray(P,np.float64);ids=np.full(len(T),lab,np.int32)
        C=None if C is None else np.ascontiguousarray(C,np.float32);p=lambda a:None if a is None else a.ctypes.data_as(ctypes.c_void_p)
        lib().raster(s.W,s.H,len(T),p(P),p(T),p(ids),p(C),p(s.z),p(s.i),None if C is None else p(s.c))
    def label(s): return s.i.reshape(s.H,s.W)
    def rgb(s): return np.clip(s.c.reshape(s.H,s.W,3),0,255).astype(np.uint8)
_A=arm();_P=pillars();_D=details()
def add_static(S,lab=2,cam=CAM,col=False,sc=1):
    for m in _P: S.add(m.V,m.T,lab,shade(m.V,m.T,m.col,cam[1]) if col else None,cam,sc)
def add_arm(S,j,g,lab=3,cam=CAM,col=False,sc=1):
    F=link_frames(j,g)
    for m in (_A+_D if col else _A):
        R,p=F[m.link];V=m.V@R.T+p;S.add(V,m.T,lab,shade(V,m.T,m.col,cam[1]) if col else None,cam,sc)
