"""Scene constants (camera, robot, gripper, mug, tree) and the primitives built from them."""
import numpy as np, cv2
from scipy.spatial import ConvexHull
CAM=np.load(__file__.replace('geom.py','camera.npy'))
F=CAM[6]; LAG=CAM[10]           # focal length (px); robot log leads the video by -LAG frames
R_CAM=cv2.Rodrigues(CAM[:3])[0]; T_CAM=CAM[3:6]
Z0=.0110                        # top of the mat in the robot base frame
# UR5 published DH: a, d, alpha
DH=[(0,.089159,np.pi/2),(-.425,0,0),(-.39225,0,0),(0,.10915,np.pi/2),(0,.09465,-np.pi/2),(0,.0823,0)]
# mug
MUG=dict(Rt=.0424,Rb=.0406,H=.0911,wall=.0022,zt=.0840,X=.0708,w=.016,tt=.004,ts=.004,zm=.047,xm=.068,ze=.014,xe=.048)
# tree: base side, base thickness, trunk side, branches (height, azimuth/90deg, elevation, length), branch radius
TREE=dict(a=.1527,th=.013,tw=.0245,top=.40,r=.0052,br=[(.3045,.99,.406,.090),(.1428,1.05,.48,.100),(.2193,2.,.272,.090),(.143,2.96,.428,.0885),(.38,2,.29,.09),(.3045,2.96,.42,.0885)])
# finger profile (offset from the inner face, z in the flange frame), half width
FINGER=dict(prof=[(0,.100),(0,.235),(.005,.235),(.023,.150),(.019,.100)],hw=.0135)
WHITE=dict(prof=[(0,.085),(0,.106),(.028,.158),(.036,.154),(.037,.125),(.022,.083)],hw=.0155)
BODY=dict(lo=(-.076,-.028,.010),hi=(.076,.028,.080))

def segbox(p,q,t,w):
    p=np.array(p,float);q=np.array(q,float);d=(q-p)/np.linalg.norm(q-p);n=np.array([-d[1],d[0]])
    return np.array([[u[0],y,u[1]] for u in (p+n*t/2,p-n*t/2,q+n*t/2,q-n*t/2) for y in (-w/2,w/2)])
def mug_handle():
    m=MUG;Rr=lambda z:m['Rb']+(m['Rt']-m['Rb'])*z/m['H']
    B=[((Rr(m['zt'])-.001,m['zt']),(m['X']+m['ts']/2,m['zt']),m['tt']),((Rr(m['zm'])-.001,m['zm']),(m['xm'],m['zm']),.003)]
    cf=np.polyfit([m['zt'],m['zm'],m['ze']],[m['X'],m['xm'],m['xe']],2)
    zz=np.linspace(m['zt'],m['ze'],6);xx=np.polyval(cf,zz)
    B+=[((xx[i],zz[i]),(xx[i+1],zz[i+1]),m['ts']) for i in range(5)]
    return B,(xx,zz)

# ---------- triangle meshes for drawing: (V, tris) ----------
def hull(V):
    V=np.asarray(V,float);h=ConvexHull(V);S=h.simplices.copy();c=V.mean(0)
    n=np.cross(V[S[:,1]]-V[S[:,0]],V[S[:,2]]-V[S[:,0]]);f=((V[S[:,0]]-c)*n).sum(1)<0
    S[f]=S[f][:,::-1];return V,S
def box(lo,hi): return hull([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
def cyl(p,q,r0,r1=None,n=20):
    p=np.array(p,float);q=np.array(q,float);r1=r0 if r1 is None else r1;d=(q-p)/np.linalg.norm(q-p)
    u=np.cross(d,[1,0,0] if abs(d[0])<.8 else [0,1,0]);u/=np.linalg.norm(u);v=np.cross(d,u)
    a=np.linspace(0,2*np.pi,n,endpoint=False);c=np.cos(a)[:,None]*u+np.sin(a)[:,None]*v
    return hull(np.r_[p+c*r0,q+c*r1])
TILT=.06   # the loaded fingertips lean this much (rad), measured on the held mug
def prism(prof,hw,sgn=1): return hull([[sgn*x+TILT*(z-.2),y,z] for x,z in prof for y in (-hw,hw)])
def cup(n=36):
    m=MUG;a=np.linspace(0,2*np.pi,n,endpoint=False);c=np.stack([np.cos(a),np.sin(a),0*a],1);w=m['wall']
    rings=[c*[m['Rb']-.007]*1+[0,0,0],c*m['Rb']+[0,0,.007],c*m['Rt']+[0,0,m['H']],c*(m['Rt']-w)+[0,0,m['H']],c*(m['Rb']-w)+[0,0,.007],c*(m['Rb']-.008)+[0,0,.003]]
    V=np.concatenate(rings+[np.array([[0,0,0],[0,0,.003]])]);T=[]
    for k in range(5):
        for i in range(n):
            j=(i+1)%n;A,B,C,D=k*n+i,k*n+j,(k+1)*n+j,(k+1)*n+i;T+=[(A,B,C),(A,C,D)]
    for i in range(n):
        j=(i+1)%n;T+=[(6*n,j,i),(6*n+1,5*n+i,5*n+j)]
    return V,np.array(T)
GREEN=(70,205,140);RIM=(140,235,190);ORANGE=(35,125,250);WHITE_C=(238,238,240);DARK=(66,72,76);BLACK=(34,34,36);SILVER=(178,178,180);GREY=(112,120,122);BLUE=(222,200,165);WOOD=(120,185,225);WOODL=(165,215,238);MAT=(94,96,98);TABLE=(140,92,50)
def drawables():
    """list of (body, name, V, tris, bgr)"""
    L=[]
    add=lambda b,n,m,c:L.append((b,n,m[0],m[1],c))
    # arm: frames are the DH joint bodies of the model
    add('a1','arm',cyl((0,0,.012),(0,0,.03),.075,.075),SILVER);add('a1','arm',cyl((0,0,.03),(0,0,.15),.06),GREY)
    add('a2','arm',cyl((0,0,0),(0,0,.17),.057),GREY);add('a2','arm',cyl((0,0,.17),(0,0,.20),.057,.045),BLUE)
    add('a2','arm',cyl((0,0,.135),(-.425,0,.135),.05),GREY)
    add('a2','arm',cyl((-.425,0,.07),(-.425,0,.185),.055),GREY);add('a2','arm',cyl((-.425,0,.185),(-.425,0,.21),.055,.045),BLUE)
    add('a3','arm',cyl((0,0,.016),(-.392,0,.016),.042,.038),GREY)
    add('a3','arm',cyl((-.392,0,-.045),(-.392,0,.062),.041),GREY);add('a3','arm',cyl((-.392,0,-.045),(-.392,0,-.068),.041,.034),BLUE)
    add('a4','arm',cyl((0,0,.062),(0,0,.155),.041),GREY);add('a4','arm',cyl((0,0,.155),(0,0,.172),.041,.034),BLUE)
    add('a4','arm',cyl((0,0,.10915),(0,.05,.10915),.041),GREY)
    add('a5','arm',cyl((0,0,-.045),(0,0,.045),.041),GREY)
    add('a5','arm',cyl((0,0,.045),(0,0,.09465),.041),GREY)
    add('a5','arm',cyl((0,-.026,.09465),(0,.047,.09465),.041),GREY)
    for a,b,ra,rb in ((-.026,-.045,.044,.043),(-.045,-.057,.043,.035),(-.057,-.063,.035,.018)): add('a5','arm',cyl((0,a,.09465),(0,b,.09465),ra,rb),BLUE)
    add('hand','arm',cyl((0,0,-.036),(0,0,-.033),.0345),BLACK);add('hand','arm',cyl((0,0,-.033),(0,0,0),.0375),SILVER)
    add('hand','arm',box((-.062,-.021,0),(.052,.021,.012)),BLACK)
    add('hand','arm',box(BODY['lo'],BODY['hi']),DARK)
    add('hand','arm',box((.050,.002,-.002),(.066,.010,.024)),(120,160,70));add('hand','arm',box((.050,-.012,-.002),(.066,-.004,.024)),(120,160,70))
    for b,s in (('f1',1),('f2',-1)):
        add(b,'arm',prism(FINGER['prof'],FINGER['hw'],s),ORANGE)
        for y in (-WHITE['hw'],WHITE['hw']):
            P=[[s*(x-.002)-.007,y+e,z] for x,z in WHITE['prof'] for e in (-.0015,.0015)];add(b,'arm',hull(P),WHITE_C)
        add(b,'arm',hull([[s*(x-.002)-.007,y,z] for x,z in ((.020,.083),(.022,.083),(.035,.125),(.037,.125)) for y in (-.0155,.0155)]),WHITE_C)
        o=lambda x:s*(x-.002)-.007
        add(b,'arm',hull([[o(x),y,z] for x,z in ((.035,.125),(.037,.125),(.034,.152),(.036,.152)) for y in (-.0155,.0155)]),WHITE_C)
        add(b,'arm',hull([[o(x),y,z] for x,z in ((.0345,.113),(.0378,.125),(.0368,.147),(.034,.147)) for y in (-.0085,.0085)]),(25,95,205))
        for z in np.arange(.150,.226,.0085):   # ribs of the soft finger
            x=np.interp(z,[.150,.235],[.023,.005]);P=[[s*u+TILT*(z+dz-.2),y,z+dz] for u,dz in ((.002,.001),(.002,.0035),(x-.002,-.004),(x-.002,-.0015)) for y in (-.0138,.0138)]
            if z<.215: add(b,'arm',hull(P),(18,62,150))
    for y in (-.008,.006):
        q=np.array([(.058,y,0),(.066,y,-.05),(.060,y+.01,-.12),(.045,y+.03,-.22),(.03,y+.05,-.34)]);
        for i in range(4): add('hand','cable',cyl(q[i],q[i+1],.0032,n=7),(88,86,84))
    V,T=cup();k=72   # 2 triangles x 36 sides per ring; the third ring is the rim
    add('mug','mug',(V,np.r_[T[:2*k],T[3*k:]]),GREEN);add('mug','mug',(V,T[2*k:3*k]),RIM)
    for p,q,t in mug_handle()[0]: add('mug','mug',hull(segbox(p,q,t,MUG['w'])),GREEN)
    # opening of the handle: counted as mug in the silhouette (as the given masks do), never drawn or simulated
    xx,zz=mug_handle()[1];add('mug','fill',hull([[x,y,z] for x,z in [*zip(xx,zz),(.040,zz[0]),(.040,zz[-1])] for y in (-.002,.002)]),GREEN)
    t=TREE;a,tw=t['a'],t['tw']
    r=.012;pts=[(sx*(a/2-r)+r*np.cos(u),sy*(a/2-r)+r*np.sin(u)) for sx,sy,o in ((1,1,0),(-1,1,1),(-1,-1,2),(1,-1,3)) for u in (o*np.pi/2+np.array([0,.8,1.57]))]
    add('tree','base',hull([[x,y,z] for x,y in pts for z in (0,t['th'])]),WOODL)
    add('tree','trunk',box((-tw/2,-tw/2,t['th']),(tw/2,tw/2,t['top'])),WOOD)
    for p,q in branches(): add('tree','branch',cyl(p,q,t['r'],n=10),WOODL)
    return L
def branches():
    t=TREE;o=[]
    for h,az,el,L in t['br']:
        a=az*np.pi/2;d=np.array([np.cos(a)*np.cos(el),np.sin(a)*np.cos(el),np.sin(el)]);p=np.array([np.cos(a)*t['tw']/2,np.sin(a)*t['tw']/2,h]);o.append((p,p+d*L))
    return o
