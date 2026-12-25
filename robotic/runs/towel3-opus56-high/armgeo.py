"""Visual geometry of the two arms, built from simple primitives in zero-configuration coordinates (m)."""
import numpy as np
Z6=.164
BLACK,WHITE,SILVER,RUBBER,PEACH,LED,GREY=range(7)
def _hull(v):
    from scipy.spatial import ConvexHull
    v=np.asarray(v,float);h=ConvexHull(v);c=v.mean(0);F=h.simplices.copy();n=np.cross(v[F[:,1]]-v[F[:,0]],v[F[:,2]]-v[F[:,0]]);f=np.einsum('ij,ij->i',n,v[F[:,0]]-c)<0;F[f]=F[f][:,::-1];return v,F
def _sub(v,F,m):
    """subdivide until edges are shorter than m (lens distortion, near camera)"""
    v=list(map(tuple,v));out=[];st=[tuple(f) for f in F]
    v=[np.array(p) for p in v]
    while st:
        a,b,c=st.pop();e=[np.linalg.norm(v[a]-v[b]),np.linalg.norm(v[b]-v[c]),np.linalg.norm(v[c]-v[a])];k=int(np.argmax(e))
        if e[k]<m:out.append((a,b,c));continue
        a,b,c=[(a,b,c),(b,c,a),(c,a,b)][k];v.append((v[a]+v[b])/2);d=len(v)-1;st+=[(a,d,c),(d,b,c)]
    return np.array(v),np.array(out)
def box(x0,x1,y0,y1,z0,z1,b=.004):
    """box with chamfered edges"""
    P=[]
    for sx,X,x in((1,x0,x0+b),(-1,x1,x1-b)):
        for Y,y in((y0,y0+b),(y1,y1-b)):
            for Z,z in((z0,z0+b),(z1,z1-b)):P+=[(X,y,z),(x,Y,z),(x,y,Z)]
    return _hull(P)
def cyl(p,q,r,n=20,r2=None,b=.003):
    p,q=np.array(p,float),np.array(q,float);d=q-p;L=np.linalg.norm(d);d/=L;u=np.cross(d,[1,0,0] if abs(d[0])<.8 else [0,1,0]);u/=np.linalg.norm(u);w=np.cross(d,u);r2=r if r2 is None else r2;t=np.arange(n)*2*np.pi/n;C=np.cos(t)[:,None]*u+np.sin(t)[:,None]*w
    return _hull(np.vstack([p+C*(r-b),p+d*b+C*r,q-d*b+C*r2,q+C*(r2-b)]))
def tube(P,r,n=8,m=40):
    """cable along a smooth curve through P"""
    from scipy.interpolate import CubicSpline
    P=np.array(P,float);s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];c=CubicSpline(s,P);u=np.linspace(0,s[-1],m);C=c(u);D=c(u,1);D/=np.linalg.norm(D,axis=1)[:,None]
    a=np.array([.3,.5,.81]);v=[];F=[]
    for i in range(m):
        a=a-D[i]*(a@D[i]);a/=np.linalg.norm(a);b=np.cross(D[i],a);t=np.arange(n)*2*np.pi/n;v.append(C[i]+r*(np.cos(t)[:,None]*a+np.sin(t)[:,None]*b))
    for i in range(m-1):
        for k in range(n):a0,a1,b0,b1=i*n+k,i*n+(k+1)%n,(i+1)*n+k,(i+1)*n+(k+1)%n;F+=[(a0,a1,b1),(a0,b1,b0)]
    return np.vstack(v),np.array(F)
def prism(poly,y0,y1,b=0):
    """convex polygon in x-z extruded along y"""
    return _hull([(x,y,z) for x,z in poly for y in(y0,y1)])
# drawn jaws, fitted to silhouettes in the dev videos: tip x, half height tip up/down, base up/down, middle x, middle up/down,
# width tip/middle/base, end block x, width, z0, z1, size of the opening
VJAW=[0.2549, 0.005, 0.0113, 0.0305, 0.0411, 0.2186, 0.0162, 0.0317, 0.0094, 0.0141, 0.0204, 0.1863, 0.0102, -0.0386, 0.032, 0.5876]
def jaws(p):
    """open wedge frame per jaw: outline base-middle-tip as two bars, base plate and end block"""
    o=[];tip,tu,td,bu,bd,xm,mu,md,wt,wm,wb,mx,mw,mz0,mz1,ho=p;X=[.187,xm,tip];up=[bu,mu,tu];dn=[-bd,-md,-td];w=[wb,wm,wt];ce=[(a+b)/2 for a,b in zip(up,dn)]
    for sg in(1,-1):
        A=lambda g:o.append((6,sg,BLACK,*_sub(*g,.05)))
        for e in(up,dn):
            v=np.array([q for x,a,c,ww in zip(X,e,ce,w) for z in(a,c+(a-c)*ho*(x!=tip)) for q in((x,0,z),(x-.002*(x==tip),sg*ww,z))])+[0,0,Z6]
            A(_hull(v[:8]));A(_hull(v[4:]))
        A(_hull([(x,sg*y,z*(1 if x<.19 else .93)+Z6) for x in(.187,.200) for y in(0,wb) for z in(bu,-bd)]));A(box(.158,mx,min(0,sg*mw),max(0,sg*mw),Z6+mz0,Z6+mz1,.002))
    return o
def parts():
    """list of (link, jaw sign or 0, material, vertices, faces)"""
    z=Z6;o=[]
    def A(l,m,g,sg=0,sub=.05):v,F=_sub(*g,sub);o.append((l,sg,m,v,F))
    # base and shoulder
    A(0,BLACK,box(-.075,.045,-.05,.05,-.03,.045));A(1,BLACK,cyl((0,0,.045),(0,0,.075),.045))
    A(1,WHITE,box(-.03,.055,-.036,.036,.06,.10))
    A(1,BLACK,cyl((.02,-.055,.104),(.02,.055,.104),.036))
    # upper arm
    A(2,WHITE,box(-.20,.01,-.028,.028,.078,.134,.012));A(2,BLACK,box(-.262,-.185,-.044,.044,.074,.134,.014));A(2,BLACK,cyl((-.244,-.033,.104),(-.244,.033,.104),.034))
    # elbow covers (two oval plates) and fore arm
    for y0,y1 in((-.047,-.030),(.030,.047)):
        c=np.arange(24)*np.pi/12;A(3,BLACK,_hull([(-.244+.034*np.cos(t),y,.106+.034*np.sin(t)) for t in c for y in(y0,y1)]+[(-.240+.036*np.cos(t),y,.166+.036*np.sin(t)) for t in c for y in(y0,y1)]))
    A(3,WHITE,_hull([(x,s*(.029-c),z+d) for s in(1,-1) for x,z0,z1 in((-.250,.146,.196),(-.17,.146,.197),(-.015,.141,.192)) for z,d,c in((z0,0,.008),(z0,.008,0),(z1,-.008,0),(z1,0,.008))]))
    A(4,BLACK,cyl((.001,-.034,z),(.001,.034,z),.030));A(4,BLACK,box(.01,.07,-.028,.028,z-.033,z+.02))
    A(4,BLACK,box(.045,.098,-.028,.028,z+.0,z+.098))
    A(5,BLACK,cyl((.075,0,z-.036),(.075,0,z+.022),.029));A(5,BLACK,cyl((.08,0,z),(.130,0,z),.031))
    A(6,BLACK,box(.128,.152,-.052,.052,z-.030,z+.024));A(6,BLACK,box(.13,.178,-.030,.030,z-.030,z+.018))
    # camera bracket and camera (link 7: frame of the bracket, see render.py)
    A(7,BLACK,box(.126,.152,-.026,.026,z+.015,z+.093));A(7,SILVER,box(.150,.178,-.022,.022,z+.048,z+.095));A(7,PEACH,box(.177,.180,-.019,.019,z+.050,z+.089,.001))
    o+=jaws(VJAW)
    return o
