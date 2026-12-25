"""Draws the simulated scene: camera.mp4 (recorded view) and novel.mp4 (other viewpoint). Pure numpy/cv2.
Everything is one 3D scene; the static background (table, tape, curtain) is taken from first.png with the robot,
the block and their reflections removed, and laid on the table plane and the curtain plane."""
import numpy as np, cv2, subprocess
from view import REC,LIP,Camera,Buffer,look_at,hex_tris,qrot,box_tris
import physics
L=np.array([-.42,-.47,1.]); L/=np.linalg.norm(L)                 # main light
YB=.098                                                          # table back edge / curtain
# ---------- meshes: (vertices per triangle (n,3,3), normals (n,3,3), material) ----------
WHITE,SILVER,DARK,PLATE,BOLT,HOLE,BLOCK=range(7)
#               colour BGR            ambient diffuse specular
MAT={WHITE:((250,254,253),.72,.55,.0),SILVER:((236,232,226),.42,.55,.35),DARK:((40,37,34),.62,.38,.05),PLATE:((205,205,200),.55,.35,.1),
     BOLT:((196,196,190),.6,.4,.2),HOLE:((70,70,72),.8,.2,0.)}
def flat(T): n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); n/=np.linalg.norm(n,axis=1)[:,None]+1e-12; return np.repeat(n[:,None],3,1)
def grid(P,N):
    a,b=P.shape[:2]; f=lambda X:np.concatenate([np.stack([X[:-1,:-1],X[1:,:-1],X[1:,1:]],2).reshape(-1,3,3),np.stack([X[:-1,:-1],X[1:,1:],X[:-1,1:]],2).reshape(-1,3,3)])
    return f(P),f(N)
def frame(d):
    d=d/np.linalg.norm(d); a=np.cross(d,[0,0,1.] if abs(d[2])<.9 else [1.,0,0]); a/=np.linalg.norm(a); return d,a,np.cross(d,a)
def tube(path,rad,n=20,caps=True):
    """round tube along a smooth path with changing radius"""
    path=np.asarray(path,float); rad=np.broadcast_to(rad,len(path)); t=np.gradient(path,axis=0); t/=np.linalg.norm(t,axis=1)[:,None]
    a=frame(t[0])[1]; P=[];N=[]; w=np.linspace(0,2*np.pi,n+1)
    for p,r,d in zip(path,rad,t):
        a=a-d*(a@d); a/=np.linalg.norm(a); b=np.cross(d,a); m=np.cos(w)[:,None]*a+np.sin(w)[:,None]*b; P.append(p+r*m); N.append(m)
    if caps:
        for e,s in ((0,-1),(-1,1)):
            P.insert(0 if e==0 else len(P),np.repeat(path[e][None],n+1,0)); N.insert(0 if e==0 else len(N),np.repeat((s*t[e])[None],n+1,0))
    return grid(np.array(P),np.array(N))
def ball(c,r,n=12):
    a=np.linspace(0,np.pi,n+1);b=np.linspace(0,2*np.pi,2*n+1); N=np.stack([np.sin(a)[:,None]*np.cos(b),np.sin(a)[:,None]*np.sin(b),np.cos(a)[:,None]*np.ones_like(b)],-1); return grid(np.asarray(c)+r*N,N)
def curve(pts,n=24):
    from scipy.interpolate import CubicSpline
    pts=np.asarray(pts,float); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]; return CubicSpline(s,pts,axis=0)(np.linspace(0,s[-1],n))

# outline of the white gripper cover (x,z), traced in the stabilised gripper view
COVER=np.array([(-34,57),(-39,50),(-44,30),(-50,2),(-51.5,-20),(-51.2,-36),(-49.5,-47),(-46,-53),(-40,-56.3),(-20,-57.6),(4,-58),(28,-57.4),(44,-56),(49.5,-52.5),(52.6,-46),(54,-34),(54.4,-20),(53.2,2),(49.4,30),(46,50),(41,57)])*1e-3*.985+[0,.0067]
CY=.0115                                                         # depth of the tool axis
def cover():
    x0=COVER.mean(0); y0,y1=-.015,.040; e=.005; ins=x0+(COVER-x0)*(1-e/.05)
    rings=[(ins,y0),(x0+(COVER-x0)*(1-e*.4/.05),y0+e*.35),(COVER,y0+e*1.2),(COVER,y1-e),(ins,y1)]
    back=lambda r,i:(.024*np.clip((r[:,1]-.018)/.045,0,1)**1.4 if i<3 else 0)
    P=np.array([np.c_[r[:,0],np.full(len(r),y)+back(r,i),r[:,1]] for i,(r,y) in enumerate(rings)]); P=np.concatenate([P,P[:,:1]],1); c=np.r_[x0[0],0,x0[1]]
    N=P-c; N[...,1]=0; N/=np.linalg.norm(N,axis=-1)[...,None]
    T,Nn=grid(P[2:4],N[2:4]); out=[(T,Nn)]
    f=np.array([0,-1.,0])
    for a,b,na,nb in ((0,1,f,.75*f+0),(1,2,None,None)):
        nA=np.broadcast_to(f,P[0].shape) if a==0 else (N[1]+f); nB=(N[1]+f) if b==1 else N[2]
        nn=np.stack([nA/np.linalg.norm(nA,axis=-1)[...,None],nB/np.linalg.norm(nB,axis=-1)[...,None]]); out.append(grid(P[[a,b]],nn))
    for k,s in ((0,-1),(4,1)):
        cc=np.r_[x0[0],rings[k][1],-.005]; T=np.array([(cc,P[k,j],P[k,j+1]) for j in range(len(COVER))]); out.append((T,np.broadcast_to([0,s,0],T.shape).astype(float)))
    b=grid(P[3:5],np.stack([N[3],N[3]*.3+[0,1,0]])); out.append(b)
    return np.concatenate([o[0] for o in out]),np.concatenate([o[1] for o in out])
def disk(c,r,d,n=10):
    d,a,b=frame(np.asarray(d,float)); w=np.linspace(0,2*np.pi,n+1); R=np.asarray(c)+r*(np.cos(w)[:,None]*a+np.sin(w)[:,None]*b); T=np.array([(c,R[i],R[i+1]) for i in range(n)]); return T,np.broadcast_to(d,T.shape).astype(float)
def z_tool(z): return z*.985+.0067
def tool_parts():
    """parts fixed to the tool, in the gripper frame"""
    X=.0035; c=lambda z:np.array([X,CY,z*.985+.0105]); G=[]
    G.append((cover(),WHITE))
    for x,z in ((-34,19.6),(-42.4,2),(-41.6,-34),(32.8,18.8),(39,.4),(39,-33)): G.append((disk((x*.985e-3,-.0153,z_tool(z*1e-3)),.0013,(0,-1,0)),HOLE))
    G.append((tube([c(.0425),c(.0465)],.0345),DARK))
    G.append((tube([c(.0465),c(.0705)],.0365,28),SILVER)); G.append((tube([c(.0705),c(.0722)],.0358,28),DARK)); G.append((tube([c(.0722),c(.108)],.0365,28),SILVER))
    k=c(.0705); G.append((tube([k+[-.034,-.012,0],k+[-.043,-.013,0]],.0035,10),SILVER)); G.append((tube([k+[-.043,-.013,0],k+[-.047,-.0132,0]],.0055,10),SILVER)); G.append((tube([k+[-.047,-.013,0],k+[-.060,-.0135,0]],.002,8),DARK))
    G.append((ball(c(.0785)+[.008,-.0355,0],.0032,6),BOLT))
    G.append((tube([(-.045,.0,.034),(-.057,.0,.034)],.0014,8),HOLE))
    return G
def finger_parts(P):
    """right finger and its link at opening-independent coordinates (inner pad face x=0, tip z=0)"""
    G=[]; a,b=P['yv'],P['yf']+P['yl']; tp=P['tp']; ft=P['ft']; s=P['sb']
    def slab(q,y0,y1):
        q=np.array(q); n=len(q); A=np.c_[q[:,0],np.full(n,y0),q[:,1]]; B=np.c_[q[:,0],np.full(n,y1),q[:,1]]; T=[]
        for i in range(1,n-1): T+=[(A[0],A[i],A[i+1]),(B[0],B[i+1],B[i])]
        for i in range(n): j=(i+1)%n; T+=[(A[i],B[i],B[j]),(A[i],B[j],A[j])]
        return np.array(T)
    T=slab([(0,0),(tp,0),(tp,.041),(tp*.6,.047),(0,.044)],a,b); G.append((T,PLATE)); G.append((slab([(-LIP,0),(tp,0),(tp,.040),(tp*.5,.043),(-LIP,.036)],a,a+.004),PLATE))
    T=slab([(tp,.001),(ft,.001),(ft+.001,.044),(ft+.017,.058),(ft+.017,.068),(ft+.006,.066),(tp,.050)],a+s,b-.003); G.append((T,DARK))
    return G
BO,BI=(.0245,.0635),(.0098,.0463)      # outer and inner bolt relative to the pad face and the tip
def link_parts(P,sx,xf,z,g):
    """side link of the four-bar and the two bolts"""
    G=[]; y0=P['yv']+P['sb']; Y=(y0,P['yf']+P['yl']-.003); bo=np.array([sx*(abs(xf)+BO[0]),z+BO[1]]); bi=np.array([sx*(abs(xf)+BI[0]),z+BI[1]])
    t=physics.theta(g); pv=bo-np.array([sx*(.035465*np.cos(t)-.042039*np.sin(t)),-(.035465*np.sin(t)+.042039*np.cos(t))])
    d=bo-pv; n=np.array([d[1],-d[0]])/np.linalg.norm(d); n=n if n[0]*sx>0 else -n; e=d/np.linalg.norm(d)
    q=np.array([pv-e*.008,pv+n*.012+e*.004,pv+n*.017+d*.55,bo+n*.008,bo+e*.008,bo-n*.007,pv-n*.007])
    A=np.c_[q[:,0],np.full(7,Y[0]),q[:,1]]; B=np.c_[q[:,0],np.full(7,Y[1]),q[:,1]]; T=[]
    for i in range(1,6): T+=[(A[0],A[i],A[i+1]),(B[0],B[i+1],B[i])]
    for i in range(7): j=(i+1)%7; T+=[(A[i],B[i],B[j]),(A[i],B[j],A[j])]
    G.append((np.array(T),DARK))
    r=np.array([q[1],q[2],q[2]+n*.0012,q[1]+n*.0012]); R=np.c_[r[:,0],np.full(4,Y[0]-.0005),r[:,1]]; G.append((np.array([(R[0],R[1],R[2]),(R[0],R[2],R[3])]),PLATE))
    for b in (bo,bi): G.append((ball((b[0],y0-.0015,b[1]),.0032,6),BOLT))
    return G
def arm_parts(X):
    """white xArm links; the joint angles come from inverse kinematics of the tool position"""
    base=np.array([.0035,CY,-.127]); fl=np.array([X[0]+.0035,X[1]+CY,X[2]+z_tool(.108)]); e=fl-base; e[2]=0; rr=np.linalg.norm(e); e/=rr; up=np.array([0,0,1.])
    W=fl+up*.032-e*.094; S=base+up*.267; r=(W-S)@e; z=(W-S)@up; l1,l2=.28949,np.hypot(.3425,.0775); d=min(np.hypot(r,z),l1+l2-1e-4); a=(l1*l1-l2*l2+d*d)/(2*d); h=np.sqrt(max(l1*l1-a*a,0))
    u=np.array([r,z])/np.hypot(r,z); E2=u*a+np.array([-u[1],u[0]])*h; E=S+e*E2[0]+up*E2[1]
    v=np.array([E2[0]-r,E2[1]-z]); v/=np.linalg.norm(v); al=-np.arctan2(.0775,.3425); v=np.array([v[0]*np.cos(al)-v[1]*np.sin(al),v[0]*np.sin(al)+v[1]*np.cos(al)]); f=e*v[0]+up*v[1]; K=W+f*.3425
    G=[]; top=fl+up*.050
    # wrist housing: upright cylinder with a rounded top, blending into the joint towards the arm
    G.append((tube([fl-up*.001,fl+up*.030,top,top+up*.012,top+up*.021,top+up*.025],[.0375,.0385,.0385,.036,.027,.012],28),WHITE))
    G.append((tube(curve([fl+up*.043,fl+up*.046-e*.028,W+up*.006+e*.020,W-e*.004],14),np.linspace(.035,.043,14),24),WHITE))
    m=fl+up*.0445-e*.046; G.append((tube([m,m-e*.0016-up*.0004],.0388,28,False),SILVER))
    G.append((ball(W,.0465,16),WHITE)); G.append((tube([W,W+f*.05,W+f*.15,W+f*.28,K],[.0462,.0455,.040,.041,.050],24),WHITE))
    G.append((ball(K,.054,14),WHITE)); G.append((tube([K,E],.052,20),WHITE)); G.append((ball(E,.054,14),WHITE)); G.append((tube([E,S],[.052,.056],20),WHITE)); G.append((ball(S,.058,14),WHITE)); G.append((tube([S,base],[.056,.062],24),WHITE)); G.append((tube([base+up*.02,base],.080,24),SILVER))
    return G
def norm(G):
    out=[]
    for g,m in G:
        T,N=g if isinstance(g,tuple) else (g,flat(g)); out.append((np.asarray(T,float),np.asarray(N,float),m))
    return out
class Scene:
    def __init__(s,img,mask,P,HV,row0):
        s.P=P;s.HV=HV; s.tool=norm(tool_parts()); s.fin=norm(finger_parts(P)); s.block_cols(img,row0); s.background(img,mask,row0)
    # ---- moving bodies ----
    def bodies(s,row):
        X=row[7:10]; out=[(T+X,N,m) for T,N,m in s.tool]; g=row[13]
        for sx,xf,z in ((-1,row[10],row[12]),(1,row[11],row[14])):
            x=abs(xf)+s.P['inset']; F=np.array([sx,1,1.])
            out+=[(T*F+[sx*x,0,z]+X,N*F,m) for T,N,m in s.fin]
            out+=[(T+X,N,m) for T,N,m in norm(link_parts(s.P,sx,x,z,g))]
        return out+norm(arm_parts(X))
    def block(s,row):
        V=s.HV@qrot(row[3:7]).T+row[:3]; T,F=hex_tris(V); return V,T,F
    def buffer(s,cam,row,ss,mirror=False,only=None):
        T=[];N=[];M=[]; fl=np.array([1,1,-1.]); z2=np.array([0,0,2*s.P['z0']])
        for t,n,m in s.bodies(row): T.append(t);N.append(n);M.append(np.full(len(t),m))
        V,t,F=s.block(row); T.append(t);N.append(flat(t)); M.append(100+F)
        T=np.concatenate(T);N=np.concatenate(N);M=np.concatenate(M)
        c=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); flip=(c*N.sum(1)).sum(1)<0           # same winding everywhere
        W=T*fl+z2 if mirror else T
        b=Buffer(cam,ss); b.tris(W,np.arange(len(T))); return b,T,N,M,V
    # ---- shadows: does a ray to the light meet the gripper cover or the block? ----
    def shadow(s,p,row,V,skip_block=False,n=9):
        X=row[7:10]; out=np.zeros(len(p)); C=V.mean(0); R=qrot(row[3:7]); a=s.P['w']/2; nn=[R@np.array([np.cos(q),np.sin(q),0]) for q in np.arange(6)*np.pi/3]+[R[:,2],-R[:,2]]; dd=[a]*6+[s.P['h']/2]*2
        rng=np.random.default_rng(1); J=rng.normal(0,.085,(n,3)); J[0]=0
        lo=np.array([[-.050,-.015,-.050],[-.034,-.023,.036],[-.034,-.023,.11]])+X; hi=np.array([[.053,.040,.063],[.041,.046,.11],[.041,.046,.185]])+X
        for j in J:
            d=L+j; d=d/np.linalg.norm(d); hit=np.zeros(len(p),bool)
            for l,h in zip(lo,hi):
                with np.errstate(divide='ignore',invalid='ignore'): t0=(l-p)/d; t1=(h-p)/d
                a0=np.minimum(t0,t1).max(1); a1=np.maximum(t0,t1).min(1); hit|=(a1>np.maximum(a0,1e-4))
            if not skip_block:
                t0=np.full(len(p),1e-4); t1=np.full(len(p),9.)
                for q,w in zip(nn,dd):
                    den=d@q; num=w-(p-C)@q
                    if den>1e-9: t1=np.minimum(t1,num/den)
                    elif den<-1e-9: t0=np.maximum(t0,num/den)
                    else: t1=np.where(num<0,-1,t1)
                hit|=t1>t0
            out+=hit
        return out/n
    # ---- first.png -> block colours and clean background ----
    def block_cols(s,img,row):
        b=Buffer(REC,2); V,T,F=s.block(row); b.tris(T,F); I=cv2.resize(cv2.GaussianBlur(img,(0,0),.4),None,fx=2,fy=2,interpolation=cv2.INTER_LINEAR).astype(float); s.sx={}
        for f in set(b.id[b.id>=0].tolist()):
            m=cv2.erode((b.id==f).astype(np.uint8),np.ones((5,5)))>0
            if m.sum()>25: s.sx[f]=np.median(I[m],0)
        side=[(flat(T[F==f])[0,0],c) for f,c in s.sx.items() if f<6]
        s.top=s.sx.get(6,np.array([90,140,255.])); s.side=np.mean([c for _,c in side],0) if side else np.array([35,50,235.])
    def background(s,img,mask,row):
        I=img.astype(np.float32); n=224; z0=s.P['z0']
        b,T,N,M,V=s.buffer(REC,row,1); rob=(b.id>=0).astype(np.uint8); bm,*_=s.buffer(REC,row,1,mirror=True); ref=(bm.id>=0).astype(np.uint8)
        v,u=np.mgrid[0:n,0:n]; edge=REC.project(np.array([[.1,YB,z0],[.7,YB,z0]]))[:,:2]; ey=edge[0,1]+(u-edge[0,0])*(edge[1,1]-edge[0,1])/(edge[1,0]-edge[0,0]); s.table=v>=ey
        hole=cv2.dilate(rob|(mask.astype(np.uint8)),np.ones((9,9)))|((cv2.dilate(ref,np.ones((25,25)))>0)&s.table).astype(np.uint8)
        bright=(I.min(2)>95)&~s.table; hole|=cv2.dilate(bright.astype(np.uint8),np.ones((11,11)))*(~s.table).astype(np.uint8)
        far=cv2.dilate(rob,np.ones((3,3)))==0; blue0=(I[...,0]>I[...,2]+45)&(far|s.table); tb=np.zeros((n,n),bool); tb[104:124,30:66]=1
        red=(I[...,2]>I[...,0]+18)&s.table; hole=(hole>0)|(cv2.dilate(red.astype(np.uint8),np.ones((5,5)))>0)
        blue=(cv2.dilate(blue0.astype(np.uint8),np.ones((3,3)))>0)&~tb; hole=(hole&~blue)|(tb&s.table)
        # fill each region (curtain, table) smoothly from its own known pixels
        out=I.copy(); rng=np.random.default_rng(0); bl5=cv2.dilate(blue.astype(np.uint8),np.ones((5,5)))>0
        for reg in (s.table,~s.table):
            ok=(reg&~hole&~bl5).astype(np.float32); acc=np.zeros((n,n,3)); w=np.zeros((n,n))
            for sg,k in ((4,1.),(10,.05),(25,.002),(70,1e-5)):
                g=cv2.GaussianBlur(ok,(0,0),sg); a=cv2.GaussianBlur(I*ok[...,None],(0,0),sg); acc+=k*a; w+=k*g
            fill=acc/np.maximum(w,1e-12)[...,None]+rng.normal(0,.6,(n,n,1)); al=cv2.GaussianBlur((hole&reg).astype(np.float32),(0,0),1.2); al=np.clip(al*2,0,1)*reg*~blue0
            al[(hole&reg)&~bl5]=1; out=out*(1-al[...,None])+fill*al[...,None]
        # tape mark at the back, which the resting gripper partly hides
        vis=blue0&tb&(cv2.erode(blue0.astype(np.uint8),np.ones((3,3)))>0); col=np.median(I[vis],0) if vis.sum()>8 else np.array([190,135,20.])
        big=cv2.resize(out,None,fx=4,fy=4,interpolation=cv2.INTER_LINEAR); q=np.array([(37,117),(55,108.8),(60,111),(41,119.6)])
        cv2.fillConvexPoly(big,np.round((q+.1)*4*16).astype(np.int32),col.tolist(),cv2.LINE_AA,4); t=cv2.resize(big,(n,n),interpolation=cv2.INTER_AREA); out[tb]=t[tb]
        s.plate=np.clip(out,0,255)
    # ---- colours of a pixel buffer ----
    def shade(s,b,T,N,M,V,row,cam):
        h,w=b.id.shape; out=np.zeros((h,w,3)); ys,xs=np.nonzero(b.id>=0); k=b.id[ys,xs]; uv=b.bc[ys,xs].astype(float); bc=np.c_[1-uv.sum(1),uv]
        p=np.einsum('nk,nkj->nj',bc/cam.project(T[k])[...,2],T[k])/(b.iz[ys,xs][:,None]) if len(k) else np.zeros((0,3))
        nr=np.einsum('nk,nkj->nj',bc,N[k]); nr/=np.linalg.norm(nr,axis=1)[:,None]+1e-9; vd=cam.pos-p; vd/=np.linalg.norm(vd,axis=1)[:,None]; m=M[k]
        col=np.zeros((len(k),3)); isb=m>=100
        for q,(c,am,di,sp) in MAT.items():
            a=m==q
            if not a.any(): continue
            lam=np.clip(nr[a]@L,0,1); face=np.clip((nr[a]*vd[a]).sum(1),0,1); hv=L+vd[a]; hv/=np.linalg.norm(hv,axis=1)[:,None]; spc=np.clip((nr[a]*hv).sum(1),0,1)**30
            if q==WHITE: I=np.clip(.80+.22*face+.25*lam+.06*nr[a][:,2],0,1.05)
            elif q==SILVER: a_=np.arctan2(nr[a][:,0],-nr[a][:,1]); I=.60+.30*face**1.5+.10*np.cos(a_*7+1.)*face+.08*lam+.2*spc+.16*np.exp(-((a_+.12)/.16)**2)
            else: I=am+di*(.5*lam+.5*face)+sp*spc*3
            col[a]=np.array(c)*I[:,None]
        if isb.any():
            f=m[isb]-100; pb=p[isb]; nb=nr[isb]; sh=s.shadow(pb+nb*2e-4,row,V,skip_block=True); up=np.clip(nb[:,2],0,1)[:,None]; bc_=s.side*(1-up)+s.top*up
            lit=.86+.14*np.clip(nb@L,0,1)/.6; lit=np.where(up[:,0]>.5,1,lit); dn=np.clip(-nb[:,2],0,1); shs=np.where(up[:,0]>.5,0,sh)[:,None]; bc_=bc_*(1-shs*np.array([.15,.24,.0])); sh=np.where(up[:,0]>.5,sh,0)[:,None]
            col[isb]=bc_*lit[:,None]*(1-.6*dn[:,None])*(1-sh)+sh*np.array([30,26,165.])
        out[ys,xs]=np.clip(col,0,255); return out
    def static(s,cam,ss):
        """background seen by any camera: table plane, curtain plane, both textured from the clean first frame"""
        n=cam.n*ss; v,u=np.mgrid[0:n,0:n]; uu=(u+.5)/ss-.5; vv=(v+.5)/ss-.5; d=cam.ray(uu,vv); o=cam.pos; z0=s.P['z0']
        with np.errstate(divide='ignore',invalid='ignore'): tt=np.where(d[...,2]<-1e-6,(z0-o[2])/d[...,2],1e9); tc=np.where(d[...,1]>1e-6,(YB-o[1])/d[...,1],1e9)
        tab=tt<=tc; t=np.minimum(np.minimum(tt,tc),50.); X=o+d*t[...,None]; q=REC.project(X); m=q[...,:2].astype(np.float32)
        ey=REC.project(np.array([[.4,YB,z0]]))[0,1]
        if cam is REC: C=cv2.remap(s.plate.astype(np.float32),m[...,0],m[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        else:
            mu=np.clip(m,1.5,221.5); mu[...,1]=np.where(tab,np.maximum(mu[...,1],ey+2),np.minimum(mu[...,1],ey-2)); C=cv2.remap(s.plate.astype(np.float32),mu[...,0],mu[...,1],cv2.INTER_LINEAR)
            far=np.linalg.norm(mu-m,axis=-1)+np.where(q[...,2]<.05,1e3,0); a=np.clip(far/45,0,1)[...,None]; ok=s.table; base=np.where(tab[...,None],np.median(s.plate[ok],0),np.median(s.plate[~ok],0))
            C=C*(1-a)+base*a; C=np.where((far>4)[...,None],cv2.GaussianBlur(C,(0,0),3*ss),C)
        return np.clip(C,0,255),X,tab
    def frame(s,cam,row,ss,st):
        C,X,tab=st; C=C.astype(np.float32).copy(); b,T,N,M,V=s.buffer(cam,row,ss); col=s.shade(b,T,N,M,V,row,cam)
        # shadow on the table (and curtain foot), computed on a coarse grid
        r=2*ss; Xs=X[r//2::r,r//2::r]; ts=tab[r//2::r,r//2::r]; sh=np.zeros(ts.shape); near=ts&(np.linalg.norm(Xs-(row[7:10]*[1,1,0]+[0,0,s.P['z0']]),axis=-1)<.6)
        if near.any(): sh[near]=s.shadow(Xs[near]+[0,0,2e-4],row,V)
        sh=cv2.GaussianBlur(cv2.resize(sh.astype(np.float32),(C.shape[1],C.shape[0]),interpolation=cv2.INTER_LINEAR),(0,0),1.0*ss); C*=(1-.52*sh*tab)[...,None]
        # glossy table: blurred mirror image, weaker and softer with height
        bm,Tm,Nm,Mm,Vm=s.buffer(cam,row,1 if ss<2 else 2,mirror=True); rs=bm.id.shape[0]; cm=np.zeros((rs,rs,3),np.float32); k=bm.id; blk=(k>=0)&(Mm[np.maximum(k,0)]>=100); rob=(k>=0)&~blk
        cm[blk]=s.side; q=rs/cam.n; hgt=max(0.,row[2]-s.P['h']/2-s.P['z0']); f=np.zeros((rs,rs,3),np.float32)
        fade=np.exp(-hgt/.06); vv=np.mgrid[0:rs,0:rs][0]; 
        if blk.any(): top=vv[blk].min(); att=np.exp(-np.clip(vv-top,0,None)/(20.*q))[...,None]; f+=cv2.GaussianBlur(cm*att*blk[...,None],(0,0),(1.0+hgt*60)*q)*.50*(.15+.85*fade)
        wh=np.isin(Mm[np.maximum(k,0)],(WHITE,SILVER))&rob; f+=cv2.GaussianBlur(wh.astype(np.float32),(0,0),7.5*q)[...,None]*np.array([46,48,50],np.float32)*(1. if cam is REC else .5)*np.clip(1.15-max(0.,row[9])*5.0,.25,1)
        f=cv2.resize(f,(C.shape[1],C.shape[0]),interpolation=cv2.INTER_LINEAR); C+=f*tab[...,None]*np.clip(1-C.mean(-1,keepdims=True)/160,0,1)
        C=np.where((b.id>=0)[...,None],col,C); n=cam.n; o=cv2.resize(np.clip(C,0,255).astype(np.float32),(n,n),interpolation=cv2.INTER_AREA)
        return o
def post(o,rng,k=.35):
    o=o+k*(o-cv2.GaussianBlur(o,(0,0),1.2)); return np.clip(o+rng.normal(0,.7,o.shape[:2])[...,None],0,255).round().astype(np.uint8)
def write(path,frames,size=None,fps=5):
    import imageio_ffmpeg
    n=frames[0].shape[0]; size=size or n; p=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{n}x{n}','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','1','-crf','14','-pix_fmt','yuv420p','-r',str(fps),path],stdin=subprocess.PIPE)
    for f in frames: p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait(): raise RuntimeError('ffmpeg failed')
def novel_camera():
    c=look_at((.93,-.82,.42),(.375,-.125,-.03),690.); c.n=448; c.c=(448-1)/2; return c
def movies(rows,img,mask,P,HV,OUT,only=None):
    s=Scene(img,mask,P,HV,rows[0]); rng=np.random.default_rng(0); res={}
    for name,cam,ss in (('camera',REC,3),('novel',novel_camera(),2)):
        st=s.static(cam,ss); fr=[]
        for i,r in enumerate(rows):
            if only is not None and i not in only: continue
            fr.append(post(s.frame(cam,r,ss,st),rng,.35 if cam is REC else .15))
        res[name]=fr
        if only is None: write(f'{OUT}/{name}.mp4',fr)
    return res
