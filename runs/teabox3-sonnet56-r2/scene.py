"""Calibrated scene: camera, arm kinematics, box/door geometry, software renderer."""
import numpy as np, cv2
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot
CAL={"p": {"f": 684.8453, "rx": 1.56917, "ry": -0.12341, "rz": 0.152, "tx": 0.12976, "ty": 0.09265, "tz": 0.56174, "h1": 0.08944, "r1": 0.02624, "L1": 0.11838, "L2": 0.12061, "o0": 3.99365, "o1": -0.17258, "o2": -0.09452, "o3": 0.34944, "o4": 4.25739, "k1": 1.06725, "k2": 1.01657, "k3": 0.99935, "ls": 0.0062, "le": 0.01488, "lw": 0.01552, "sa": 0.04138, "sb": -0.03128, "sc": 0.00242, "ta": 0.12626, "tb": -0.00828, "tc": -0.00659, "d0": 0.00643, "dk": 0.00061, "psi": 0.48553, "W": 0.22558, "H": 0.21589, "D": 0.17, "u": 0.00927, "hb": 0.11435, "ht": 0.20666, "bx0": -0.28713, "by0": -0.12142, "byaw0": -0.17313, "bx1": -0.29259, "by1": -0.11545, "byaw1": -0.20551, "bx2": -0.2877, "by2": -0.0949, "byaw2": -0.234, "bx3": -0.31488, "by3": -0.08153, "byaw3": -0.49119, "dt": -0.50158, "he": 0.02383, "hz": 0.18513}, "s": [-1, 1, -1, -1, 1]}
p=CAL['p']; S=np.array(CAL['s'])
W,H,D,U,HB,HT,HE,HZ=[p[k] for k in ('W','H','D','u','hb','ht','he','hz')]
DT_FRAMES=p['dt']
RC=Rot.from_rotvec([p['rx'],p['ry'],p['rz']]).as_matrix(); TC=np.array([p['tx'],p['ty'],p['tz']])
CAM=(RC,TC,p['f'])

# ---------------- robot ----------------
def Rz(a):
    c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def frame_from(x,yh):
    x=x/np.linalg.norm(x); y=yh-x*(yh@x); y/=np.linalg.norm(y); return np.column_stack([x,y,np.cross(x,y)])
E=np.array([0,np.cos(p['psi']),-np.sin(p['psi'])])   # jaw opening direction in gripper frame
def fk(j,g):
    """joints (deg) and gripper -> {body: (pos, rot)}"""
    q=np.radians(S*j)+[p[f'o{i}'] for i in range(5)]
    th1=np.radians(S[1]*j[1]*p['k1'])+p['o1']; th2=th1+np.radians(S[2]*j[2]*p['k2'])+p['o2']; th3=th2+np.radians(S[3]*j[3]*p['k3'])+p['o3']
    d=lambda t:np.array([np.cos(t),0,np.sin(t)])
    sh=np.array([p['r1'],0,p['h1']]); el=sh+p['L1']*d(th1); wr=el+p['L2']*d(th2)
    t=d(th3); n=np.array([-np.sin(th3),0,np.cos(th3)]); l=np.array([0,1.,0])
    c,s=np.cos(q[4]),np.sin(q[4]); G=np.column_stack([t,c*n+s*l,s*n-c*l])   # right-handed: third axis is -l'
    Z=Rz(q[0]); out={}
    out['base']=(np.zeros(3),Z)
    for name,a,b in (('upper',sh,el),('fore',el,wr)):
        out[name]=(Z@a,Z@frame_from(b-a,np.array([0,1.,0])))
    out['hand']=(Z@wr,Z@G)
    sep=(p['d0']+p['dk']*g)/2
    for name,sg in (('jawa',1),('jawb',-1)):
        piv=np.array([0.045,0,0])+sg*0.014*E
        tip=np.array([p['ta'],p['tb'],-p['tc']])+sg*sep*E
        F=frame_from(tip-piv,sg*E)
        out[name]=(Z@(wr+G@piv),Z@G@F)
    return out

# ---------------- parts: dict(body, kind, data, color, label, collide) ----------------
def box(body,lo,hi,color,label='',col=True):
    lo,hi=np.array(lo,float),np.array(hi,float)
    return dict(body=body,kind='box',c=(lo+hi)/2,h=(hi-lo)/2,color=color,label=label,col=col)
def cap(body,a,b,r,color,label='',col=True):
    return dict(body=body,kind='cap',a=np.array(a,float),b=np.array(b,float),r=r,color=color,label=label,col=col)
def hull(body,v,color,label=''):
    return dict(body=body,kind='hull',v=np.array(v,float),color=color,label=label,col=False)
WOOD=(122,160,192); WOOD2=(105,140,170); BROWN=(45,66,100); BLUE=(205,180,75); DOOR=(105,133,155); CORD=(205,210,215)
BLACK=(32,28,28); ORANGE=(35,80,200)
YC=W/2; HW=0.015; TW=0.009; VHZ=0.197; VHE=0.022
def robot_parts():
    P=[box('base',(-0.04,-0.045,0),(0.04,0.045,0.035),BLACK,col=False),
       box('base',(-0.005,-0.027,0.035),(p['r1']+0.02,0.027,p['h1']+0.012),BLACK,col=False),
       box('upper',(-0.012,-0.02,-0.014),(p['L1']+0.012,0.02,0.014),BLACK,col=False),
       box('fore',(-0.012,-0.019,-0.013),(p['L2']+0.006,0.019,0.013),BLACK,col=False)]
    # gripper housing (in the hand frame: x = tool axis)
    P+=[box('hand',(-0.015,-0.026,-0.018),(0.028,0.024,0.018),BLACK),
        box('hand',(0.012,-0.029,-0.017),(0.052,0.022,0.017),ORANGE)]
    L=np.linalg.norm([p['ta']-0.045,p['tb'],-p['tc']])
    for j in ('jawa','jawb'):
        P+=[cap(j,(0.004,0.003,0),(0.042,0.009,0),0.0075,ORANGE),
            cap(j,(0.042,0.009,0),(L-0.018,0.003,0),0.0055,ORANGE),
            cap(j,(L-0.018,0.003,0),(L,0,0),0.004,ORANGE)]
    return P
def box_parts(hz=None,he=None,hw=None):
    """box frame: x out of the front face, y along the front (away from camera), z up"""
    t=TW
    P=[box('box',(-D,0,0),(0,t,H),WOOD,'side'),box('box',(-D,W-t,0),(0,W,H),WOOD),
       box('box',(-D,t,H-t),(0,W-t,H),WOOD2),box('box',(-D,t,0),(0,W-t,t),WOOD2),
       box('box',(-D,t,HB-t),(-0.009,W-t,HB-0.004),WOOD2),
       box('box',(-0.009,t,HB-t),(0,W-t,HB-0.001),WOOD2,col=False),
       box('box',(-D,t,t),(-D+0.006,W-t,H-t),BROWN),
       box('box',(-0.012,t+0.001,t+0.002),(-0.002,W-t-0.001,HB-t-0.001),BLUE,'drawer')]
    z=HB-t-0.022; hw=0.013
    for a,b in (((0,-hw*.3,0),(0.026,-hw,0)),((0.026,-hw,0),(0.026,hw,0)),((0.026,hw,0),(0,hw*.3,0))):
        o=np.array([-0.001,YC,z]); P.append(cap('box',o+a,o+b,0.003,CORD,col=False))
    # door: front panel and the curved sides of the tip-out bin
    P.append(box('door',(-0.009,U,HB+0.001),(0,W-U,HT),DOOR,'door'))
    r=HT-HB-0.004
    for y in (U+0.001,W/2-0.002,W-U-0.005):
        a=np.radians(np.linspace(0,78,9))
        pts=[(-0.009,HB+0.004)]+[(-0.009-r*np.sin(x),HB+0.004+r*np.cos(x)) for x in a]
        P.append(hull('door',[(x,yy,zz) for x,zz in pts for yy in (y,y+0.004)],BROWN))
    # cord loop handle (own body, hinged where it leaves the door)
    hz=VHZ if hz is None else hz; he=VHE if he is None else he; hw=HW if hw is None else hw
    o=np.array([0,YC,hz])
    for a,b in (((0,-hw*.5,0),(he,-hw,0)),((he,-hw,0),(he,hw,0)),((he,hw,0),(0,hw*.5,0))):
        P.append(cap('handle',o+a,o+b,0.0032,CORD,'handle'))
    return P

# ---------------- meshes and rendering ----------------
def mesh(part):
    if part['kind']=='box':
        v=np.array([[x,y,z] for x in(-1,1) for y in(-1,1) for z in(-1,1)])*part['h']+part['c']
    elif part['kind']=='cap':
        a,b,r=part['a'],part['b'],part['r']; F=frame_from(b-a,np.array([0.3,0.5,0.8])); an=np.linspace(0,2*np.pi,7)[:-1]
        ring=np.array([F@[0,np.cos(x)*r,np.sin(x)*r] for x in an])
        v=np.vstack([a+ring,b+ring,a-F[:,0]*r*.8,b+F[:,0]*r*.8])
    else: v=part['v']
    h=ConvexHull(v); tri=h.simplices.copy()
    for i,t in enumerate(tri):   # outward orientation
        a,b,c=v[t]
        if np.cross(b-a,c-a)@h.equations[i,:3]<0: tri[i]=t[::-1]
    return v,tri,h.equations[:,:3]
LIGHT=np.array([0.35,-0.8,0.5]); LIGHT/=np.linalg.norm(LIGHT)
def project(cam,X):
    R,T,f=cam; Xc=X@R.T+T
    return f*Xc[:,:2]/Xc[:,2:]+[320,240],Xc[:,2]
def render(cam,meshes,poses,size=(640,480),scale=1,textures=None,color=None):
    """meshes: list of (part, mesh). returns label image (part index+1) and optionally fills color."""
    w,h=int(size[0]*scale),int(size[1]*scale)
    zb=np.zeros((h,w),np.float32); lab=np.zeros((h,w),np.int16)
    for i,(part,(v,tri,nrm)) in enumerate(meshes):
        pos,R=poses[part['body']]
        X=v@R.T+pos; uv,z=project(cam,X)
        if z.min()<0.02: continue
        uv=uv*scale-0.5 if scale!=1 else uv
        N=nrm@R.T
        cpos=-cam[0].T@cam[1]
        for t,n in zip(tri,N):
            if n@(X[t[0]]-cpos)>=0: continue
            a,b,c=uv[t]
            x0=max(int(np.ceil(min(a[0],b[0],c[0]))),0); x1=min(int(max(a[0],b[0],c[0])),w-1)
            y0=max(int(np.ceil(min(a[1],b[1],c[1]))),0); y1=min(int(max(a[1],b[1],c[1])),h-1)
            if x1<x0 or y1<y0: continue
            den=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
            if abs(den)<1e-9: continue
            xs=np.arange(x0,x1+1)[None,:]-a[0]; ys=np.arange(y0,y1+1)[:,None]-a[1]
            l1=(xs*(c[1]-a[1])-ys*(c[0]-a[0]))/den; l2=(ys*(b[0]-a[0])-xs*(b[1]-a[1]))/den
            l0=1-l1-l2
            iz=l0/z[t[0]]+l1/z[t[1]]+l2/z[t[2]]
            sub=zb[y0:y1+1,x0:x1+1]
            m=(l0>=-1e-4)&(l1>=-1e-4)&(l2>=-1e-4)&(iz>sub)
            if not m.any(): continue
            sub[m]=iz[m]; lab[y0:y1+1,x0:x1+1][m]=i+1
            if color is not None:
                sh=0.6+0.5*max(0,n@LIGHT)
                col=np.clip(np.array(part['color'])*sh,0,255)
                tx=textures.get(part['label']) if textures else None
                nl=n@R
                if tx is not None and nl@tx['n']>0.9:
                    ys_,xs_=np.nonzero(m); uu=xs_+x0; vv=ys_+y0
                    if scale!=1: uu=(uu+0.5)/scale; vv=(vv+0.5)/scale
                    # ray / textured plane, in the part's body frame
                    dirs=np.stack([(uu-320)/cam[2],(vv-240)/cam[2],np.ones(len(uu))],1)@cam[0]
                    o=(cpos-pos)@R; dl=dirs@R
                    s=((v[t[0]]-o)@nl)/(dl@nl); P=o+s[:,None]*dl
                    H_=tx['H']; q=np.c_[P@tx['ax'],P@tx['ay'],np.ones(len(P))]@H_.T
                    q=q[:,:2]/q[:,2:]
                    px=np.clip(q[:,0].round().astype(int),0,639); py=np.clip(q[:,1].round().astype(int),0,479)
                    color[y0:y1+1,x0:x1+1][m]=tx['img'][py,px]
                else:
                    color[y0:y1+1,x0:x1+1][m]=col
    return lab

def box_poses(x,y,yaw,theta=0.0):
    O=np.array([x,y,0.]); R=Rz(yaw); piv=np.array([-0.004,0,HB])
    c,s=np.cos(theta),np.sin(theta); Ry=np.array([[c,0,s],[0,1,0],[-s,0,c]])
    door=(O+R@(piv-Ry@piv),R@Ry)
    return {'box':(O,R),'door':door,'handle':door}
