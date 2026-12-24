"""Geometry shared by the physics and the pictures: camera, robot kinematics, box, z-buffer renderer."""
import numpy as np, cv2, json, os
HERE=os.path.dirname(os.path.abspath(__file__))
P=json.load(open(os.path.join(HERE,'params.json')))
W_,H_=640,480
def rx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
R0=np.array([[-1,0,0],[0,0,-1],[0,-1,0.]])

class Cam:
    def __init__(s,M,c,f): s.M=M; s.c=np.asarray(c,float); s.f=f
    def proj(s,X):
        v=(np.atleast_2d(X)-s.c)@s.M.T; return s.f*v[:,:2]/v[:,2:]+[W_/2,H_/2]
def real_cam():
    q=P['cal']; return Cam(rx(q['pit'])@rz(q['rol'])@R0@rz(q['yaw']),[q['cx'],q['cy'],q['cz']],q['f'])
def look_cam(eye,at,f):
    z=np.subtract(at,eye); z=z/np.linalg.norm(z); x=np.cross(z,[0,0,1.]); x/=np.linalg.norm(x)
    return Cam(np.array([x,np.cross(z,x),z]),eye,f)

def fk(j):
    """recorded joints (5 deg + gripper) -> joint centres and frames (world)."""
    q=P['cal']; d=np.pi/180; Rb=rx(q['bx'])@ry(q['by'])@rz(-j[0]*d+q['psi0'])
    a1=(90-j[1])*d+q['o1']; a2=a1+j[2]*d+q['o2']
    e=q['L1']*np.sin(a1)+(q['L2']+.1)*np.sin(a2); a1=a1+q['s1']*e/.3   # sag of the loaded joints
    a2=a1+j[2]*d+q['o2']; a2=a2+q['s2']*np.sin(a2); a3=a2+j[3]*d+q['o3']
    D=lambda a: np.array([np.sin(a),0,np.cos(a)]); Y=np.array([0,1.,0])
    S=np.array([q['r0'],0,q['h']]); E=S+q['L1']*D(a1); W=E+q['L2']*D(a2); d3=D(a3); n=np.cross(d3,Y)
    r=-j[4]*d+q['o4']; c,s=np.cos(r),np.sin(r); N=c*n+s*Y; B=-s*n+c*Y
    g=q['mn0']+q['mg']*j[5]; W0=W; W=W+q['rn']*n   # roll axis runs beside the wrist joint
    # frames: columns = axis along link, normal in the arm plane, lateral
    F=lambda a: Rb@np.stack([D(a),np.cross(D(a),Y),-Y],1)
    pv=W+q['pl']*d3+q['pn']*N
    m=np.cos(g)*d3+np.sin(g)*N
    O=np.array([0,q.get('dy',0.),0]); S,E,W,W0,pv=[Rb.T@O+v for v in(S,E,W,W0,pv)]
    return dict(base=(Rb,O),S=Rb@S,E=Rb@E,W=Rb@W,W0=Rb@W0,F1=F(a1),F2=F(a2),F3=F(a3),
      H=Rb@np.stack([d3,N,-B],1),pv=Rb@pv,Mj=Rb@np.stack([m,np.cross(B,m),-B],1),
      fi=Rb@(pv+q['ml']*m+q['fb']*B),fx=Rb@(W+q['fl']*d3+q['fn']*N+q['fb']*B))
def joints_at(robot,t):
    J=np.c_[robot['joints'],robot['gripper']]; T=robot['t']; return np.array([np.interp(t,T,J[:,k]) for k in range(6)])

class Raster:
    def __init__(s,cam,w=W_,h=H_):
        s.cam=cam; s.w=w; s.h=h; s.iz=np.full((h,w),1e-6); s.id=np.zeros((h,w),np.int32); s.rgb=None
    def poly(s,X,ident,color=None,tex=None,bias=0.,shade=1.):
        """planar convex polygon X (n,3); tex=(img, 3x3 map from (u,v,1) image px homog to tex coords)"""
        c=s.cam; v=(np.asarray(X)-c.c)@c.M.T
        if (v[:,2]<.03).any():
            out=[]
            for a,b in zip(v,np.roll(v,-1,0)):
                if a[2]>=.03: out.append(a)
                if (a[2]>=.03)!=(b[2]>=.03): t=(.03-a[2])/(b[2]-a[2]); out.append(a+t*(b-a))
            if len(out)<3: return
            v=np.array(out)
        uv=c.f*v[:,:2]/v[:,2:]+[s.w/2,s.h/2]
        lo=np.maximum(np.floor(uv.min(0)).astype(int)-1,0); hi=np.minimum(np.ceil(uv.max(0)).astype(int)+2,[s.w,s.h])
        if (hi<=lo).any(): return
        n=np.cross(v[1]-v[0],v[2]-v[0])
        if len(v)>3 and np.linalg.norm(n)<1e-12: n=np.cross(v[2]-v[0],v[3]-v[0])
        d=n@v[0]
        if abs(d)<1e-14: return
        m=np.zeros((hi[1]-lo[1],hi[0]-lo[0]),np.uint8)
        cv2.fillConvexPoly(m,np.round((np.clip(uv,-4000,4000)-lo)*16).astype(np.int32),1,cv2.LINE_8,4)
        xs=(np.arange(lo[0],hi[0])-s.w/2)/c.f; ys=(np.arange(lo[1],hi[1])-s.h/2)/c.f
        iz=(n[0]*xs[None]+n[1]*ys[:,None]+n[2])/d
        sl=(slice(lo[1],hi[1]),slice(lo[0],hi[0])); ok=(m>0)&(iz+bias>s.iz[sl])
        if not ok.any(): return
        s.iz[sl][ok]=(iz+bias)[ok]; s.id[sl][ok]=ident
        if s.rgb is not None:
            if tex is not None:
                img,A=tex; yy,xx=np.nonzero(ok); q=A@np.stack([xx+lo[0],yy+lo[1],np.ones(len(xx))]); 
                n_=len(xx); c_=2048; k=-(-n_//c_)*c_; mx,my=(np.resize((q[i]/q[2]).astype(np.float32),k).reshape(-1,c_) for i in(0,1))
                z=cv2.remap(img,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(k,3)[:n_]
                s.rgb[sl][ok]=np.clip(z*shade,0,255)
            else: s.rgb[sl][ok]=np.clip(np.asarray(color,float)*shade,0,255)
FACES=[(0,1,3,2),(4,5,7,6),(0,1,5,4),(2,3,7,6),(0,2,6,4),(1,3,7,5)]  # -x +x -y +y -z +z
def boxv(lo,hi): return np.array([[x,y,z] for x in(lo[0],hi[0]) for y in(lo[1],hi[1]) for z in(lo[2],hi[2])],float)

def box_parts():
    """boxes (lo,hi) of the cabinet in its own frame: x into the box, y to the camera side, z up; origin front bottom middle"""
    b=P['box']; W,H,D,t=b['W'],b['H'],b['D'],b['t']; zb,zt=b['zb'],b['zt']
    return dict(near=((0,W/2-t,0),(D,W/2,H)),far=((0,-W/2,0),(D,-W/2+t,H)),top=((0,-W/2+t,H-t),(D,W/2-t,H)),
      bot=((0,-W/2+t,0),(D,W/2-t,t)),mid=((0,-W/2+t,zb-.014),(D,W/2-t,zb-.0004)),back=((D-.006,-W/2+t,t),(D,W/2-t,H-t)),
      low=((.002,-W/2+t+.001,t+.002),(.014,W/2-t-.001,zb-.016)))
def door_lohi():
    b=P['box']; return (b['x0'],-b['W']/2+b['ym'],b['zb']),(b['x0']+b['th'],b['W']/2-b['ym'],b['zt'])
def door_T(a):
    """door leaning out by angle a about the pin (box frame): R,t with X' = R X + t"""
    b=P['box']; p=np.array([b['xp'],0,b['zp']]); R=ry(-a); return R,p-R@p
