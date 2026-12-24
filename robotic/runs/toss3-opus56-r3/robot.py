"""Kinematics, camera, geometry of the SO-100 arm and the scene (fitted once on the dev videos)."""
import numpy as np, cv2, json, os
HERE=os.path.dirname(os.path.abspath(__file__))
PAR=json.load(open(os.path.join(HERE,'params.json')))
A,B,C=1.814580,-.282310,-3.10306          # zero angles of the public arm model
BASE=np.array([0,-.0452,0]);SH=np.array([0,-.0306,.119]);L1,L2=.116,.135
OFF=np.array(PAR['joint_off_deg'])
def rx(a): c,s=np.cos(a),np.sin(a);return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def rz(a): c,s=np.cos(a),np.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def hinge_angles(q):
    """recorded degrees -> hinge angles of the chain: yaw(z), pitch(x), elbow(x), wrist(x), roll(z)"""
    q=np.radians(np.atleast_2d(q)+OFF)
    return np.stack([-q[:,0],-q[:,1]+A,q[:,2]+B,q[:,3]+C,-q[:,4]],1)
def jaw_angle(g): return PAR['jaw0']+PAR['jaw_k']*np.asarray(g)/100
def chain(h):
    """h: 5 hinge angles -> {part:(R,p)}"""
    Y=rz(h[0]);p=BASE+Y@SH;Ra=Y@rx(h[1]);e=p+Ra@[0,0,L1];Rb=Y@rx(h[1]+h[2]);w=e+Rb@[0,0,L2];Rw=Y@rx(h[1]+h[2]+h[3]);Rg=Rw@rz(h[4])
    return dict(base=(np.eye(3),BASE*0),shoulder=(Y,BASE),upper=(Ra,p),lower=(Rb,e),wrist=(Rw,w),grip=(Rg,w))
class Camera:
    def __init__(s,f,pos,R,cx=320,cy=240): s.f,s.pos,s.R,s.cx,s.cy=f,np.array(pos,float),R,cx,cy
    def cam(s,X): return (np.asarray(X)-s.pos)@s.R.T
    def proj(s,X): Y=s.cam(X);return np.stack([s.cx+s.f*Y[...,0]/Y[...,2],s.cy+s.f*Y[...,1]/Y[...,2]],-1)
    def ray(s,uv): uv=np.asarray(uv,float);d=np.stack([(uv[...,0]-s.cx)/s.f,(uv[...,1]-s.cy)/s.f,np.ones(uv.shape[:-1])],-1);return d@s.R
    def on_z(s,uv,z): d=s.ray(uv);return s.pos+d*((z-s.pos[2])/d[...,2])[...,None]
def recorded_camera():
    c=PAR['cam'];R0=np.array([[0,-1,0],[0,0,-1],[1,0,0.]]);return Camera(c[0],c[1:4],cv2.Rodrigues(np.array(c[4:7]))[0]@R0)
def look_at(pos,target,f,cx=320,cy=240):
    z=np.array(target,float)-pos;z/=np.linalg.norm(z);x=np.cross(z,[0,0,1]);x/=np.linalg.norm(x);return Camera(f,pos,np.stack([x,np.cross(z,x),z]),cx,cy)
