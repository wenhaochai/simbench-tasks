#!/usr/bin/env python
"""Box simulator: box on a table, a kinematic hand proxy driven by the recorded flange pose and finger angles,
and MuJoCo contact/friction/gravity for the box. Usage: python sim.py IN OUT [--render]"""
import sys, os, time
import numpy as np, cv2, mujoco
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import minimize

# ---- fitted constants (see NOTES.md) ----
CAM=dict(f=557.6, cx=320.0, cy=240.0, rv=[1.118,0.912,0.044], C=[0.992,-0.804,0.262])
TABLE_Z=0.15
BOX=np.array([0.166,0.136,0.126])            # L, W, H of the cardboard box (m)
HAND={'bases': [[-0.050091, -0.003526, 0.047762], [-0.031176, 0.039192, 0.087239], [-0.002991, -0.021864, 0.002371]], 'thumb_base': [0.003643, -0.002172, -0.017743], 'links': [0.055937, 0.022977, 0.020092], 'thumb_links': [0.043867, 0.046768, 0.053772], 'rad': 0.016349942915450513, 'palm_c': [-0.024944, 0.022143, 0.030626], 'palm_h': [0.046997, 0.013742, 0.038989], 'kscale': 1.265070461190216, 'sflex': 1.0, 'sthumb': 1.0, 'mass': 0.10604968348731167, 'mu_hand': 1.0649131559993024, 'mu_table': 0.7574589948611463, 'dt': 0.002, 'solref': 0.005}                    # fitted hand-proxy and physics parameters
SFLEX=1.0

def R_cam():
    return Rot.from_rotvec(CAM['rv']).as_matrix()
def project(P):
    P=np.atleast_2d(P)
    Xc=(P-np.array(CAM['C']))@R_cam().T
    z=Xc[:,2]
    return np.stack([CAM['f']*Xc[:,0]/z+CAM['cx'], CAM['f']*Xc[:,1]/z+CAM['cy']],1), z

# ---------------- hand proxy (flange frame F: origin flange, +z finger direction, +x finger spread) ----------------
def fk_fingers(base, links, q, sflex):
    T=q.shape[0]
    pts=np.zeros((T,4,3)); pts[:,0]=base
    ang=np.zeros(T); p=np.tile(base,(T,1))
    for k,l in enumerate(links):
        ang=ang+sflex*q[:,k+1]
        d=np.stack([np.zeros(T),-np.sin(ang),np.cos(ang)],1)
        p=p+l*d; pts[:,k+1]=p
    return pts
def fk_thumb(base, links, q, sthumb):
    T=q.shape[0]
    pts=np.zeros((T,4,3)); pts[:,0]=base
    c=np.cos(-0.6*q[:,0]); s=np.sin(-0.6*q[:,0])
    d0=np.stack([s,np.zeros(T),c],1)
    p=np.tile(base,(T,1)); ang=np.zeros(T)
    for k,l in enumerate(links):
        ang=ang+sthumb*q[:,k+1]
        ca,sa=np.cos(ang),np.sin(ang)
        dx=d0[:,0]*ca+d0[:,2]*sa; dz=-d0[:,0]*sa+d0[:,2]*ca
        d=np.stack([dx,np.zeros(T),dz],1)
        p=p+l*d; pts[:,k+1]=p
        d0=d
    return pts
def hand_capsules(P, flange, Rf, fing):
    segA=[];segB=[]
    for k in range(3):
        pts=fk_fingers(np.array(P['bases'][k]),P['links'],fing[:,4*k:4*k+4]*P['kscale'],P['sflex'])
        for i in range(3): segA.append(pts[:,i]); segB.append(pts[:,i+1])
    pts=fk_thumb(np.array(P['thumb_base']),P['thumb_links'],fing[:,12:16]*P['kscale'],P['sthumb'])
    for i in range(3): segA.append(pts[:,i]); segB.append(pts[:,i+1])
    A=flange[:,None]+np.einsum('tij,tnj->tni',Rf,np.stack(segA,1))
    B=flange[:,None]+np.einsum('tij,tnj->tni',Rf,np.stack(segB,1))
    palm=flange+np.einsum('tij,j->ti',Rf,np.array(P['palm_c']))
    return A,B,palm
def quat_wxyz(Rm):
    q=Rot.from_matrix(Rm).as_quat()
    return np.stack([q[:,3],q[:,0],q[:,1],q[:,2]],1)
def capsule_quats(D):
    d=D/np.linalg.norm(D,axis=-1,keepdims=True)
    a=np.zeros_like(d); a[...,0]=1.0
    m=np.abs(d[...,0])>0.9; a[m]=[0,1.0,0]
    x=np.cross(a,d); x/=np.linalg.norm(x,axis=-1,keepdims=True)
    y=np.cross(d,x)
    Rm=np.stack([x,y,d],-1)
    return quat_wxyz(Rm.reshape(-1,3,3)).reshape(d.shape[:-1]+(4,))
def make_xml(P, nb, half):
    L,W,H=BOX
    dens=P['mass']/(L*W*H)
    s=['<mujoco><option timestep="%g" iterations="50" integrator="Euler"/>'%P['dt'],
       '<default><geom condim="3" solref="%g 1" solimp="0.9 0.95 0.001"/></default>'%P['solref'],
       '<worldbody>',
       '<geom name="table" type="plane" pos="0 0 %g" size="4 4 0.1" contype="1" conaffinity="1" friction="%g 0.01 0.001"/>'%(TABLE_Z,P['mu_table']),
       '<body name="box"><freejoint name="boxj"/><geom name="boxg" type="box" size="%g %g %g" density="%g" contype="1" conaffinity="1" friction="%g 0.01 0.001"/></body>'%(L/2,W/2,H/2,dens,P['mu_table'])]
    for i in range(nb):
        s.append('<body name="c%d" mocap="true" pos="0 0 -2"><geom type="capsule" size="%g %g" contype="2" conaffinity="1" friction="%g 0.01 0.001"/></body>'%(i,P['rad'],half[i],P['mu_hand']))
    ph=P['palm_h']
    s.append('<body name="palm" mocap="true" pos="0 0 -2"><geom type="box" size="%g %g %g" contype="2" conaffinity="1" friction="%g 0.01 0.001"/></body>'%(ph[0],ph[1],ph[2],P['mu_hand']))
    s.append('</worldbody></mujoco>')
    return '\n'.join(s)
def simulate(P, t, flange, Rf, fing, start):
    """Runs the box physics from the first frame to the last. start = (x, y, yaw). Returns box pose (T,7) and hand capsules."""
    T=len(t); dt=P['dt']
    nsteps=int(np.ceil(t[-1]/dt))+1
    ts=np.arange(nsteps)*dt
    idx=np.clip(np.searchsorted(t,ts,side='right')-1,0,T-2)
    a=np.clip((ts-t[idx])/(t[idx+1]-t[idx]),0,1)
    fl=(1-a)[:,None]*flange[idx]+a[:,None]*flange[idx+1]
    fg=(1-a)[:,None]*fing[idx]+a[:,None]*fing[idx+1]
    Rm=(1-a)[:,None,None]*Rf[idx]+a[:,None,None]*Rf[idx+1]
    U,_,Vt=np.linalg.svd(Rm); Rm=U@Vt
    A,B,palm=hand_capsules(P,fl,Rm,fg)
    nb=A.shape[1]
    half=[float(np.linalg.norm(B[0,i]-A[0,i]))/2 for i in range(nb)]
    model=mujoco.MjModel.from_xml_string(make_xml(P,nb,half)); data=mujoco.MjData(model)
    jid=int(model.joint('boxj').qposadr[0])
    mids=np.array([model.body(f'c{i}').mocapid[0] for i in range(nb)]); pid=model.body('palm').mocapid[0]
    mid_pos=(A+B)/2; quats=capsule_quats(B-A); palm_q=quat_wxyz(Rm)
    x,y,yaw=start
    data.qpos[jid:jid+3]=[x,y,TABLE_Z+BOX[2]/2]
    qq=Rot.from_euler('z',yaw).as_quat(); data.qpos[jid+3:jid+7]=[qq[3],qq[0],qq[1],qq[2]]
    mujoco.mj_forward(model,data)
    out=np.zeros((T,7)); r=0
    for k in range(nsteps):
        data.mocap_pos[mids]=mid_pos[k]; data.mocap_quat[mids]=quats[k]
        data.mocap_pos[pid]=palm[k]; data.mocap_quat[pid]=palm_q[k]
        while r<T and ts[k]>=t[r]-1e-9:
            out[r]=data.qpos[jid:jid+7]; r+=1
        if r>=T: break
        mujoco.mj_step(model,data)
    while r<T:
        out[r]=data.qpos[jid:jid+7]; r+=1
    return out,(A,B,palm,Rm,fl)
# ---------------- start pose from the first-frame mask ----------------
def box_corners(L,W,H):
    return np.array([[a,b,d] for a in(-1,1) for b in(-1,1) for d in(-1,1)],float)*np.array([L,W,H])/2
def hull_mask(uv, shape=(480,640)):
    m=np.zeros(shape,np.uint8)
    h=cv2.convexHull(np.round(uv*8).astype(np.int32))
    cv2.fillConvexPoly(m,h,1,lineType=cv2.LINE_8,shift=3)
    return m.astype(bool)
def pose_hull(x,y,yaw,zt,L,W,H):
    R=Rot.from_euler('z',yaw).as_matrix()
    P=box_corners(L,W,H)@R.T+np.array([x,y,zt+H/2])
    uv,_=project(P)
    return hull_mask(uv)
def iou(a,b):
    return (a&b).sum()/max((a|b).sum(),1)
def fit_start(mask0):
    L,W,H=BOX
    best=(-1,None)
    for yaw in np.linspace(-np.pi,np.pi,72,endpoint=False):
        for x in np.arange(0.25,0.72,0.03):
            for y in np.arange(-0.15,0.42,0.03):
                s=iou(pose_hull(x,y,yaw,TABLE_Z,L,W,H),mask0)
                if s>best[0]: best=(s,(x,y,yaw))
    f=lambda q: -iou(pose_hull(q[0],q[1],q[2],TABLE_Z,L,W,H),mask0)
    r=minimize(f,np.array(best[1]),method='Nelder-Mead',options={'xatol':1e-4,'fatol':1e-5,'maxfev':400})
    return r.x
# ---------------- occlusion and masks ----------------
def hand_occlusion(A,B,rad,idx=None):
    T,n=A.shape[:2]
    out=np.zeros((T,480,640),bool)
    for i in range(T):
        m=np.zeros((480,640),np.uint8)
        for j in range(n):
            uv,z=project(np.array([A[i,j],B[i,j]]))
            d=max(1,int(round(2*rad*CAM['f']/max(z.mean(),0.3))))
            cv2.line(m,tuple(int(round(v)) for v in uv[0]),tuple(int(round(v)) for v in uv[1]),1,d)
        out[i]=m.astype(bool)
    return out
def box_masks(pose):
    L,W,H=BOX
    s=box_corners(L,W,H)
    out=np.zeros((len(pose),480,640),bool)
    for i in range(len(pose)):
        qw,qx,qy,qz=pose[i,3:7]
        Rm=Rot.from_quat([qx,qy,qz,qw]).as_matrix()
        uv,_=project(s@Rm.T+pose[i,:3])
        out[i]=hull_mask(uv)
    return out

# ---------------- rendering (--render) ----------------
def _rot_box_faces(Pw, Rm, L, W, H):
    hs=np.array([L,W,H])/2; faces=[]
    for ax in range(3):
        for sgn in (-1,1):
            n=np.zeros(3); n[ax]=sgn
            o=[a for a in range(3) if a!=ax]
            cs=[]
            for (a,b) in [(-1,-1),(1,-1),(1,1),(-1,1)]:
                p=np.zeros(3); p[ax]=sgn*hs[ax]; p[o[0]]=a*hs[o[0]]; p[o[1]]=b*hs[o[1]]
                cs.append(Pw+Rm@p)
            faces.append((np.array(cs),Rm@n))
    return faces
class _Cam:
    def __init__(self,f,cx,cy,R,C):
        self.f,self.cx,self.cy,self.R,self.C=f,cx,cy,R,np.asarray(C,float)
    def proj(self,P):
        P=np.atleast_2d(P); Xc=(P-self.C)@self.R.T; z=Xc[:,2]
        return np.stack([self.f*Xc[:,0]/z+self.cx, self.f*Xc[:,1]/z+self.cy],1), z
def _look_at(C,T,up=np.array([0,0,1.0])):
    f=T-C; f/=np.linalg.norm(f); r=np.cross(f,up); r/=np.linalg.norm(r); d=np.cross(f,r)
    return np.stack([r,d,f])
def _draw(img, cam, pose_i, box_col, A_i, B_i, palm_i, Rp_i, palm_h, rad, table=False):
    if table:
        T=np.array([[-0.3,-0.7,0],[0.9,-0.7,0],[0.9,0.7,0],[-0.3,0.7,0]],float)
        T[:,2]=TABLE_Z
        uv,_=cam.proj(T); cv2.fillConvexPoly(img,np.round(uv*16).astype(np.int32),(200,200,200),lineType=cv2.LINE_AA,shift=4)
    L,W,H=BOX
    Rb=Rot.from_quat([pose_i[4],pose_i[5],pose_i[6],pose_i[3]]).as_matrix()
    items=[]
    for cs,n in _rot_box_faces(pose_i[:3],Rb,L,W,H):
        ctr=cs.mean(0)
        if np.dot(n,cam.C-ctr)<=0: continue
        light=np.array([0.3,-0.5,0.8]); light/=np.linalg.norm(light)
        sh=0.55+0.45*max(0,np.dot(n,light))
        uv,_=cam.proj(cs)
        items.append((np.linalg.norm(cam.C-ctr),uv,tuple(int(min(255,v*sh)) for v in box_col)))
    for _,uv,col in sorted(items,key=lambda x:-x[0]):
        cv2.fillConvexPoly(img,np.round(uv*16).astype(np.int32),col,lineType=cv2.LINE_AA,shift=4)
    cs=[palm_i+Rp_i@np.array([a*palm_h[0],b*palm_h[1],c*palm_h[2]]) for a in(-1,1) for b in(-1,1) for c in(-1,1)]
    uv,_=cam.proj(np.array(cs))
    cv2.fillConvexPoly(img,cv2.convexHull(np.round(uv*16).astype(np.int32)),(30,30,30),lineType=cv2.LINE_AA,shift=4)
    segs=[]
    for j in range(A_i.shape[0]):
        uv,z=cam.proj(np.array([A_i[j],B_i[j]]))
        segs.append((z.mean(),uv))
    for _,uv in sorted(segs,key=lambda s:-s[0]):
        d=max(1,int(round(2*rad*cam.f/max(_,0.3))))
        cv2.line(img,tuple(int(round(v*16)) for v in uv[0]),tuple(int(round(v*16)) for v in uv[1]),(25,25,25),d,lineType=cv2.LINE_AA,shift=4)
        cv2.circle(img,tuple(int(round(v*16)) for v in uv[1]),max(1,int(d*0.8)),(235,235,235),-1,lineType=cv2.LINE_AA,shift=4)
def write_videos(OUT, img, m0, rob, pose, Ah, Bh, H, start):
    import imageio
    Rf=rob['hand_rot']
    _,_,palm_all=hand_capsules(H,rob['hand'],Rf,rob['fingers'])
    # background: first frame with the box region filled in
    mk=cv2.dilate(m0.astype(np.uint8),np.ones((9,9),np.uint8))
    bg=cv2.inpaint(img,mk,7,cv2.INPAINT_TELEA)
    box_col=tuple(int(v) for v in np.median(img[m0].reshape(-1,3),axis=0))
    cam0=_Cam(CAM['f'],CAM['cx'],CAM['cy'],R_cam(),CAM['C'])
    # novel view: same box, camera moved around the table centre
    tgt=np.array([0.42,0.0,TABLE_Z]); C0=np.array(CAM['C'])
    ang=np.deg2rad(75.0); c_,s_=np.cos(ang),np.sin(ang)
    rel=C0-tgt; C1=tgt+np.array([c_*rel[0]-s_*rel[1], s_*rel[0]+c_*rel[1], rel[2]])
    cam1=_Cam(CAM['f'],CAM['cx'],CAM['cy'],_look_at(C1,tgt),C1)
    fa=imageio.get_writer(os.path.join(OUT,'camera.mp4'),fps=10,codec='libx264',quality=8,macro_block_size=1)
    fb=imageio.get_writer(os.path.join(OUT,'novel.mp4'),fps=10,codec='libx264',quality=8,macro_block_size=1)
    gray=np.full((480,640,3),235,np.uint8)
    for i in range(len(pose)):
        Rp=Rf[i]
        fr=bg.copy()
        _draw(fr,cam0,pose[i],box_col,Ah[i],Bh[i],palm_all[i],Rp,H['palm_h'],H['rad'])
        fa.append_data(cv2.cvtColor(fr,cv2.COLOR_BGR2RGB))
        fr2=gray.copy()
        _draw(fr2,cam1,pose[i],box_col,Ah[i],Bh[i],palm_all[i],Rp,H['palm_h'],H['rad'],table=True)
        fb.append_data(cv2.cvtColor(fr2,cv2.COLOR_BGR2RGB))
    fa.close(); fb.close()

# ---------------- main ----------------
def load_inputs(IN):
    m0=cv2.imread(os.path.join(IN,'mask_box.png'),0)>127
    img=cv2.imread(os.path.join(IN,'first.png'),cv2.IMREAD_COLOR)
    r=np.load(os.path.join(IN,'robot.npz'))
    rob=dict(t=np.asarray(r['t'],float),hand=np.asarray(r['hand'],float),hand_rot=np.asarray(r['hand_rot'],float),fingers=np.asarray(r['fingers'],float))
    return m0,img,rob
def simulate_all(rob, m0):
    start=fit_start(m0)
    pose,(A,B,palm,Rm,fl)=simulate(HAND,rob['t'],rob['hand'],rob['hand_rot'],rob['fingers'],start)
    return start,pose,(A,B,palm,Rm,fl)
def main():
    args=[a for a in sys.argv[1:] if not a.startswith('--')]
    render='--render' in sys.argv
    IN,OUT=args[0],args[1]
    os.makedirs(OUT,exist_ok=True)
    t0=time.time()
    m0,img,rob=load_inputs(IN)
    start,pose,(A,B,palm,Rm,fl)=simulate_all(rob,m0)
    # hand occlusion at the recorded frames
    Ah,Bh,_=hand_capsules(HAND,rob['hand'],rob['hand_rot'],rob['fingers'])
    box=box_masks(pose)&~hand_occlusion(Ah,Bh,HAND['rad'])
    np.savez_compressed(os.path.join(OUT,'masks.npz'),box=box)
    print('masks written',box.shape,'time',round(time.time()-t0,1),flush=True)
    if render:
        write_videos(OUT,img,m0,rob,pose,Ah,Bh,HAND,start)
        print('videos written, time',round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    main()
