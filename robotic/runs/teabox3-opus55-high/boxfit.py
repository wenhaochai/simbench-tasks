import numpy as np, math
from scipy.optimize import minimize
from simcore import box_frame, box_parts, door_parts
from render import box_tris, raster
def static_scene(G):
    parts=[]
    for name,(c,h) in box_parts(G).items():
        V,F=box_tris(h); parts.append((V+c,F,0))
    for name,(c,h) in door_parts(G).items():
        V,F=box_tris(h,3); parts.append((V+c+np.array([0,0,G['z0']]),F,1))
    return parts
def door_mask(cam,G,pose,parts=None):
    if parts is None: parts=static_scene(G)
    O,M=box_frame(pose)
    T=[];I=[]
    for V,F,i in parts:
        W=O+V@M.T; T.append(W[F]); I.append(np.full(len(F),i))
    T=np.concatenate(T); I=np.concatenate(I)
    uv=cam.proj(T.reshape(-1,3)).reshape(-1,3,2); z=cam.tocam(T.reshape(-1,3))[:,2].reshape(-1,3)
    zb,ib=raster(uv,z,I)
    return ib==1
def quad_corners(mask):
    import cv2
    m=mask.astype(np.uint8)
    cnt,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not cnt: return None
    h=cv2.convexHull(max(cnt,key=cv2.contourArea))
    for eps in [2,3,4,6,8,10,15,20]:
        q=cv2.approxPolyDP(h,eps,True)
        if len(q)<=4: break
    q=q.reshape(-1,2).astype(float)
    if len(q)!=4: return None
    # order: top-near(left-top), top-far, bottom-far, bottom-near  (near = smaller x)
    s=q[np.argsort(q[:,0])]; near=s[:2]; far=s[2:]
    tn,bn=near[np.argsort(near[:,1])]; tf,bf=far[np.argsort(far[:,1])]
    return np.array([tn,tf,bf,bn])
def corner_pose(cam,G,mask,init_poses):
    from scipy.optimize import least_squares
    q=quad_corners(mask)
    if q is None: return []
    loc=[(G['a0'],G['z1']),(G['a1'],G['z1']),(G['a1'],G['z0']),(G['a0'],G['z0'])]
    def res(x):
        bx,by,psi=x; u=np.array([math.cos(psi),math.sin(psi),0])
        P=np.array([[bx,by,0]+a*u+np.array([0,0,z]) for a,z in loc])
        return (cam.proj(P)-q).ravel()
    out=[]
    for p0 in init_poses:
        for dpsi in (-0.3,0,0.3):
            r=least_squares(res,np.array(p0,float)+[0,0,dpsi])
            out.append((r.cost,r.x))
    out.sort(key=lambda a:a[0])
    return [o[1] for o in out[:2]]
def fit_box_pose(cam,G,mask,init_poses):
    parts=static_scene(G)
    mask=mask.astype(bool)
    init_poses=list(init_poses)+list(corner_pose(cam,G,mask,init_poses))
    def loss(x):
        m=door_mask(cam,G,x,parts)
        return 1-(m&mask).sum()/max((m|mask).sum(),1)
    best=None
    for p0 in init_poses:
        l=loss(p0)
        if best is None or l<best[0]: best=(l,np.array(p0,float))
    sc=np.array([0.01,0.01,0.03])
    r=minimize(lambda z: loss(best[1]+z*sc),np.zeros(3),method='Powell',options=dict(xtol=1e-2,ftol=1e-5,maxfev=600))
    x=best[1]+r.x*sc
    return x, r.fun
if __name__=='__main__':
    import json, cv2, time
    from simcore import Cam
    P=json.load(open('params.json')); C=P['cam']; cam=Cam(C['f'],C['cx'],C['cy'],C['k1'],C['pitch'],C['roll'],C['h'])
    for c in '123':
        m=cv2.imread(f'/task/dev/{c}/in/mask_door.png',0)>127
        t=time.time(); x,l=fit_box_pose(cam,P['G'],m,P['init_poses']); print(c,x.round(4),'iou',1-l,time.time()-t)
