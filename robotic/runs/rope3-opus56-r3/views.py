import numpy as np,cv2,mujoco
from scene import rays,CAM,proj,C
_D=None
def masks(m,frames):
    """visible rope+nut pixels by casting camera rays against the simulated geoms"""
    global _D
    if _D is None:
        ys,xs=np.mgrid[0:480,0:640];_D=rays(np.stack([xs,ys],-1).astype(float))
    d=mujoco.MjData(m);out=np.zeros((len(frames),480,640),bool);rg=[i for i in range(m.ngeom) if m.geom_group[i]==0];isr=np.zeros(m.ngeom+1,bool);isr[rg]=1
    gg=np.array([1,1,0,0,0,0],np.uint8)
    for k,(xp,xm,_) in enumerate(frames):
        d.geom_xpos[:]=xp;d.geom_xmat[:]=xm;roi=np.zeros((480,640),np.uint8)
        for g in rg:
            p=xp[g];z=(p-CAM)@_D[240,320]
            if z<.03:continue
            u,dep=proj(p[None]);
            if abs(u).max()>3000:continue
            cv2.circle(roi,tuple(int(v) for v in u[0]),int(m.geom_rbound[g]*C['f']*1.15/max(dep[0],.03))+3,1,-1)
        ys,xs=np.nonzero(roi)
        if not len(ys):continue
        v=_D[ys,xs];n=len(v);gi=np.zeros(n,np.int32);ds=np.zeros(n)
        mujoco.mj_multiRay(m,d,CAM,v.ravel(),gg,1,-1,gi,ds,None,n,mujoco.mjMAXVAL)
        out[k,ys,xs]=(gi>=0)&isr[gi]
    return out

class GL:
    """MuJoCo picture through an ideal pinhole; resampled to the real lens for the recorded camera"""
    def __init__(s,m,w=800,h=620):
        import os
        s.m=m;s.w,s.h=w,h;s.r=mujoco.Renderer(m,h,w);s.d=mujoco.MjData(m)
        ys,xs=np.mgrid[0:480,0:640];from_=__import__('scene').undist(np.stack([xs,ys],-1).astype(float))
        s.fp=C['f']*.95;s.mx=(from_[...,0]*s.fp+w/2-.5).astype(np.float32);s.my=(from_[...,1]*s.fp+h/2-.5).astype(np.float32)
        s.opt=mujoco.MjvOption();s.opt.geomgroup[:]=[1,1,1,1,0,0]
    def cam(s,pos,fwd,fpx):
        s.r.update_scene(s.d,camera=-1,scene_option=s.opt);fwd=fwd/np.linalg.norm(fwd)
        return pos,fwd,fpx
    def shot(s,fr,pos,R3,fpx,groups=(1,1,1,1,0,0),seg=False,shadow=True):
        """R3 rows: right, down, forward"""
        s.d.geom_xpos[:]=fr[0];s.d.geom_xmat[:]=fr[1];s.opt.geomgroup[:]=groups
        s.r.update_scene(s.d,camera=-1,scene_option=s.opt)
        for c in s.r.scene.camera:
            c.pos[:]=pos;c.forward[:]=R3[2];c.up[:]=-R3[1];n=c.frustum_near;c.frustum_center=0;c.frustum_top=n*s.h/2/fpx;c.frustum_bottom=-c.frustum_top;c.frustum_width=n*s.w/2/fpx
        s.r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=shadow
        if seg:
            s.r.enable_segmentation_rendering();x=s.r.render()[...,0].copy();s.r.disable_segmentation_rendering();return x
        return s.r.render()[...,::-1].copy()
    def real(s,fr,**k):
        from scene import RM
        x=s.shot(fr,CAM,RM,s.fp,**k)
        return cv2.remap(x.astype(np.int16) if x.ndim==2 else x,s.mx,s.my,0 if x.ndim==2 else 1)
