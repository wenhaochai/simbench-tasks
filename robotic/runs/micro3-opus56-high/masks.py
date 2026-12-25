"""Silhouette of the visible door: convex pieces, exact ray/convex depth test (no GL needed)."""
import numpy as np,cv2,mujoco
from scipy.spatial import ConvexHull
import core
HW=(480,640)
class Piece:
    def __init__(s,X): h=ConvexHull(X);s.V=X[h.vertices];e=np.unique(h.equations.round(9),axis=0);s.n,s.d=e[:,:3],e[:,3]
    def px(s,A,t,sh): X=s.V@A.T+t;z=(X-core.CAMC)@core.CAMR[2];return None if z.min()<.03 else core.project(X,sh)
    def depth(s,A,t,dirs):
        """distance along rays (camera centre + a*dir) to the convex body"""
        o=(core.CAMC-t)@A;D=dirs@A;b=s.n@o+s.d;a=D@s.n.T
        with np.errstate(divide='ignore',invalid='ignore'): T=-b/a
        en=np.where(a<0,T,-np.inf).max(1);ex=np.where(a>0,T,np.inf).min(1);return np.where(en<=ex,en,np.inf)
def save(path,**arr):
    """np.savez_compressed with the fastest zip level"""
    import zipfile
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for k,a in arr.items():
            with z.open(k+'.npy','w',force_zip64=True) as f: np.lib.format.write_array(f,a,allow_pickle=False)
def fill(q):
    im=np.zeros(HW,np.uint8);q=cv2.convexHull(np.clip(q,-4000,4000).astype(np.float32))[:,0];cv2.fillConvexPoly(im,np.round(q*16).astype(np.int32),1,cv2.LINE_8,4);return im>0
def rays(ys,xs,sh): return np.stack([(xs-core.CX-sh[0])/core.F,(ys-core.CY-sh[1])/core.F,np.ones(len(xs))],1)@core.CAMR
class Masks:
    def __init__(s,m):
        s.m=m;s.d=mujoco.MjData(m);s.sway=[m.joint(f'{a}_sway{i}').qposadr[0] for a in core.SIDE for i in (0,1)];s.door=Piece(core.door_pts(0.));s.rob=[]
        for g in range(m.ngeom):
            n=m.geom(g).name
            if m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g]==4 or not n.startswith(core.SIDE): continue
            i=m.geom_dataid[g];s.rob.append((g,Piece(m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i]+m.mesh_vertnum[i]].astype(float))))
    def frame(s,qpos,world_sh=(0,0),rob_sh=(0,0)):
        """world_sh: image shift of the static world (camera sway), the arms ride with the camera"""
        d,m=s.d,s.m;d.qpos[:]=qpos;d.qpos[s.sway]=0;mujoco.mj_kinematics(m,d);A,t=d.body('oven').xmat.reshape(3,3),d.body('oven').xpos.copy();th=d.joint('door').qpos[0]
        h=np.array([core.HX,core.HY,0]);Ad=A@core.rotz(-th);td=A@h+t-Ad@h;out=fill(s.door.px(Ad,td,world_sh));ys,xs=np.where(out)
        if not len(ys): return out
        box=(xs.min(),xs.max(),ys.min(),ys.max());N,dd=s.door.n@Ad.T,s.door.d-(s.door.n@Ad.T)@td;f=N@core.CAMC+dd>0;N,dd=N[f],dd[f]   # door faces that look at the camera
        for g,pc in s.rob:
            G,p=d.geom_xmat[g].reshape(3,3),d.geom_xpos[g];q=pc.px(G,p,rob_sh)
            if q is None or q[:,0].max()<box[0] or q[:,0].min()>box[1] or q[:,1].max()<box[2] or q[:,1].min()>box[3]: continue
            if ((pc.V@G.T+p)@N.T+dd).min(0).max()>0: out&=~fill(q);continue     # wholly on the camera side of one of these faces: in front
            f=fill(q)&out;y,x=np.where(f)
            if len(y): front=pc.depth(G,p,rays(y,x,rob_sh))<s.door.depth(Ad,td,rays(y,x,world_sh));out[y[front],x[front]]=False
        return out
