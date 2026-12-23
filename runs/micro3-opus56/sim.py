import os
for v in('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(v,'1')
import sys,numpy as np,cv2
cv2.setNumThreads(1)
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mujoco,scene,raster,locate
def start(first,mk):
    p0=scene.fit_start(mk);p,inl,_=locate.locate(first,p0)
    return p if inl>.5 and np.abs(p-p0)[:2].max()<.03 else p0
def door_frame(m,st):
    b=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'door');return st['xpos'][b],st['xmat'][b]
def door_quad(m,st):
    """corners of the simulated door's box; index = 4*right + 2*inner + top"""
    o,A=door_frame(m,st);return o+scene.door_pts(False)@A.T
def draw_door(I,m,st):
    o,A=door_frame(m,st)
    for V in scene.door_outline():cv2.fillConvexPoly(I,cv2.convexHull(np.round(scene.project(o+V@A.T)[0]*16).astype(np.int32)),1,cv2.LINE_8,4)
def masks(m,meshes,sim,shape=(480,640)):
    """visible door = projected door box minus the projections of the robot parts that are in front of it"""
    H,W=shape;out=np.zeros((len(sim),H,W),bool);bid={n:mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,b) for n,(b,_,_,_) in meshes.items()}
    R,p=scene.cam_Rt();hull=lambda q:cv2.convexHull(np.round(q*16).astype(np.int32))
    for f,st in enumerate(sim):
        I=np.zeros((H,W),np.uint8);X=door_quad(m,st);draw_door(I,m,st)
        n=np.cross(X[4]-X[0],X[1]-X[0]);n/=np.linalg.norm(n);s0=np.sign((p-X[0])@n)
        for k,(b,kind,mat,V) in meshes.items():
            Y=st['xpos'][bid[k]]+V@st['xmat'][bid[k]].T;q,z=scene.project(Y)
            if z.min()<.05 or q[:,1].min()>H or q[:,0].max()<0 or q[:,0].min()>W:continue
            I2=hull(q);x,y,w,h=cv2.boundingRect((I2/16).astype(np.int32))
            if not I[max(y,0):y+h+1,max(x,0):x+w+1].any():continue
            # in front of the door? compare depth along the viewing rays with the door's box (vertical slab): use the part's centre
            C=Y.mean(0);d=C-p;hit=ray_box(p,d,m,st)
            if hit is None or hit>1:cv2.fillConvexPoly(I,I2,0,cv2.LINE_8,4)
        out[f]=I>0
    return out
def ray_box(o,d,m,st):
    b=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'door');g=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'door');A=st['xmat'][b]
    o=A.T@(o-st['xpos'][b])-m.geom_pos[g];d=A.T@d;t=np.sort(np.stack([(-m.geom_size[g]-o)/d,(m.geom_size[g]-o)/d]),0);a,c=t[0].max(),t[1].min();return a if a<=c and c>0 else None
def main():
    a=[x for x in sys.argv[1:] if not x.startswith('--')];IN,OUT=a[:2];os.makedirs(OUT,exist_ok=True)
    first=cv2.imread(os.path.join(IN,'first.png'));mk=cv2.imread(os.path.join(IN,'mask_door.png'),0)>127;rob=dict(np.load(os.path.join(IN,'robot.npz')))
    pose=start(first,mk);m,meshes=scene.build(pose);sim=scene.simulate(m,rob);M=masks(m,meshes,sim,mk.shape)
    np.savez_compressed(os.path.join(OUT,'masks.npz'),door=M)
    if '--render' in sys.argv:
        import render;render.render(m,meshes,sim,first,mk,pose,OUT)
if __name__=='__main__':main()
