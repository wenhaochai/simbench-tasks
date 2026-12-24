"""camera.mp4 (recorded viewpoint) and novel.mp4 from the simulated states."""
import os, numpy as np, cv2, imageio_ffmpeg
import scene
from scene import CAM, render, mesh, p, W, H, D, U, HB, HT, box_poses, project

def extra_robot():
    """visual-only detail: bright bearing discs on the side of each joint"""
    w=(215,215,210); P=[]
    for body,x in (('upper',0),('fore',0),('fore',p['L2'])):
        P.append(scene.cap(body,(x,-0.024,0),(x,0.024,0),0.008,w,col=False))
    return P

def textures(first,x0):
    """face textures and the clean background, both cut from the first frame"""
    door_mask=np.zeros((480,640),np.uint8)
    pos,R=box_poses(*x0)['box']
    def px(pts): return project(CAM,np.array(pts,float)@R.T+pos)[0]
    cv2.fillConvexPoly(door_mask,px([(0,U,HB),(0,W-U,HB),(0,W-U,HT),(0,U,HT)]).round().astype(np.int32),255)
    # remove the handle from the door texture
    hsv=cv2.cvtColor(first,cv2.COLOR_BGR2HSV)
    cord=((hsv[...,2]>150)&(hsv[...,1]<50)).astype(np.uint8)*255
    cord=cv2.dilate(cord,np.ones((5,5),np.uint8))&cv2.erode(door_mask,np.ones((3,3),np.uint8))
    clean=cv2.inpaint(first,cord,4,cv2.INPAINT_TELEA)
    def tex(n,ax,ay,corners):
        c=np.array(corners,float); src=np.c_[c@ax,c@ay].astype(np.float32); dst=px(c).astype(np.float32)
        return dict(n=np.array(n,float),ax=np.array(ax,float),ay=np.array(ay,float),H=cv2.getPerspectiveTransform(src,dst),img=clean)
    X,Y,Z=(1,0,0),(0,1,0),(0,0,1)
    T={'door':tex(X,Y,Z,[(0,U,HB),(0,W-U,HB),(0,W-U,HT),(0,U,HT)]),
       'drawer':tex(X,Y,Z,[(-.002,.012,.012),(-.002,W-.012,.012),(-.002,W-.012,HB-.012),(-.002,.012,HB-.012)]),
       'side':tex((0,-1,0),X,Z,[(-.08,0,0),(0,0,0),(0,0,H),(-.08,0,H)])}
    return T

def background(first,x0,frame0,pa):
    lab=render(CAM,pa,frame0)
    m=(lab>0).astype(np.uint8)*255
    hsv=cv2.cvtColor(first,cv2.COLOR_BGR2HSV)
    yy,xx=np.mgrid[:480,:640]
    near=cv2.dilate(m,np.ones((61,61),np.uint8))>0
    orange=(((hsv[...,0]<22)|(hsv[...,0]>170))&(hsv[...,1]>90)&(xx>260))
    dark=(hsv[...,2]<110)&(yy<315)&(xx>260)&near
    grey=(hsv[...,2]<150)&(yy<315)&(xx>380)&near        # motor faces and cables
    extra=((orange|dark|grey)*255).astype(np.uint8)
    m=cv2.dilate(m,np.ones((9,9),np.uint8))|cv2.dilate(extra,np.ones((11,11),np.uint8))
    # wall and table are filled separately so that the far edge of the table stays sharp
    edge=np.interp(np.arange(640),[0,175,270,320,400,639],[335,323,320,324,337,379])
    table=np.arange(480)[:,None]>=edge[None,:]
    bg=first.copy()
    for region in (table,~table):
        hole=((m>0)|~region).astype(np.uint8)*255
        fill=cv2.inpaint(first,hole,6,cv2.INPAINT_TELEA)
        soft=cv2.GaussianBlur(fill,(0,0),4)
        sel=(m>0)&region
        bg[sel]=soft[sel]
    return bg

def lookat(pos,target,f=640):
    z=target-pos; z=z/np.linalg.norm(z); x=np.cross(z,[0,0,1.]); x/=np.linalg.norm(x); y=np.cross(z,x)
    R=np.array([x,y,z]); return (R,-R@pos,f)

def clip_table():
    return [scene.box('world',(-0.62,-0.34,-0.025),(0.22,0.17,-0.0005),(38,30,28),col=False),
            scene.box('world',(-0.75,0.36,-0.2),(0.35,0.38,0.55),(190,178,170),col=False)]

def writer(path):
    w=imageio_ffmpeg.write_frames(path,(640,480),fps=10,codec='libx264',quality=7,pix_fmt_in='rgb24',macro_block_size=16)
    w.send(None); return w

def write(out,first,x0,frames,pa):
    T=textures(first,x0)
    robot=pa+[(q,mesh(q)) for q in extra_robot()]
    bg=background(first,x0,frames[0],robot)
    big=cv2.resize(bg,(1280,960),interpolation=cv2.INTER_CUBIC)
    novel=lookat(np.array([0.22,-0.52,0.40]),np.array([-0.17,0.0,0.12]),650)
    table=[(q,mesh(q)) for q in clip_table()]
    ident={'world':(np.zeros(3),np.eye(3))}
    nbg=np.zeros((960,1280,3),np.uint8)
    nbg[:]=(np.linspace(150,200,960)[:,None,None]*np.array([1.0,0.95,0.92])).astype(np.uint8)
    render(novel,table,ident,scale=2,color=nbg)
    for name,cam,base,parts in (('camera.mp4',CAM,big,robot),('novel.mp4',novel,nbg,robot)):
        w=writer(os.path.join(out,name))
        for poses in frames:
            img=base.copy()
            render(cam,parts,poses,scale=2,textures=T,color=img)
            small=cv2.resize(img,(640,480),interpolation=cv2.INTER_AREA)
            w.send(np.ascontiguousarray(small[...,::-1]))
        w.close()
