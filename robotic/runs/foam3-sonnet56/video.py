"""camera.mp4 (recorded viewpoint) and novel.mp4 (side view) of one simulated run.
The only pictures used are from first.png: the table/background with box and robot painted out, and the foam colour."""
import os,numpy as np,cv2,imageio_ffmpeg
from geom import *
from raster import draw
from sim import robot_verts,mounts

TABLE_PX=[(136,189),(515,189),(587,447),(79,447)]           # corners of the wooden table in the camera image
RAILS_PX=[((183,190),(143,447)),((163,200),(118,447)),((458,192),(505,443)),((475,192),(530,440)),((187,193),(453,188)),((150,462),(497,459))]
ROBOT=(38,34,32);ALU=(42,40,38)
SUN=np.array([-.35,.3,.89])                                   # direction towards the light

def rails(P,cam):
    out=[]
    for a,b in RAILS_PX:
        z=P['table_z']+0.012
        A,B=cam.on_plane(a,z),cam.on_plane(b,z)
        out.append(local_verts([segment(A,B,0.011)])[0])
    return np.array(out)

def background(P,cam,first,mask,poses):
    zb=np.zeros((480,640),np.float32);draw(cam,mounts(P),0,zb);draw(cam,robot_verts(P,poses,0),0,zb)
    rob=(zb>0).astype(np.uint8)
    dark=(cv2.cvtColor(first,cv2.COLOR_BGR2GRAY)<75).astype(np.uint8)
    near=cv2.dilate(rob,np.ones((31,31),np.uint8))
    wood=np.zeros((480,640),np.uint8);cv2.fillConvexPoly(wood,np.array(TABLE_PX),1)
    hole=cv2.dilate(rob,np.ones((7,7),np.uint8))|(dark&near&wood)|cv2.dilate(mask.astype(np.uint8),np.ones((9,9),np.uint8))
    return cv2.inpaint(first,cv2.dilate(hole,np.ones((3,3),np.uint8)),6,cv2.INPAINT_TELEA)

def shadows(cam,img,verts,zt,alpha):
    m=np.zeros(img.shape[:2],np.uint8)
    for v in verts:
        g=v-SUN*((v[:,2:]-zt)/SUN[2]);uv,z=cam.project(g)
        if z.min()>0.05: cv2.fillConvexPoly(m,cv2.convexHull(np.round(uv).astype(np.int32)),1)
    a=cv2.GaussianBlur(m.astype(np.float32),(0,0),2.5)[...,None]
    return (img*(1-alpha*a)).astype(np.uint8)

def writer(path):
    w=imageio_ffmpeg.write_frames(path,(640,480),fps=10,codec='libx264',pix_fmt_out='yuv420p',macro_block_size=8,
                                  output_params=['-threads','1','-crf','19'])
    w.send(None);return w

def render(P,outdir,first,mask,poses,pos,rot):
    cam=Camera.recorded(P);zt=P['table_z']
    bg=background(P,cam,first,mask,poses)
    foam=np.percentile(first[mask],65,axis=0) if mask.any() else np.array([250,245,225])
    corners=np.array([cam.on_plane(p,zt) for p in TABLE_PX])
    centre=corners.mean(0)
    cam2=Camera.look_at(620,centre+[0.80,-0.72,0.58],centre+[0,0,0.06])
    q,_=cam2.project(corners)
    Hm=cv2.getPerspectiveTransform(np.float32(TABLE_PX),np.float32(q))
    y=np.linspace(0,1,480)[:,None,None]
    bg2=np.broadcast_to(np.array([34,28,24])*(1-y)+np.array([70,62,54])*y,(480,640,3)).astype(np.uint8).copy()
    wm=np.zeros((480,640),np.uint8);cv2.fillConvexPoly(wm,np.round(q).astype(np.int32),1)
    warped=cv2.warpPerspective(bg,Hm,(640,480),flags=cv2.INTER_LINEAR)
    bg2[wm>0]=warped[wm>0]
    static=np.concatenate([mounts(P),rails(P,cam)])
    local=local_verts(box_parts(P))
    w1=writer(os.path.join(outdir,'camera.mp4'));w2=writer(os.path.join(outdir,'novel.mp4'))
    for k in range(len(pos)):
        bx=local@rot[k].T+pos[k];rb=robot_verts(P,poses,k)
        for c,back,w,st in ((cam,bg,w1,mounts(P)),(cam2,bg2,w2,static)):
            img=shadows(c,back,bx,zt,0.28);img=shadows(c,img,rb,zt,0.16)
            zb=np.zeros((480,640),np.float32)
            draw(c,st,ALU,zb,img);draw(c,rb,ROBOT,zb,img);draw(c,bx,foam,zb,img)
            w.send(np.ascontiguousarray(img[...,::-1]))
    w1.close();w2.close()
