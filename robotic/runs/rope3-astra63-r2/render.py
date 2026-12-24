"""Tabletop background synthesis, soft ground shadows and two-view export."""
from pathlib import Path
import subprocess
import cv2
import numpy as np
from scene import Camera, CAM
from mesh import Surface, rope_mesh, robot_mesh


def granite(x,y,seed=587):
    # Multi-scale speckle and mottling in tabletop coordinates, for newly
    # exposed areas and the novel view. x and y in mm.
    rng=np.random.default_rng(seed)
    def noise(scale):
        ar=rng.standard_normal((768,768)).astype('f')
        return cv2.remap(ar, np.float32(x/scale),np.float32(y/scale),cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_WRAP)
    grains=noise(2.)*.52+noise(3.7)*.93+noise(6.)*.49+noise(1.)*.52
    stone=noise(15.)*6.8+noise(52.)*8.+noise(.66)*7.+99.-32.*np.tanh(1.73*grains)-12.*grains
    tint=6.5*noise(6.7)+5.7*noise(2.3)
    table=np.dstack([stone-tint*.98-2,stone+tint*.07+1,stone+tint*.61+1])
    return np.uint8(np.clip(table,9,204))


def tabletop(cam):
    yy,xx=np.mgrid[:480,:640]
    uv=np.stack((xx,yy),axis=2)
    # Avoid singularities at the horizon of the very oblique recorded view.
    world=cam.unproject(uv,0).reshape(480,640,3).clip(-2000.,2000.)
    x,y,z=world.transpose(2,0,1)
    a=granite(x,y)
    if not cam.novel:
        wall=yy < (92+np.maximum(0,320-xx)*.217)
        back=np.empty_like(world)
        back[:]=[206.,195.,190.]
        back-=(yy/480.)[...,None]*30.
        back+=np.random.default_rng(99).normal(0,3.,(480,640,1))
        a[wall]=np.clip(back[wall],0,255).astype('uint8')
        # Shading from window and near camera vignette.
        gain=np.clip(1.09-.13*(yy/480.)**2-.055*((xx-305)/305)**2,.76,1.18)
        a=np.clip(gain[:,:,None]*a,0,255).astype(np.uint8)
    # Texture of the letter sheet: blue-gray rules, margin, punched holes,
    # and two small pieces of tape. The base dimensions come from the
    # corner and hole calibration, not from the rope.
    if cam.novel:
        u= (x-260.35)*.99984+(y-17.47)*.01786
        v=-(x-260.35)*.01786+(y-17.47)*.99984
    else:
        H=cv2.getPerspectiveTransform(np.float32([[65,276.7],[434.4,436.7],[550.4,203.4],[320,161.1]]),
                                    np.float32([[-108,-139.7],[108,-139.7],[108,139.7],[-108,139.7]]))
        u,v=cv2.perspectiveTransform(np.float32(uv),H).transpose(2,0,1)
    sheet=(abs(u)<=108.)&(abs(v)<=139.7)
    holes=np.minimum.reduce([(u-98.)**2+(v-k)**2 for k in (-111.,-3.,105.)]) < 4.12**2
    sheet &= ~holes
    rules=np.clip(1.-abs(np.remainder(v+110.275,8.55)-4.275)/1.15,0.,1.)
    rules*=((v>-107.)&(v<130.))
    margin=np.abs(u-86.)<.56
    tone=(np.clip(v,-140,140)*.026+np.clip(u,-108,108)*.008)
    col=np.float32([163.,155.,154.])+tone[:,:,None]
    col-=rules[:,:,None]*[6.,10.,11.];col[margin]-=[14.,14.,7.]
    if cam.novel:
        col+=np.array([15,15,16]);a=np.clip(a.astype('f')*1.07,0,255).astype('uint8')
    col+=np.random.default_rng(213).normal(0,1.,(480,640,1))
    a[sheet]=col[sheet].clip(0,255).astype('uint8')
    tape=((abs(u-106.)<9.)&(abs(v+139.)<6.))|((abs(u+107.)<9.)&(abs(v-139.)<6.))
    a[tape]=[119,60,24]
    a=cv2.GaussianBlur(a,(3,3),.61)
    return a


def camera_plate(frame,mask,body):
    a=tabletop(CAM)
    # Reuse the part of the observed static room and table that does not
    # contain the moving objects. Complete the holes procedurally above.
    init=Surface(CAM,1,False)
    init.draw(body)
    replace=cv2.dilate(np.uint8(init.id!=0),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(37,37)))
    replace[:194,:211]=1
    replace[:75,:237]=1
    # Fill the shadows under the first-frame cord as well as the cutout.
    cutout=cv2.dilate(np.uint8(mask>0),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(39,37)))
    replace=cv2.bitwise_or(replace,cutout)
    blend=cv2.GaussianBlur(replace.astype('f'),(0,0),4.1)[...,None]
    plate=frame.astype('f')*(1.-blend)+a*blend
    return np.uint8(np.clip(plate,0,255))


def shadows(cam,pos,pose):
    # Contact/occlusion shadow and a broader, offset cast shadow. Accumulate
    # on a low resolution ground buffer and filter the two layers separately.
    result=np.zeros((240,320),np.float32)
    diffuse=np.zeros_like(result)
    for points,rads in [(pos,[6.,6.,8.,3.4,3.4,3.4,3.4,8.]+[3.4]*15+[8.,3.4,3.4,3.4,3.4,8.,6.,6.,11.4]),
           (np.array([pose[k]+a*pose[k+1]-4*pose[k+2] for k in (0,4) for a in (3.,18.,35.,61.)]),[9.,10.,11.,19.]*2),
           (np.array([[45.,0.,7.],[45.,0.,34.],[6.,0.,24.],[91.,1.,21.]]),[55.,59.,39.,32.])]:
        ground=points.copy();ground[:,2]=.1
        uv,depth,sc=cam.project(ground,True)
        ground[:,:2]+=points[:,2:]*[-.15,.21]
        uv2=cam.project(ground)
        for k,(pt,r,dep) in enumerate(zip(points,rads,depth)):
            if dep<80:continue
            x,y=map(int,np.rint(uv[k]*.5)); x2,y2=map(int,np.rint(uv2[k]*.5))
            h=max(0.,pt[2]-r);w=max(1.5,r*.53*sc[k]);ry=w*(.72 if cam.novel else .48)
            if h<38.:
                cv2.ellipse(result,(x,y),(int(w+1),int(ry+1)),0,0,360,float(.31*np.exp(-h/7.5)),-1)
            v=1.3+min(h*.011,.82)
            cv2.ellipse(diffuse,(x2,y2),(int(w*v+1),int(ry*v+2)),0,0,360,float(.188*np.exp(-h/70.)),-1)
    near=cv2.GaussianBlur(result,(0,0),1.6)
    broad=cv2.GaussianBlur(diffuse,(0,0),5.)
    return cv2.resize(near+broad,(640,480))


def composite(surface,back,pos,pose):
    att=shadows(surface.cam,pos,pose)
    base=cv2.multiply(back,cv2.cvtColor(1.-att,cv2.COLOR_GRAY2BGR),dtype=cv2.CV_8U)
    # Smooth the small raster highlights and soften focus at closer range.
    scale=surface.scale
    fg=cv2.bitwise_and(surface.rgb,surface.rgb,mask=surface.id)
    mask=cv2.compare(surface.id,0,cv2.CMP_GT)
    if scale>1:
        fg=cv2.resize(fg,(640,480),interpolation=cv2.INTER_AREA)
        mask=cv2.resize(mask,(640,480),interpolation=cv2.INTER_AREA)
    if not surface.cam.novel:
        fg=cv2.convertScaleAbs(fg,alpha=.932)
        # Very close to the lens the original camera is visibly defocused.
        sigma=1.04+1.52*np.clip((np.max(surface.z)-.0039)/.0036,0.,1.)
    else:
        sigma=.61
    fg=cv2.GaussianBlur(fg,(0,0),sigma)
    mask=cv2.GaussianBlur(mask,(0,0),sigma)
    base=cv2.multiply(base,cv2.cvtColor(255-mask,cv2.COLOR_GRAY2BGR),scale=1./255.)
    return cv2.add(base,fg)


class Movie:
    def __init__(self,path):
        import imageio_ffmpeg
        self.proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-loglevel','error','-y',
            '-threads','1','-f','rawvideo','-pix_fmt','bgr24','-s','640x480','-r','10','-i','pipe:0',
            '-an','-filter_threads','1','-c:v','libx264','-threads','1','-preset','veryfast','-crf','17',
            '-pix_fmt','yuv420p','-movflags','faststart',str(path)],stdin=subprocess.PIPE)
    def put(self,a):
        self.proc.stdin.write(a.tobytes())
    def close(self):
        self.proc.stdin.close()
        if self.proc.wait()!=0:raise RuntimeError('video encoder failed')


def generate(j,poses,pos,s,props,first,mask,output,render):
    """One geometry per instant, one ID/depth test for both video and mask."""
    original=Surface(CAM,1,render)
    if render:
        novel=Surface(Camera(True),2,True)
        second=tabletop(novel.cam)
        plate=camera_plate(first,mask,robot_mesh(j[0],poses[0],props))
        camera_file=Movie(output/'camera.mp4')
        novel_file=Movie(output/'novel.mp4')
    result=np.empty((len(j),480,640),bool)
    try:
        for k in range(len(j)):
            body=robot_mesh(j[k],poses[k],props,True)
            piece=rope_mesh(pos[k],s[k],True)
            original.clear();original.draw(body);original.draw(piece)
            result[k]=original.id==1
            if render:
                novel.clear();novel.draw(body);novel.draw(piece)
                camera_file.put(composite(original,plate,pos[k],poses[k]))
                novel_file.put(composite(novel,second,pos[k],poses[k]))
    finally:
        if render:
            camera_file.close();novel_file.close()
    np.savez_compressed(output/'masks.npz',rope=result)
