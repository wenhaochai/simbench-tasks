import subprocess
import cv2
import imageio_ffmpeg
import numpy as np
from model import ROOT, MOUNT, BASIS, CENTER, NOVEL_CENTER, NOVEL_FOCAL, camera_to_table, table_to_camera, project, optics


def robot_foreground(first):
    b,g,r=first.astype(float).transpose(2,0,1)
    table=(b>r*1.22)&(g>r*1.17)&(g>53)
    red=(r>g*1.55)&(r>b*1.13)&(r>96)
    mask=(~(table|red)).astype(np.uint8);mask[180:]=0;mask[:4]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0];mask[:]=0
    cv2.drawContours(mask,[c for c in contours if cv2.contourArea(c)>48],-1,1,-1)
    return mask


def background(first,mask,robot):
    # Complete the tabletop under its movable contents with a smooth estimate
    # of the illumination, using the exposed surface around them as samples.
    b,g,r=first.astype(float).transpose(2,0,1)
    red=(r>g*1.45)&(r>b*1.1)&(r>93)
    hole=cv2.dilate((mask|red|robot.astype(bool)).astype(np.uint8),np.ones((7,7),np.uint8));hole[187:]=0
    valid=((b>r*1.26)&(g>r*1.22)&(g>68)&(hole==0)).astype('f')
    # Regularized thin plate interpolation on a coarse lattice.
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    m=32;w=cv2.resize(valid,(m,m),interpolation=cv2.INTER_AREA)
    illumination=cv2.resize(np.load(ROOT/'illumination.npy'), (224,224), interpolation=cv2.INTER_CUBIC)
    color=cv2.resize((first.astype('f')-illumination)*valid[:,:,None],(m,m),interpolation=cv2.INTER_AREA)
    diff=sparse.diags([-np.ones(m-1),np.ones(m-1)],[0,1],shape=(m-1,m)).tocsr();d2=diff.T@diff
    lap=sparse.kron(sparse.eye(m),d2)+sparse.kron(d2,sparse.eye(m));A=sparse.diags(w.ravel()+.0001)+1.6*(lap.T@lap)+.06*lap
    coeff=spsolve(A.tocsc(),color.reshape(-1,3));field=cv2.resize(coeff.reshape(m,m,3).astype('f'),(224,224),interpolation=cv2.INTER_CUBIC)
    field+=illumination
    rng=np.random.default_rng(102);field+=rng.normal(0,1.15,(224,224,1)).astype('f')
    # The border is a marking on the deck, with perspective-dependent width.
    corners=np.array([[75.45,42.45],[146.65,40.75],[158.18,133.43],[62.32,135.63]])
    for j,(p,q) in enumerate(zip(corners,np.roll(corners,-1,axis=0))):
        alpha=np.zeros((896,896),np.uint8);cv2.line(alpha,np.rint((p+.5)*4-.5).astype(int),np.rint((q+.5)*4-.5).astype(int),255,[2,4,5,4][j],cv2.LINE_AA);alpha=cv2.resize(alpha,(224,224),interpolation=cv2.INTER_AREA)/255
        field*=1-alpha[:,:,None]*[.18,.37,.55,.42][j]
    field=np.clip(field,0,255);blend=cv2.GaussianBlur(hole.astype('f'),(7,7),1.1);blend=np.maximum(blend,(mask|red|robot.astype(bool)).astype('f'))
    bg=first*(1-blend[:,:,None])+field*blend[:,:,None]
    # The two far tape marks may be hidden by the hands in the initial view.
    for x,y in [(50.5,17.1),(166.7,14.1)]:
        if hole[round(y),round(x)]:
            pts=np.round(np.array([[-2.5,-2.1],[1.8,-2.2],[2.3,2.1],[-2.2,2.1]])+[x,y]).astype('i');cv2.fillConvexPoly(bg,pts,(132.,236.,240.),lineType=cv2.LINE_AA)
    return np.clip(bg,0,255).astype(np.uint8),field.astype(np.uint8)


def new_view():
    target = np.array([0., -.11, .18])
    eye = target + np.array([.15, -.66, .34])
    look = target - eye
    look /= np.linalg.norm(look)
    horizontal = np.array([-look[1], look[0], 0.])
    horizontal /= np.linalg.norm(horizontal)
    up = np.cross(look, horizontal)
    up *= np.sign(up[2])
    rot = np.stack([horizontal, -up, look])
    return rot @ BASIS, -rot @ eye - (rot @ BASIS) @ CENTER


def tabletop(bg, field, view):
    # Intersect supersampled camera rays with the work surface, backing board,
    # and the neutral surfaces behind it. All coordinates here are in metres.
    iy, ix = (np.indices((448,448)) + .5)*.5 - .5
    ray = np.stack([(ix-NOVEL_CENTER[0])/NOVEL_FOCAL[0],
                    (iy-NOVEL_CENTER[1])/NOVEL_FOCAL[1], np.ones_like(ix)], axis=-1)
    direction = (ray @ view[0]) @ BASIS.T
    origin = camera_to_table(-view[1] @ view[0])

    def horizontal(z):
        distance = (z-origin[2])/np.minimum(-.0001, direction[:,:,2])
        return origin + distance[:,:,None] * direction

    def board(point, width, far, near):
        return (abs(point[:,:,0]) < width) & (point[:,:,1] > far) & (point[:,:,1] < near)

    world = horizontal(0.)
    uv = project(table_to_camera(world)).astype('f')
    u, v = uv.transpose(2,0,1)
    mapped = cv2.remap(bg, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype('f')
    extension = cv2.remap(field, np.clip(u,8,215), np.clip(v,9,180), cv2.INTER_LINEAR).astype('f')
    extension = np.clip(extension, [128,94,26], [201,174,78])
    margin = np.minimum.reduce([u-1, 222-u, v-3, 221-v])
    mix = np.clip(margin/19, 0, 1)
    plate_zone = np.maximum(np.clip((75-u)/15,0,1), np.clip((u-162)/14,0,1))
    mix *= 1 - plate_zone*np.clip((v-178)/10,0,1)
    outside = np.maximum.reduce([-u,u-223,-v,v-223,np.zeros_like(u)])
    ambient = np.clip(outside/85, 0, .85)[:,:,None]
    extension = (1-ambient)*extension + ambient*np.array([172,141,45])
    surface = mix[:,:,None]*mapped + (1-mix[:,:,None])*extension

    # The wider support and the far wall are outside the recorded camera crop.
    wall_t = (1.75-origin[1])/np.maximum(.001, direction[:,:,1])
    wall = origin + wall_t[:,:,None]*direction
    wall_light = np.clip(8.2*wall[:,:,2] - 4.8*wall[:,:,0], -12, 13)
    out = np.array([203.,208.,209.]) + wall_light[:,:,None]
    floor = horizontal(-.72)
    floor_mask = floor[:,:,1] < 1.75
    fill = np.clip((floor[:,:,1]+.4)*6.5, -7, 10)
    out[floor_mask] = np.array([180,187,187])+fill[floor_mask,None]
    backing = horizontal(-.018)
    side = board(horizontal(-.053), .64, -.70, .335)
    out[side] = [153,159,160]
    workbench = board(backing, .64, -.70, .335)
    light = np.clip(backing[:,:,1]*12 - backing[:,:,0]*9, -9, 8)
    out[workbench] = np.array([216,220,221]) + light[workbench,None]
    out[board(backing, .56, -.624, .205)] = [104,111,110]
    inside = board(world, .56, -.624, .205)
    out[inside] = surface[inside]
    for side in range(2):
        base = camera_to_table(MOUNT[side,3:6])
        point = horizontal(.012)
        mx, my = point[:,:,0]-base[0], point[:,:,1]-base[1]
        dx, dy = np.maximum(abs(mx)-.114,0), np.maximum(abs(my)-.050,0)
        plate = dx*dx+dy*dy < .008**2
        val = 45+9*np.cos(mx*20+my*33)+2*np.sin(mx*500+my*300)
        color = np.stack([val*1.19,val*1.07,val*.94], -1)
        for a in [-.105,-.064,.064,.105]:
            for b in [-.045,.045]:
                dist = np.hypot(mx-a, my-b)
                color[dist<.005] = [83,83,78]
                color[dist<.0037] = [20,20,18]
                color[(dist<.002)&(abs(mx-a)<.0008)] = [53,52,48]
        out[plate] = color[plate]
    return cv2.resize(np.clip(out,0,255).astype('uint8'), (224,224), interpolation=cv2.INTER_AREA)


class Movie:
    def __init__(self,path):
        self.proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-filter_threads','1','-threads','1','-f','rawvideo','-pix_fmt','bgr24','-s','224x224','-r','10','-i','pipe:0','-an','-threads','1','-c:v','libx264','-preset','veryfast','-crf','15','-pix_fmt','yuv420p',str(path)],stdin=subprocess.PIPE)
    def write(self,frame):self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():raise RuntimeError('Video encoding failed')


# Sensor integration acts on linear light, before the encoded RGB transfer curve.
LINEAR = ((np.arange(256, dtype=np.float32)/255.)**2.15)
ENCODE = np.rint(255.*np.power(np.arange(8193)/8192., 1/2.15)).astype(np.uint8)


class Renderer:
    def __init__(self,first,mask,arms):
        self.view=new_view();self.background,field=background(first,mask,arms.initial_mask)
        self.novelbg=tabletop(self.background,field,self.view)

    @staticmethod
    def shadows(arm,zr,bed,view):
        n=zr.shape[0];scale=n//224;d=zr[scale//2::scale,scale//2::scale];v,u=np.where(np.isfinite(d));z=d[v,u];uv=np.c_[u,v];focal,center=optics(view);cam=np.c_[((uv-center)/focal)*z[:,None],z]
        if view is not None:cam=(cam-view[1])@view[0]
        robot=camera_to_table(cam);grain=bed.xyz*.001
        shade=np.ones((224,224),'f')
        for objects,sigma,dark,rad in [(robot,6.2,.15,3),(grain,1.15,.24,1)]:
            if not len(objects):continue
            xy=objects[:,:2]+objects[:,2:3]*[.30,.20];p=table_to_camera(np.c_[xy,np.zeros(len(xy))]);
            if view is not None:p=p@view[0].T+view[1]
            uv=np.rint(p[:,:2]/np.maximum(.001,p[:,2:])*focal+center).astype('i');valid=(uv>=0).all(1)&(uv<224).all(1);u,v=uv[valid].T;sh=np.zeros((224,224),'f');sh[v,u]=1.;sh=cv2.dilate(sh,np.ones((2*rad+1,2*rad+1),np.uint8));shade*=1-dark*cv2.GaussianBlur(sh,(0,0),sigma)
        return shade

    def compose(self, arm, zr, beads, zb, bed, view):
        bg = self.novelbg if view is not None else self.background
        shade = self.shadows(arm, zr, bed, view)
        size = zr.shape[0]
        background = cv2.resize(bg.astype('f') * shade[:, :, None], (size, size), interpolation=cv2.INTER_LINEAR)
        m = zb < zr
        visible = np.isfinite(zr) & ~m
        background[m] = beads[m]
        background[visible] = arm[visible]
        linear = cv2.resize(LINEAR[background.astype(np.uint8)], (224,224), interpolation=cv2.INTER_AREA)
        return ENCODE[np.rint(linear*8192).astype(np.int32)]

    def novel(self, arms, bed, i):
        arm, zr = arms.raster(i, 2, self.view, bed)
        beads, zb = bed.render(2, self.view)
        return self.compose(arm, zr, beads, zb, bed, self.view)
