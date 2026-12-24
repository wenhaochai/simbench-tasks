"""Image-based materials, room, soft shadows, reflections and video output."""
import cv2
import numpy as np
import imageio_ffmpeg as ff
from geometry import (Mesh, norm, raster, make_mesh, X,Y,Z, TILE,
                      FRAME,PANEL,INSERT,ARM,WEB,METAL,JAW,BLUE,BG)
from scene import W,H,DEPTH,SIDE,TOP,FACE,BOT,Camera,frames,ANCHOR


def byte(a):
    return np.clip(a,0,255).astype(np.uint8)


def blur(a,sx,sy=None):
    if sy is None:sy=sx
    return cv2.GaussianBlur(a,(0,0),sx,sigmaY=sy)


def textures(image,state):
    # Unproject first-frame measurements onto the visible materials. Crop
    # out narrow edge shadows and fill the grip area from the neighboring wood.
    cam=Camera()
    (R,t),_=frames(state)
    v,u=np.mgrid[0:1:complex(TILE),0:1:complex(TILE)]
    def rect(x,y,z):
        xyz=np.stack(np.broadcast_arrays(x,y,z),axis=-1)
        uv=cam.project(xyz@R.T+t).astype(np.float32)
        return cv2.remap(image,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    rng=np.random.default_rng(843)
    wood=rect(-DEPTH+u*(DEPTH-4),-W/2,H-3-(H-6)*v).astype(np.float32)
    # avoid a mirrored hinge repeated on the hidden part of the grain
    hide=np.where((wood[:,:,2]<68)|(wood[:,:,0]>125),255,0).astype('uint8')
    wood=cv2.inpaint(byte(wood),hide,3,cv2.INPAINT_NS).astype(np.float32)
    wood+=rng.normal(0,.95,(TILE,TILE,1))
    y=(u-.5)*(W-2*SIDE-6)
    wood0=rect(FACE,y,TOP-3-(TOP-BOT-6)*v).astype(np.float32)
    avg=np.median(wood0[100:420,32:402],axis=(0,1))
    # The upper pull, its shadow and very foreshortened edge pixels
    # aren't part of the albedo map.
    repl=np.maximum((u>.4)&(v<.37),np.linalg.norm(wood0-avg,axis=2)>21)
    fill=np.roll(wood0,210,axis=0)
    fill=np.clip(fill,avg-6,avg+6)
    wood0=np.where(repl[:,:,None],fill,wood0)
    wood0+=rng.normal(0,.9,(TILE,TILE,1))
    blue=rect(FACE,y,111-96*v).astype(np.float32)
    base=np.median(blue[:,60:220],axis=1,keepdims=True)
    base=blur(base,2.,8.).reshape(TILE,1,3)
    diff=blue-base
    hide=(np.linalg.norm(diff,axis=2)>32)|((v<.33)&(u>.36))
    blue=np.where(hide[:,:,None],base+np.clip(diff,-2,2),blue)
    # faded lettering on the blue panel, emphasized in more frontal views
    letters=np.zeros((TILE,TILE),np.uint8)
    cv2.putText(letters,'Tea box',(87,296),cv2.FONT_HERSHEY_SIMPLEX,2.65,240,2,cv2.LINE_AA)
    letters=cv2.resize(letters,(TILE,int(TILE*1.65)),interpolation=cv2.INTER_LINEAR)[166:166+TILE]
    blue+=blur(letters,1.1)[:,:,None]*np.array([.032,.05,.105])
    blue+=rng.normal(0,.9,(TILE,TILE,1))
    return np.ascontiguousarray(byte(np.vstack([wood,wood0,blue])))


YI,XI=np.mgrid[:480,:640].astype(np.float32)


def static_camera(image,state):
    # Original room and plant. Remove the moving foreground from this plate;
    # extrapolate the wall illumination where it is not visible in first.png.
    y,x=YI,XI
    back=image.copy().astype(np.float32)
    rad=((x-292)/360)**2+((y-274)/365)**2
    main=np.clip(222-110*rad,134,222)
    cold=np.stack([main,main*.803+9,main*.68+16],axis=-1)
    # mask x corresponding to the silhouette of the cabinet in the input
    R,t=frames(state)[0]
    cam=Camera()
    item=cam.project(np.array([[0,-W/2,H],[0,W/2,H],[0,W/2,0],[0,-W/2,0]])@R.T+t)
    limit=np.interp(np.arange(480),[0,item[0,1],item[1,1],item[2,1],480],[item[0,0],item[0,0],item[1,0],item[2,0],item[2,0]])
    # use the adjacent wall color and continue the cabinet occlusion
    # region behind the original, background shelf
    fill=blur(image[:,276:304],5).mean(axis=1)
    cold[:320]=.26*cold[:320]+.74*fill[:320,None,:]
    cold[320:]=cold[319]
    cut=(x<limit[:,None]+4)&(y>=max(0,item[0,1]-9))
    # Continue the measured wall color across the narrow area obscured by
    # the lower fabric loop. Blend at the boundary with the camera plate.
    lower=(y>200)&(y<246)&(x<max(208,item[1,0]+32))
    patch=blur(image[:,214:234],4).mean(axis=1)
    cold[lower]=np.broadcast_to(patch[:,None,:],cold.shape)[lower]
    cut|=lower
    # The far end of the cloth can overlap a few pixels of the plant pot.
    # Mask to the rim of the pot and continue the dark glazed surface.
    cut|=((x<186)&(y>=78)&(y<120))
    back=np.where(cut[:,:,None],cold,back)
    rim=186
    back[88:128,rim:199]=image[88:128,199:200]
    back[308:338,398:413]=image[308:338,394:395]
    # Right wall is split at a corner. Interpolate its slow lighting profile
    # from exposed bands either side of the arm.
    yk=[0,48,86,134,180,227,280,310,357,400,480]
    lum=np.interp(y,yk,[92,105,130,154,170,187,195,195,179,158,145])
    lum+=np.exp(-((x-411)/45)**2)*(14-9*np.minimum(1.,y/225))
    lum-=np.clip((x-542)/4,0,1)*(6+np.clip((y-64)/220,0,1)*25)
    lum-=np.clip((x-563)/70,0,1)*4
    lum+=np.exp(-((x-487)/.95)**2)*-7
    right=np.stack((lum,.77*lum+14,.57*lum+35),axis=-1)
    area=(x>408)&(x<604)&(y>50)&(y<400)
    alpha=np.minimum.reduce([np.clip((y-50)/30,0,1),np.clip((608-x)/13,0,1),np.clip((x-408)/4,0,1)])
    back=back*(1-alpha[:,:,None])+right*alpha[:,:,None]
    # transparent blue-gray light pool on the polished table
    floor_line=np.interp(x,[0,235,275,293,640],[335,320,319,319,377])
    on_table=y>=floor_line
    channel=(98-0.42*(y-330))*np.exp(-((x-308)/210)**2)+32-0.085*(y-330)
    tab=np.stack([channel,channel*.806+1,channel*.69+1],axis=-1)
    area=(x>178)&(x<397)&(y>floor_line+3)
    tab[area]=.55*image[area]+.45*tab[area]
    # Keep the two translucent tape marks on the desktop
    for cx,cy,sx,sy in [[210,410,29,10],[206,352,11,6]]:
        if cx-sx>item[2,0]-3:
            tape=((x-cx)/sx)**2+((y-cy-(x-cx)*.15)/sy)**2
            weight=np.clip(1.85-tape,0.,1.)[:,:,None]
            tab=tab*(1-weight)+image*weight
    return byte(np.where(on_table[:,:,None],tab,back)),on_table


def shelf(m):
    # Background scenery reconstructed at a larger distance than the table
    m.frame(BG)
    m.slab([-557,958,253],[-81,1087,267],(121,132,148),faces={4:(151,154,164)})
    for x in [-526,-96]:
        m.cyl([x,960,267],[x,1080,382],4.8,(27,25,23))
        m.cyl([x,1080,243],[x,1080,382],4.8,(29,26,24))
    c=np.array([-176.,1019.,270.])
    m.cyl(c,c+Z*68,29.5,(26,19,18),32,35.)
    m.cyl(c+Z*62,c+Z*69,37.,(25,19,18),32)
    m.cyl(c+Z*67,c+Z*70,32.,(12,10,10),32)
    rng=np.random.default_rng(8)
    for i in range(27):
        a=rng.random()*np.pi*2
        dr=X*np.cos(a)+Y*np.sin(a);perp=np.cross(Z,dr)
        ht=rng.uniform(14,44);reach=rng.uniform(12,48)
        root=c+65*Z+dr*5
        tip=root+Z*ht+dr*reach
        path=root+np.outer(np.linspace(0,1,7),tip-root)+np.outer(np.sin(np.linspace(0,np.pi,7)),Z*10)
        m.cable(path,1.2,(23,41,24),5)
        col=np.array([23.,50.,26.])*rng.uniform(.52,1.16)
        for f in (.44,.81):
            p=path[int(f*7)]
            m.quad([p,p+dr*11+perp*8+Z*7,p+dr*23-Z*7,p+dr*11-perp*8+Z*6],col)


def static_oblique(cam,tex):
    y,x=YI,XI
    l=218-56*((x-190)/517)**2-42*((y-226)/354)**2
    wall=np.stack([l,l*.81+10,l*.745+6],axis=-1)
    wall[x>604]*=.81
    # ray-plane intersection for the wood-laminate desk
    world=getfloor(cam)
    wx,wy=world[:,:,0],world[:,:,1]
    floor=(wy < 858+(wx+45)*.42)&(wy < 858-(wx+45)*.61)
    light=np.exp(-((wx+115)/363)**2-((wy-750)/325)**2)
    tab=np.stack([27+71*light,22+56*light,20+47*light],axis=2)
    tab+=.55*np.sin(wy[:,:,None]*4+np.sin(wx[:,:,None]*.02))
    backing=byte(np.where(floor[:,:,None],tab,wall))
    m=Mesh();shelf(m)
    _,rgb,_=raster(m.join(),cam,tex,2,backing)
    return blur(cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA),1.45),floor


def getfloor(cam):
    rays=np.stack([(XI-cam.offset[0])/cam.f,(YI-cam.offset[1])/cam.f,np.ones_like(XI)],axis=-1)@cam.R
    return (cam.center-rays*(cam.center[2]/np.minimum(-.01,rays[:,:,2:3]))).astype(np.float32)


def shade(mesh,cam,state):
    # Area-light approximation. Brushed hardware reflects a cool broad window;
    # diffuse wood albedos already contain the first-frame light falloff.
    tri,style,uv=mesh
    st=style.copy()
    center=tri.mean(1)
    n=norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))
    eye=norm(cam.center-center)
    dot=lambda a,b:(a*b).sum(1)
    n*=np.where(dot(n,eye)>=0,1.,-1.)[:,None]
    light=norm(np.array([.45,-.44,.82]))
    ds=dot(n,light)
    spec=np.maximum(0,dot(n,norm(eye+light)))
    rim=(1-np.clip(dot(n,eye),0,1))**3
    kind=style[:,4];tex=style[:,3]
    a=.76+.24*ds+.085*n[:,2]+.05*rim
    # frame and compartments
    a[(kind==FRAME)&(tex>0)]=1.0
    a[kind==INSERT]=(.74+.26*ds+.12*n[:,2])[kind==INSERT]
    a[(kind==PANEL)&(tex>0)]=.995-.34*max(0,np.sin(state[3]+state[4]))**1.45
    a[(kind==BLUE)&(tex>0)]=1.0
    a[kind==WEB]=(.74+.22*ds+.055*rim)[kind==WEB]
    a[kind==JAW]=(.71+.31*ds+.042*rim)[kind==JAW]
    a[kind==ARM]=(.46+.57*ds+.36*rim+.86*spec**6)[kind==ARM]
    a[kind==METAL]=(.42+.61*ds+1.03*spec**6+.1*rim)[kind==METAL]
    st[:,:3]*=np.clip(a[:,None],.28,1.60)
    mix=(kind==JAW)*(.18*spec**18+.045*rim)+(kind==ARM)*(.36*spec**14+.05*rim)+(kind==METAL)*(.52*spec**11)
    st[:,:3]+=mix[:,None]*[134,120,106]
    if cam.novel:
        st[(kind==BLUE)&(tex>0),:3]*=[1.01,.974,.82]
        st[kind==JAW,:3]*=[1.0,1.08,1.07]
    np.clip(st[:,:3],0,255,out=st[:,:3])
    return tri,st,uv


def shadow_polygon(cam,pts,sigma):
    layer=np.zeros((480,640),np.float32)
    pixels=cam.project(pts)
    hull=cv2.convexHull(np.int32(pixels))
    cv2.fillConvexPoly(layer,hull,1)
    return blur(layer,sigma)


def ground_light(cam,state,background,plane,mesh,tex):
    # Mirror the local geometry across z=0 and roughen, then add the contact
    # shadows at the supporting edges of the cabinet and robot pedestal.
    R,t=frames(state)[0]
    vertices=np.array([[x,y,z] for x in (0,-DEPTH) for y in (-W/2,W/2) for z in (0.,H)])@R.T+t
    diffuse=vertices-vertices[:,2:3]*[.30,-.21,1.]
    foot=vertices[::2].copy();foot[:,2]=0
    base=np.array([[x,y,0.] for x in (88.,196.) for y in (560.,636.)])
    ambient=shadow_polygon(cam,diffuse,17.)*.34
    ambient+=shadow_polygon(cam,foot,7.)*.42+shadow_polygon(cam,foot,1.5)*.48
    ambient+=shadow_polygon(cam,base,9.)*.55+shadow_polygon(cam,base,3.)*.49
    mirror=mesh[0]*np.array([1,1,-1])
    ids,refl,_=raster((mirror,mesh[1],mesh[2]),cam,tex)
    amount=(ids>0).astype(np.float32)
    strength=.34 if not cam.novel else .21
    # dark glossy finish with broad specular lobes
    reflected=blur(refl,6,3.8)
    a=blur(amount,6,3.8)
    back=background.astype('float32')
    mix=back*(1-(a*.83)[:,:,None])+reflected*strength
    mix*=np.maximum(.02,1-ambient)[:,:,None]
    back[plane]=mix[plane]
    return byte(back)


def shadows(ids,image,depth,cam,state,r):
    # Screen-space contact shading. Depth discontinuities cast a small soft
    # rim shadow on adjacent surfaces without darkening the wall plate.
    valid=ids!=0
    a=np.zeros((480,640),np.float32)
    for x,y in [(2,0),(-2,0),(0,-2),(0,2),(2,5),(-3,5),(5,1),(-5,1)]:
        dz=depth-np.roll(depth,(y,x),(0,1))
        a+=.042*np.clip((dz-1.8)*.34,0.,1.)*np.clip(1.25-dz/147.,0.,1.)
    a=blur(a,.95)
    # cast shadows from the gripper and folded pull onto the panel plane
    (R,t),(L,p)=frames(state)
    anchor=L@ANCHOR+p
    hand_pts=[]
    for i in [0,4]:
        for h in [0.,-17.,-40.,-65.]:
            center=r[i]+h*r[i+1]
            hand_pts.extend([center+9*r[i+3],center-9*r[i+3]])
    hand_pts=np.array(hand_pts)
    dst=(hand_pts-anchor)@L[:,0]
    direction=norm(-L[:,0]+.16*L[:,1]-1.12*L[:,2])
    shadow=hand_pts-np.outer(dst/direction.dot(L[:,0]),direction)
    power=np.clip(1.-max(0.,dst.min())/72.,0,1)*.3
    if power>.01:
        a+=(ids==PANEL)*power*shadow_polygon(cam,shadow,3.+max(0.,dst.min())*.1)
    web=state[5:8]
    end=web-direction*(web-anchor).dot(L[:,0])/direction.dot(L[:,0])
    points=[o+L[:,1]*s for o in (anchor,end) for s in (-7,7)]
    a+=(ids==PANEL)*.36*shadow_polygon(cam,points,2.4)
    a+=(ids==BLUE)*.24*shadow_polygon(cam,[t+R@[.5,y,z] for y in [-7,7] for z in (95,112)],2.3)
    a[~valid]=0
    return image*np.clip(1.-a[:,:,None],.3,1.)


class View:
    def __init__(self,first,state,tex,novel):
        self.cam=Camera(novel)
        self.tex=tex
        if novel:self.room,self.plane=static_oblique(self.cam,tex)
        else:self.room,self.plane=static_camera(first,state)
        self.noise=np.random.default_rng(237).normal(size=(480,640,1)).astype('float32')

    def frame(self,mesh,state,r):
        cam=self.cam
        lit=shade(mesh,cam,state)
        bg=ground_light(cam,state,self.room,self.plane,lit,self.tex)
        ids,im,z=raster(lit,cam,self.tex,2,bg)
        im=cv2.resize(im,(640,480),interpolation=cv2.INTER_AREA).astype(np.float32)
        ids=ids[::2,::2];z=z[::2,::2]
        im=shadows(ids,im,z,cam,state,r)
        im=blur(im,.62 if not cam.novel else .54)
        return byte(im+self.noise*1.15)


def render(out,first,mask,states,robot):
    atlas=textures(first,states[0])
    views=[View(first,states[0],atlas,b) for b in [False,True]]
    writers=[]
    try:
        for file in ['camera.mp4','novel.mp4']:
            writer=ff.write_frames(str(out/file),(640,480),pix_fmt_in='bgr24',fps=10,codec='libx264',
                             quality=None,input_params=['-threads','1'],
                             output_params=['-threads','1','-preset','veryfast','-crf','16','-movflags','faststart'])
            next(writer);writers.append(writer)
        for q,r in zip(states,robot):
            mesh=make_mesh(q,r)
            for camera,writer in zip(views,writers):
                writer.send(np.ascontiguousarray(camera.frame(mesh,q,r)))
    finally:
        for writer in writers:writer.close()
