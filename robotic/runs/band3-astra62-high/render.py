import cv2 as cv
import numpy as np
from geometry import *
from mesh import *


def lookat(eye,point,f):
    forward=normalize(point-eye)
    right=normalize(np.cross(forward,UP))
    down=np.cross(forward,right)
    return Camera(eye,np.stack([right,down,forward]),f,np.array([320.,241.]),0.)

NOVEL=lookat(np.array([-.115,-.504,.315]),np.array([.194,.002,.061]),628.)

def plates(first,band,projected=None):
    f=first.astype(float)
    purple=(f[:,:,0]-f[:,:,1]>42)&(f[:,:,0]-f[:,:,2]>34)&(f[:,:,0]>105)
    purple=cv.dilate(purple.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9)))
    contours=cv.findContours(purple,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    arm=np.zeros(band.shape,np.uint8)
    for c in contours:
        if cv.contourArea(c)>28:
            cv.drawContours(arm,[cv.convexHull(c)],0,255,-1)
    if projected is not None:
        arm |= cv.dilate(projected.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(11,11)))
    # Interpolate the panel colors along rows. Corresponding hinge strips
    # supply fasteners obscured in the input image.
    mask=cv.dilate((band>0).astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(21,21)))|arm
    h,w=mask.shape
    cols=np.arange(w)
    filled=first.copy()
    rng=np.random.default_rng(12)
    for y in range(h):
        use=mask[y]>0
        known=~use
        if not use.any() or known.sum()<2:
            continue
        for ch in range(3):
            filled[y,use,ch]=np.interp(cols[use],cols[known],f[y,known,ch]).clip(0,255).astype('uint8')
    smooth=cv.GaussianBlur(filled,(0,0),3.4)
    smooth=np.uint8(np.clip(smooth.astype(float)+rng.normal(0,.7,(h,w,1)),0,255))
    blend=cv.GaussianBlur((mask>0).astype('float32'),(0,0),2.3)
    blend=np.maximum(blend,(band>0)|(arm>0))[:,:,None]
    plate=np.uint8(first*(1-blend)+smooth*blend)
    for x0,x1 in [(181,401),(401,181)]:
        ys=slice(210,240)
        xs=slice(x0,x0+87)
        other=slice(x1,x1+87)
        valid=(mask[ys,xs]>0)&(mask[ys,other]==0)
        plate[ys,xs][valid]=first[ys,other][valid]
    return plate,arm

def cylinder(start,axis,radius,length,c,n=52):
    axis=normalize(axis)
    right=normalize(np.cross(axis,UP))
    top=np.cross(axis,right)
    phi=np.arange(n)*2*np.pi/n
    radial=np.cos(phi)[:,None]*right+np.sin(phi)[:,None]*top
    bevel=min(.00065,.16*length)
    light=normalize(np.array([-.65,-.38,.8]))
    vertices=[]
    colors=[]
    for x,r,tilt in [(0,radius-bevel,-1.),(.35*bevel,radius-.18*bevel,-.60),
                     (bevel,radius,0.),(length-bevel,radius,0.),
                     (length-.35*bevel,radius-.18*bevel,.60),(length,radius-bevel,1.)]:
        normal=radial*np.sqrt(1-tilt*tilt)+axis*tilt
        diffuse=np.maximum(0,normal@light)
        gloss=np.maximum(0,normal@normalize(light+UP*.7))**18
        vertices.append(start+x*axis+r*radial)
        colors.append(np.array(c)*(.66+.34*diffuse[:,None])+gloss[:,None]*14)
    ids=np.arange(6*n).reshape(6,n)
    i=ids[:-1].ravel()
    j=np.roll(ids[:-1],-1,axis=1).ravel()
    end=np.arange(n)
    following=np.roll(end,-1)
    faces=np.vstack([np.stack(tri,1) for tri in [(i,j,i+n),(j,j+n,i+n),
        (np.full(n,6*n),following,end),(np.full(n,6*n+1),end+5*n,following+5*n)]])
    return np.vstack(vertices+[[start,start+axis*length]]),faces,np.vstack(colors+[[colors[0][0],colors[-1][0]]])

def boxmesh(center,axes,size,color):
    signs=np.array([[i,j,k] for i in [-1,1] for j in [-1,1] for k in [-1,1]])
    v=center+(signs*size)@axes.T
    quads=[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]
    f=np.array(quads)
    f=np.concatenate([f[:,[0,1,2]],f[:,[0,2,3]]])
    return v,f,np.broadcast_to(color,v.shape).copy()

def fixture(cam,plate,real):
    y,x=np.indices((480,640))
    uv=np.stack([x,y],-1)
    rays=cam.rays(uv)
    eye=cam.eye
    def plane(origin,n):
        den=rays@n
        return np.where(abs(den)>.0001,(origin-eye)@n/np.where(abs(den)>.0001,den,1),1e4)
    tf=plane(BASE,UP)
    floor=eye+rays*tf[...,None]
    ax=(floor-BASE)@A
    by=(floor-BASE)@B
    on=(abs(by)<WIDTH/2)&(ax<=.002)&(ax>-.30)
    depth_floor=np.where(on,tf,plane(BASE-UP*.006,UP))
    tw=plane(BASE,A)
    wall=eye+rays*tw[...,None]
    dw=(wall-BASE)
    wallhit=(tw>.01)&(abs(dw@B)<WIDTH*.5)&(dw[:,:,2]>=0)&(dw[:,:,2]<.232)
    depth=np.where(wallhit & (tw<depth_floor),tw,depth_floor)
    depth=np.where(depth>.015,depth,1000).astype('float32')
    ids=np.zeros(depth.shape,'uint8')
    if real:
        img=plate.copy()
    else:
        xyz=eye+rays*depth[...,None]
        puv=CAM.project(xyz)
        iswall=wallhit&(tw<depth_floor)
        u=(xyz-BASE)@B
        ax=(xyz-BASE)@A
        z=xyz[:,:,2]-FLOOR
        # Continue the wood grain sampled from the first image across the table.
        wood=plate[8:164,4:106].astype('float32')
        smooth=cv.GaussianBlur(wood,(0,0),12)
        wood=np.uint8(np.clip((wood-smooth)*.85+np.array([166.,186.,198.])+smooth*.085,0,255))
        def mirror(x,n):
            return n-abs(n-np.mod(x,2*n))
        wx=mirror(u*1520+5*np.sin(ax*16)+3*np.sin(u*50+ax*10),wood.shape[1]-1)
        wy=mirror(ax*1260+19*np.sin(u*17)+6*np.sin(ax*34+u*7),wood.shape[0]-1)
        img=cv.remap(wood,wx.astype('float32'),wy.astype('float32'),cv.INTER_LINEAR)
        img=np.uint8(np.clip(img.astype(float)*.88+8,0,255))
        # The base panel has well observed texture. Clamp near the perimeter to
        # keep the surrounding wood off the black plastic sides.
        base=on & ~iswall
        uv=CAM.project(BASE+np.clip(ax,-.292,-.002)[:,:,None]*A+np.clip(u,-.142,.143)[:,:,None]*B)
        clean=plate.copy()
        green=(plate[:,:,1].astype(float)>plate[:,:,0]*1.25+10)&(plate[:,:,1].astype(float)>plate[:,:,2]*1.3+10)
        green=cv.dilate(green.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(13,13)))>0
        for row,occluded in zip(clean,green):
            keep=~occluded
            if np.any(occluded) and np.any(keep):
                for ch in range(3):
                    row[occluded,ch]=np.interp(np.flatnonzero(occluded),np.flatnonzero(keep),row[keep,ch])
        sample=cv.remap(clean,uv[:,:,0].astype('float32'),uv[:,:,1].astype('float32'),cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        img[base]=sample[base]
        # Perforated upper panel, with a joint between its two halves.
        spacing=.0142
        ry=np.mod(u+.5*spacing,spacing)-.5*spacing
        rz=np.mod(z+.5*spacing,spacing)-.5*spacing
        dist=np.sqrt(ry**2+rz**2)
        hole=np.clip((dist-.0011)/.00055,0.,1.)
        wall_light=(.81+.16*np.clip(z/.22,0,1)+.07*np.cos((u+.04)*13))
        edge=np.clip(abs(u)/.0014,.56,1.)
        gray=wall_light*edge*(.42+.58*hole)+.14*np.exp(-((dist-.00165)/.00042)**2)*np.maximum(0.,rz/.002)
        noise=np.random.default_rng(25).normal(0,.6,depth.shape)
        wall_color=np.clip(gray[:,:,None]*np.array([35,34,30])+noise[:,:,None],0,255)
        img[iswall]=wall_color[iswall]
        img[depth>100]=[140,145,145]
        # Visible edge faces of the folded fixture.
        axes=np.stack([A,B,UP],axis=1)
        for center,halves in [(BASE-A*.15-UP*.0032,[.150,WIDTH/2,.003]),(BASE+A*.0031+UP*.116,[.003,WIDTH/2,.116])]:
            v,f,c=boxmesh(center,axes,np.array(halves),[33,32,29])
            triangles(cam,depth,ids,img,0,v,f,c)
    for p in PEGS:
        for geometry in [cylinder(p,-A,STEM_RADIUS,LENGTH-.004,[106,202,30]),cylinder(p-A*(LENGTH-CAP_LEN),-A,CAP_RADIUS,CAP_LEN,[115,218,35])]:
            v,f,c=geometry
            triangles(cam,depth,ids,None if real else img,2,v,f,c)
    return depth,ids,img

from arm import build_models, robot_mesh as arm

arm_meshes=build_models
