import cv2
import numpy as np

from meshes import grid_faces, mesh
from room import paint_room as novel_plate
from scene import Camera, camera


def face_mesh(corners, normal):
    u,v = np.meshgrid(np.linspace(0,1,9),np.linspace(0,1,9),indexing='ij')
    uv = np.column_stack([u.ravel(),v.ravel()])
    points = corners[0]+uv[:,:1]*(corners[1]-corners[0])+uv[:,1:]*(corners[3]-corners[0])
    return mesh(points,np.broadcast_to(normal,points.shape),grid_faces(9,9),[255]*3,uv)


# Diffuse response of kraft board under the fixed room lights. Each row gives
# BGR coefficients for a low-order spherical harmonic in the world normal.
PAPER_LIGHT = np.array([[106.08,129.30,146.37],[11.58,.75,-.41],[-14.44,.70,8.11],
                        [-19.91,-12.30,-3.43],[-3.17,-5.24,-9.54],[16.83,18.85,20.76],
                        [-9.29,-.75,1.21],[-15.41,-3.51,.49],[6.40,6.30,5.51]])


def paper_light(normal):
    n = np.atleast_2d(normal)
    x,y,z = n.T
    basis = np.column_stack([np.ones(len(n)),x,y,z,x*y,x*z,y*z,x*x-y*y,3*z*z-1])
    return np.clip((basis @ PAPER_LIGHT)/PAPER_LIGHT[0],.65,1.38)


def paper_texture(color, axis, sign, rng, width):
    y,x = np.indices((width,width))
    grain = rng.normal(0,1.2,(width,width))
    fibers = cv2.resize(rng.normal(0,.8,(52,124)).astype('float32'),(width,width))
    mottling = cv2.resize(rng.normal(0,1.,(11,9)).astype('float32'),(width,width),interpolation=cv2.INTER_CUBIC)
    edge = np.minimum.reduce([x,y,width-1-x,width-1-y])
    tone = grain+fibers+mottling-7*np.exp(-edge/1.05)
    patch = (color+tone[:,:,None]).clip(0,255).astype('uint8')
    if axis==2 and sign<0:
        # Interlocking bottom flaps meet along a diagonal cut with a central tongue.
        crease = np.float32([[.01,.01],[.26,.49],[.72,.49],[.99,.99]])*(width-1)
        crease = crease.astype('int32')
        for n,(a,b) in enumerate(zip(crease,crease[1:])):
            dark = tuple((color*(.91 if n==1 else .79)).astype(int).tolist())
            light = tuple((color*1.045).astype(int).tolist())
            cv2.line(patch,a+[0,1],b+[0,1],light,1,cv2.LINE_AA)
            cv2.line(patch,a,b,dark,2 if n!=1 else 1,cv2.LINE_AA)
        cv2.line(patch,crease[2],(width-2,2),tuple((color*.95).astype(int).tolist()),1,cv2.LINE_AA)
    elif axis==2 and sign>0:
        # A lid hidden in the first photograph still carries the corner label.
        # Its printed bars and fine lettering are generated in panel coordinates.
        x0,x1 = int(.66*width),width-2
        y0,y1 = 1,int(.32*width)
        stock = np.clip(color+np.array([83,73,64]),0,246)
        patch[y0:y1,x0:x1] = (stock+grain[y0:y1,x0:x1,None]*.65).clip(0,255)
        ink = tuple(np.round(stock*.49).astype(int).tolist())
        sx = x0+5
        while sx<x1-5:
            thickness = int(rng.integers(1,3))
            cv2.line(patch,(sx,y0+11),(sx,y1-15),ink,thickness,cv2.LINE_AA)
            sx += thickness+int(rng.integers(2,4))
        for y in (y0+5,y1-9,y1-5):
            for x in range(x0+6,x1-7,5):
                cv2.line(patch,(x,y),(x+int(rng.integers(1,4)),y),tuple((stock*.70).astype(int).tolist()),1)
    elif axis==0:
        for dx in (.16,.84):
            cv2.ellipse(patch,(int(width*dx),int(width*.21)),(2,3),0,0,360,
                        tuple((color*.87).astype(int).tolist()),-1,cv2.LINE_AA)
    return np.ascontiguousarray(patch)


def box_faces(half, origin, rotation, first, mask):
    rng = np.random.default_rng(173)
    width = 192
    dst = np.float32([[0,0],[width-1,0],[width-1,width-1],[0,width-1]])
    valid = cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))
    records, samples = [], []
    for axis in range(3):
        for sign in (-1,1):
            normal = np.eye(3)[axis]*sign
            corners = np.tile(normal,(4,1))
            corners[:,(axis+1)%3] = [-1,1,1,-1]
            corners[:,(axis+2)%3] = [-1,-1,1,1]
            corners *= half
            world = corners @ rotation.T + origin
            world_normal = normal @ rotation.T
            H = cv2.getPerspectiveTransform(camera.project(world).astype('float32'),dst)
            inside = cv2.warpPerspective(valid,H,(width,width),flags=cv2.INTER_NEAREST).astype(bool)
            patch, correction = None,np.ones(3)
            if (camera.center-world.mean(0)) @ world_normal > .055 and inside.mean()>.5:
                patch = cv2.warpPerspective(first,H,(width,width),borderMode=cv2.BORDER_REPLICATE)
                if not inside.all():
                    patch = cv2.inpaint(patch,(~inside).astype('uint8'),4,cv2.INPAINT_TELEA)
                patch = cv2.copyMakeBorder(patch[3:-3,3:-3],3,3,3,3,cv2.BORDER_REPLICATE)
                correction = 1/paper_light(world_normal)[0]
                samples.append(np.median(patch[8:-8,8:-8],axis=(0,1))*correction)
            records.append((axis,sign,face_mesh(corners,normal),patch,correction))
    color = (.82*np.median(samples,axis=0)+.18*PAPER_LIGHT[0]) if samples else PAPER_LIGHT[0]
    return [(shape, paper_texture(color,axis,sign,rng,width) if patch is None else patch,correction)
            for axis,sign,shape,patch,correction in records]


TAPE = [
    [[292,368],[357,370],[357,377],[290,375]],
    [[288,374],[300,375],[290,430],[278,433]],
    [[360,369],[370,375],[378,440],[364,436]],
    [[279,426],[377,434],[380,443],[281,436],[277,433]],
]


def clean_plate(first,mask,robot_pixels):
    yy,xx = np.indices(mask.shape)
    back = yy < 274+(xx-207)*.031
    bg = first.copy()
    # The neighboring tabletop occasionally has a foreground visitor at its far left.
    ycc = cv2.cvtColor(first,cv2.COLOR_BGR2YCrCb)
    skin = (xx<64)&(yy>88)&(yy<267)&(ycc[:,:,1]>142)&(ycc[:,:,2]<119)&(ycc[:,:,0]>46)
    if skin.sum()>90:
        sy,sx = np.nonzero(skin)
        bound = min(84,sx.max()+10)
        select = (xx<bound)&(yy>sy.min()-22)&(yy<288)
        srcx = np.clip(2*bound-xx,0,639).astype('float32')
        srcy = (yy+.025*(srcx-xx)).astype('float32')
        patch = cv2.remap(first,srcx,srcy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        alpha = cv2.GaussianBlur(select.astype('float32'),(0,0),2)[:,:,None]
        bg = ((1-alpha)*bg+alpha*patch).astype('uint8')

    close = cv2.dilate(robot_pixels,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19)))>0
    near = cv2.dilate(robot_pixels,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(39,39)))>0
    gray = cv2.cvtColor(first,cv2.COLOR_BGR2GRAY)
    mount_region = (xx>226)&(xx<430)&(yy>24)
    bright = (near|mount_region)&back&(gray>72)
    robot = close|(cv2.dilate(bright.astype('uint8'),np.ones((7,7),np.uint8))>0)
    robot |= (xx>243)&(xx<403)&(yy>191)&(yy<300)
    for x in np.flatnonzero((robot&back).any(0)):
        col = robot[:,x]&back[:,x]
        src = np.flatnonzero((~col)&back[:,x])
        dst = np.flatnonzero(col)
        if len(src) and len(dst):
            fade = np.exp(-np.maximum(dst-src[-1],0)/128)
            for ch in range(3):
                bg[dst,x,ch] = np.interp(dst,src,first[src,x,ch])*fade
    # Fill the work surface under the mount and the hand. Row-wise interpolation
    # retains its measured brightness gradient, including the rear edge of the table.
    surface = robot&(~back)
    for y in np.flatnonzero(surface.any(1)):
        row = surface[y]
        loc = np.flatnonzero(row)
        good = np.flatnonzero((~row)&(~mask[y])&(~back[y])&(gray[y]>105))
        if not len(good):
            continue
        for ch in range(3):
            col = cv2.medianBlur(first[y:y+1,:,ch].copy(),5).ravel()
            bg[y,loc,ch] = np.interp(loc,good,col[good])

    broad = cv2.dilate(mask.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(59,49)))
    blue = (first[:,:,0].astype(float)>first[:,:,2]*1.30)&(xx>263)&(xx<394)&(yy>351)
    exclude = broad | cv2.dilate(blue.astype('uint8'),np.ones((5,5),np.uint8))
    clean = bg.copy()
    for y in np.flatnonzero(broad.any(1)):
        xs = np.flatnonzero(broad[y])
        good = np.flatnonzero((exclude[y]==0)&(xx[y]>200)&(xx[y]<484))
        left = good[good<xs[0]][-18:]
        right = good[good>xs[-1]][:18]
        a = np.median(bg[y,left],0) if len(left) else np.median(bg[y,205:223],0)
        b = np.median(bg[y,right],0) if len(right) else a
        t = ((xs-xs[0])/max(xs[-1]-xs[0],1))[:,None]
        clean[y,xs] = (1-t)*a+t*b

    tape_color = np.median(first[blue],axis=0) if blue.any() else np.array([210,135,80])
    for polygon in TAPE:
        strip = np.zeros(mask.shape,np.uint8)
        cv2.fillPoly(strip,[np.int32(polygon)],255,lineType=cv2.LINE_AA)
        sample = blue&(strip>220)&(~mask)
        color = np.median(first[sample],0) if sample.sum()>20 else tape_color
        a = (strip.astype('float32')/255)[:,:,None]
        clean = np.uint8((1-a)*clean+a*color)
    weight = np.clip(cv2.distanceTransform(broad,cv2.DIST_L2,3)/6,0,1)[:,:,None]
    bg = np.uint8((1-weight)*bg+weight*clean)
    bg[blue&(~mask)] = first[blue&(~mask)]
    return bg


def novel_camera():
    center = np.array([1.14,-.60,.93])
    forward = np.array([.285,-.005,.34])-center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward,[0.,0.,1.])
    right /= np.linalg.norm(right)
    return Camera(center,[right,np.cross(forward,right),forward],564,[320,239])
