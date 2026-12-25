"""Metric background reconstruction and CPU depth-buffer compositing."""
from functools import lru_cache
import cv2
import numpy as np

from scene import CAM, FLOOR, unit, camera_at
from mesh import frame_buffers, raster
from models import arm, base_model, rope_mesh, nut_mesh

NOVEL = camera_at([-.47, -.005, .405], np.array([.015, -.19, .078]), 520.)
SHEET = np.int32([[69, 277], [319, 162], [551, 201], [446, 438]])
WALL_FOOT = np.array([[0.,153.], [324.,92.], [639.,132.]])
WALL_XYZ = CAM.on_plane(WALL_FOOT, np.full(3, FLOOR))
ELLIPSE = cv2.getStructuringElement


def material_texture(image, paper):
    # Quilt unobstructed granite in metres so its grain has the right size
    # in views that extend beyond the input photograph.
    iy, ix = np.indices((430, 630))
    step = .00044
    world = np.stack([-.215 + ix*step, -.399 + iy*step, np.full(ix.shape, FLOOR)], axis=-1)
    uv, z = CAM.project(world, True)
    a, b = uv.transpose(2, 0, 1)
    margin = cv2.dilate(paper, np.ones((19, 19), np.uint8))
    bare = ((z > .08) & (a > 3) & (a < 636) & (b > 233) & (b < 476)
            & (margin[b.astype(int).clip(0,479), a.astype(int).clip(0,639)] == 0)
            & ((a < 270) | (b > 350)))
    rect = sample(image, uv, cv2.BORDER_REFLECT_101)
    size = 54
    valid = cv2.erode(bare.astype('uint8'), np.ones((size+2, size+2), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    yy, xx = np.where(valid)
    if not len(yy):
        return cv2.resize(image[340:459, 4:68], (160, 240)), .00055
    n = 600
    accum = np.zeros((n+size, n+size, 3), 'f')
    weights = np.zeros(accum.shape[:2], 'f')
    window = np.outer(np.hanning(size), np.hanning(size)).astype('f') + .0001
    rng = np.random.default_rng(49)
    for i in range(0, n+1, 36):
        for j in range(0, n+1, 36):
            k = rng.integers(len(yy))
            y, x = yy[k]-size//2, xx[k]-size//2
            accum[i:i+size, j:j+size] += rect[y:y+size, x:x+size]*window[:,:,None]
            weights[i:i+size, j:j+size] += window
    crop = np.s_[24:n-24, 24:n-24]
    return (accum[crop] / weights[crop][:,:,None]).astype('uint8'), step


def sample(image, uv, border=cv2.BORDER_CONSTANT):
    return cv2.remap(image, np.clip(uv, -30000, 30000).astype('float32'), None,
                     cv2.INTER_LINEAR, borderMode=border)


def screen_rays(cam):
    yy, xx = np.indices((480, 640))
    return cam.rays(np.stack([xx, yy], axis=-1))


def floor_points(cam, ray):
    distance = (FLOOR-cam.eye[2]) / np.minimum(ray[:,:,2], -.001)
    return cam.eye + ray*distance[:,:,None]


def stone_at(texture, step, xy):
    coord = np.mod(xy/step, 2*(np.array(texture.shape[:2][::-1])-1))
    return sample(texture, coord, cv2.BORDER_REFLECT_101)


def blend(front, back, amount):
    return np.clip(back + amount[:,:,None]*(front.astype('float32')-back), 0, 255).astype('uint8')


def clean_background(image, mask, P, M, links, lat):
    fb = frame_buffers()
    raster(CAM, *arm(P,M,links,lat), fb, 2)
    robot = cv2.dilate((fb[0]>0).astype('uint8'), ELLIPSE(cv2.MORPH_ELLIPSE, (27,27)))
    rope = cv2.dilate(mask.astype('uint8'), ELLIPSE(cv2.MORPH_ELLIPSE, (33,33)))
    damaged = robot | rope
    paper = np.zeros(mask.shape, 'uint8')
    cv2.fillConvexPoly(paper, SHEET, 1)
    texture, step = material_texture(image, paper)
    xy = floor_points(CAM, screen_rays(CAM))[:,:,:2]
    stone = stone_at(texture, step, xy)
    yy, xx = np.indices(mask.shape)
    horizon = np.interp(xx, WALL_FOOT[:,0], WALL_FOOT[:,1])
    granite = (yy>horizon) & (paper==0)
    basebuf = frame_buffers(1, True)
    raster(CAM, *base_model(), basebuf, 3)
    base = basebuf[0]>0
    repair = cv2.inpaint(image, damaged, 5, cv2.INPAINT_TELEA)
    # Match low-frequency illumination to the local exposed stone. Granite
    # has much more high-frequency contrast than an inpainted solid color.
    known = (granite & ~base & (damaged==0)).astype('float32')
    weight = cv2.GaussianBlur(known, (0,0), 20)
    local = cv2.GaussianBlur(image*known[:,:,None], (0,0), 20) / np.maximum(.001,weight[:,:,None])
    offset = (local - cv2.GaussianBlur(stone.astype('float32'), (0,0), 18)).clip(-30,30)
    corrected = np.clip(stone+offset*np.minimum(1,weight*8)[:,:,None], 0, 255)
    repair[granite] = corrected[granite]
    repair[base] = basebuf[2][base]
    wall = ~granite & (paper==0) & ~base
    wallcolor = np.median(image[7:76,250:312].reshape(-1,3), axis=0)
    noise = np.random.default_rng(51).normal(0,1.7,yy.shape)
    repair[wall] = np.clip(wallcolor + noise[wall,None] + (yy[wall,None]-40)*.035, 0, 255)
    # Transport clean paper colors along each projected line of the ruling.
    clean = (paper>0) & (damaged==0)
    xy = np.argwhere((paper>0) & (damaged>0))[:,::-1]
    pending = np.ones(len(xy), bool)
    direction = unit(xy - [-540.,18.])
    for delta in range(3,141,2):
        if not pending.any():
            break
        for sign in [-1,1]:
            ij = np.rint(xy+delta*sign*direction).astype(int)
            a, b = ij[:,0].clip(0,639), ij[:,1].clip(0,479)
            sel = pending & clean[b,a]
            repair[xy[sel,1], xy[sel,0]] = image[b[sel],a[sel]]
            pending[sel] = False
    mix = cv2.GaussianBlur(damaged.astype('f'), (7,7), 1.35)
    background = blend(repair, image, mix)
    # Source pixels near the fixed base are also occluded for texture mapping.
    base_margin = cv2.dilate(base.astype('uint8'), ELLIPSE(cv2.MORPH_ELLIPSE,(35,35)))
    valid = (robot==0) & (base_margin==0)
    valid[:2] = valid[-2:] = False
    valid[:,:2] = valid[:,-2:] = False
    return background, (texture, step, valid, horizon, wallcolor)


def novel_background(clean, material):
    texture, step, valid, horizon, wallcolor = material
    ray = screen_rays(NOVEL)
    world = floor_points(NOVEL, ray)
    env = stone_at(texture, step, world[:,:,:2])
    yy = np.indices(valid.shape)[0]
    is_wall = np.zeros(valid.shape, bool)
    is_backsplash_wall = np.zeros(valid.shape, bool)
    wall_source = world.copy()
    # Intersect the new rays with the two vertical walls meeting at the corner.
    # The nearer intersection wins. The back wall has a granite backsplash.
    depth = np.where(ray[:,:,2]<0, (FLOOR-NOVEL.eye[2])/np.minimum(ray[:,:,2],-.001), 1e6)
    noise = np.random.default_rng(21).normal(0,1.4,valid.shape)
    for i in range(2):
        a,b = WALL_XYZ[i:i+2]
        tangent = unit(b[:2]-a[:2])
        normal = np.array([tangent[1],-tangent[0]])
        denom = ray[:,:,:2]@normal
        dist = ((a[:2]-NOVEL.eye[:2])@normal)/np.where(abs(denom)>.00001, denom, .00001)
        xyz = NOVEL.eye + ray*dist[:,:,None]
        take = (dist>0) & (dist<depth)
        h = xyz[:,:,2]-FLOOR
        stone = stone_at(texture,step,np.stack([xyz[:,:,:2]@tangent,-h],axis=-1))
        light = np.clip(wallcolor + np.clip(h,-.1,.5)[:,:,None]*8 + noise[:,:,None],0,255)
        along = (xyz[:,:,:2]-a[:2])@tangent
        # Reflect the photographed part of the backsplash along its length.
        # This keeps the grain scale and counter lighting continuous outside
        # the field of the reference camera.
        period = .87*np.linalg.norm(b[:2]-a[:2])
        mirrored = period-np.abs(np.mod(along,2*period)-period)
        source = xyz.copy()
        source[:,:,:2] = a[:2]+mirrored[:,:,None]*tangent
        wall_source[take] = source[take]
        surface = np.where(((i==1)&(h<.137))[:,:,None], stone*.91, light)
        env[take] = surface[take]
        world[take] = xyz[take]
        depth[take] = dist[take]
        is_wall[take] = True
        is_backsplash_wall[take] = (i==1)
    uv, z = CAM.project(world,True)
    # Only the metric sheet and tape carry a distinctive pattern on the
    # table. The grazing-angle source image undersamples distant granite.
    sheet = np.zeros(valid.shape,'uint8')
    cv2.fillConvexPoly(sheet,SHEET,255,cv2.LINE_AA)
    for tape in ([[419,440],[425,421],[457,430],[450,454]],
                 [[309,158],[324,157],[333,162],[315,164]]):
        cv2.fillConvexPoly(sheet,np.int32(tape),255,cv2.LINE_AA)
    alpha = sample(sheet,uv).astype('f')/255 * (~is_wall) * (z>.015)
    env = blend(sample(clean,uv),env,alpha)
    uv,z = CAM.project(wall_source,True)
    wall_conf = cv2.distanceTransform((valid & (yy<=horizon+3)).astype('uint8'),cv2.DIST_L2,3)
    weight = np.clip(sample(wall_conf,uv)/12.,0,1) * is_backsplash_wall * (z>.015)
    env = blend(sample(clean,uv),env,weight)
    vertices,triangles,_ = base_model()
    shadow = frame_buffers(.5)
    raster(NOVEL,cast_to_floor(vertices),triangles,None,shadow,1)
    darkness = cv2.GaussianBlur(shadow[0].astype('float32'),(0,0),3.5)
    darkness = cv2.resize(darkness,(640,480),interpolation=cv2.INTER_LINEAR)
    return (env*(1-.24*darkness[:,:,None])).astype('uint8')


def cast_to_floor(points):
    result = points.copy()
    h = np.maximum(0,result[:,2]-FLOOR)
    result[:,0] += .20*h
    result[:,1] += .10*h
    result[:,2] = FLOOR
    return result


def arm_shadow(cam, links, pads, axes):
    # A broad overhead source gives the suspended links a wide penumbra and
    # the pads a narrower shadow as they approach the sheet.
    soft = np.zeros((240,320),'uint8')
    segments = [(links[0],links[1],.021),(links[1],links[2],.021),
                (links[2],pads[0]-.055*axes[0,:,0],.020)]
    for p,m in zip(pads,axes):
        segments.append((p-.060*m[:,0],p+.007*m[:,0],.011))
    for a,b,radius in segments:
        pts = np.stack([a,b]);h = max(0.,pts[:,2].mean()-FLOOR)
        uv,z = cam.project(cast_to_floor(pts),True)
        if z.min()<.05:
            continue
        line = np.rint(uv*.5).astype(int)
        strength = int(43*np.exp(-h/.23))
        width = max(1,round(cam.f*(radius+.065*h)/z.mean()))
        cv2.line(soft,tuple(line[0]),tuple(line[1]),strength,width,cv2.LINE_AA)
    shadow = cv2.GaussianBlur(soft,(0,0),4.2)
    return cv2.resize(shadow,(640,480),interpolation=cv2.INTER_LINEAR)


def ground_shadow(cam, x, r, background, links, pads, axes):
    shadow = np.zeros((480,640),'uint8')
    points = x.copy()
    height = np.maximum(0, points[:,2]-FLOOR)
    points[:,0] += .20*height
    points[:,1] += .10*height
    points[:,2] = FLOOR
    uv,z = cam.project(points,True)
    for i in range(len(r)-1):
        if z[i]<.06 or height[i]>.14:
            continue
        strength = int(58*np.exp(-max(0.,height[i]-.003)/.040))
        radius = int(np.clip(cam.f*(r[i]+.035*height[i])/z[i],1,16))
        cv2.line(shadow, tuple(uv[i].astype(int)), tuple(uv[i+1].astype(int)),
                 strength, 2*radius, cv2.LINE_AA)
    if z[-1]>.04 and height[-1]<.14:
        strength = int(67*np.exp(-max(0.,height[-1]-.010)/.045))
        cv2.circle(shadow, tuple(uv[-1].astype(int)), max(2,int(cam.f*.010/z[-1])), strength,-1,cv2.LINE_AA)
    shadow = cv2.GaussianBlur(shadow,(11,11),2.7)
    shadow = np.maximum(shadow,arm_shadow(cam,links,pads,axes))
    return (background*(1-shadow[:,:,None]/255.)).astype('uint8')


def fast_rope(x, r, br, ring_axes, material_normal, color, spread):
    cord = rope_mesh(x[:-1], r, material_normal, color, spread)
    up,side,axis = ring_axes.T
    return cord, nut_mesh(x[-1],axis,up,side,br)


@lru_cache(maxsize=4)
def static_buffers(cam, color, draw_base):
    fb = frame_buffers(1,color)
    rays = screen_rays(cam)
    downward = rays[:,:,2] < -.0001
    fb[1][downward] = (FLOOR-cam.eye[2])/rays[:,:,2][downward]
    raster(cam,*base_model(),fb,3)
    if not draw_base:
        # The recorded background already contains the fixed mount. Keep its
        # depth so that it can still occlude material behind it.
        fb[0].fill(0)
        if color:
            fb[2].fill(0)
    return fb


def camera_frame(cam, robot, objects, draw_base=False, background=None):
    color = background is not None
    static = static_buffers(cam,color,draw_base)
    fb = tuple(a.copy() if a is not None else None for a in static)
    raster(cam,*robot,fb,2)
    for obj in objects:
        raster(cam,*obj,fb,1)
    ids,_,rgb = fb
    visible = ids==1
    if not color:
        return visible,None
    # Filter premultiplied foreground to reproduce the camera's soft edge.
    rgb = cv2.GaussianBlur(rgb,(3,3),.62)
    alpha = cv2.GaussianBlur((ids>0).astype('float32'),(3,3),.62)
    frame = np.clip(rgb+background*(1-alpha[:,:,None]),0,255).astype('uint8')
    return visible,frame


def first_view_albedo(robot, image, mask):
    """Fit color detail on the robot vertices visible in the supplied view."""
    v,t,c = robot
    fb = frame_buffers()
    raster(CAM,v,t,None,fb,2)
    uv,z = CAM.project(v,True)
    ij = np.rint(uv).astype(int)
    x,y = ij[:,0].clip(0,639),ij[:,1].clip(0,479)
    foreground = (fb[0]>0) & ~mask
    edge = cv2.distanceTransform(foreground.astype('uint8'),cv2.DIST_L2,3)
    weight = np.clip((edge[y,x]-1)/4,0,1)
    weight *= (ij[:,0]==x)&(ij[:,1]==y)&(z>.02)
    weight *= np.clip(1-abs(fb[1][y,x]-z)/.004,0,1)
    # Combine subpixel color with the multi-view estimate, keeping the
    # latter on hidden surfaces and across uncertain silhouette boundaries.
    xy = np.clip(uv,[0.,0.],[638.99,478.99]);lo = xy.astype(int)
    wx,wy = (xy-lo).T[:,:,None];a,b = lo.T
    observed = ((1-wx)*(1-wy)*image[b,a]+wx*(1-wy)*image[b,a+1]
                +(1-wx)*wy*image[b+1,a]+wx*wy*image[b+1,a+1])
    delta = observed-c
    mismatch = np.linalg.norm(delta,axis=1)
    weight *= .85/(1+(mismatch/205.)**2)
    return (weight[:,None]*delta).astype('float32')
