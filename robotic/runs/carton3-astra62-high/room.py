from functools import lru_cache

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

from meshes import Canvas, tube
from scene import camera


from fixtures import BENCH_AXES, BENCH_ORIGIN, IDENTITY, stage


def rays(cam):
    y,x = np.indices((480,640),dtype=np.float64)
    return np.stack([(x-cam.principal[0])/cam.f,(y-cam.principal[1])/cam.f,np.ones_like(x)],axis=-1)@cam.rot


def trace(cam, solids):
    ray = rays(cam)
    nearest = np.full((480,640),1.e7)
    ids = np.full(nearest.shape,-1,np.int16)
    face = np.zeros_like(ids)
    for j,(_,lo,hi,_,axes,origin) in enumerate(solids):
        eye = (cam.center-origin)@axes
        local_ray = ray if axes is IDENTITY else ray@axes
        inv = 1/np.where(abs(local_ray)>1.e-8,local_ray,1.e-8)
        a,b = (lo-eye)*inv,(hi-eye)*inv
        entry = np.minimum(a,b)
        t = entry.max(-1)
        sel = (t>=0)&(t<nearest)&(t<=np.maximum(a,b).min(-1))
        ids[sel] = j
        face[sel] = entry[sel].argmax(-1)
        nearest[sel] = t[sel]
    return ray,ids,face,nearest


def curtain(bg,cam,ray):
    t = (-.40-cam.center[0])/np.minimum(-.0001,ray[...,0])
    wall = cam.center+t[...,None]*ray
    uv = camera.project(wall)
    # Sample the photographed folds. Repeat the clean left portion outside its field of view.
    sx = uv[:,:,0]
    reflect = np.mod(sx,434)
    tiled = np.minimum(reflect,434-reflect)+5
    sx = np.where((sx>0)&(sx<459),sx,tiled).astype('float32')
    sy = np.minimum(uv[:,:,1],264).astype('float32')
    img = cv2.remap(bg,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    img[wall[...,2]<-.66] = [56,56,55]
    return img


def paint_room(bg,cam,z):
    solids = stage(z)
    _,source_ids,_,source_depth = trace(camera,solids)
    ray,ids,face,depth = trace(cam,solids)
    world = cam.center+ray*depth[...,None]
    uv = camera.project(world).astype('float32')
    u,v = uv.transpose(2,0,1)
    observed = cv2.remap(bg,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    source = cv2.remap(source_ids,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=-2)
    source_z = cv2.remap(source_depth.astype('float32'),u,v,cv2.INTER_NEAREST)
    valid = (source==ids)&(abs(source_z-camera.coords(world)[...,2])<.018)
    margin = np.clip(np.minimum.reduce([u-1,638-u,v-1,478-v])/10.,0,1)
    img = curtain(bg,cam,ray)
    for j,(name,lo,hi,color,axes,origin) in enumerate(solids):
        sel = ids==j
        if not np.any(sel):
            continue
        p = (world[sel]-origin)@axes
        normal = face[sel]
        illum = np.choose(normal,[.82,.75,1.])
        base = color*illum[:,None]
        weight = np.zeros(len(p))
        if name=='worktop':
            grain = .45*np.sin(278*p[:,0])*np.cos(370*p[:,1])
            base += grain[:,None]
            weight = valid[sel]*margin[sel]*(normal==2)
            weight *= ~((v[sel]>410)&(u[sel]<112))
        elif name=='wood':
            a = np.mod(p[:,0]*420,78)
            b = np.mod(p[:,1]*610,96)
            rows = (297+np.minimum(a,78-a)).astype(int)
            cols = (102+np.minimum(b,96-b)).astype(int)
            grain = 1.65*np.cos(420*p[:,1]+3*np.sin(p[:,0]*7))+2*np.sin(78*p[:,1]+np.sin(p[:,0]*6))
            base = (.55*bg[rows,cols]+.45*color+grain[:,None])*illum[:,None]
            weight = valid[sel]*margin[sel]*(normal==2)
            weight *= ((u[sel]>24)|(v[sel]<345))&((u[sel]>117)|(v[sel]<420))
            weight *= ~((np.ptp(observed[sel],axis=1)<12)&(observed[sel].min(1)>161))
        elif name in ('rail','upright','back rail','mount rail'):
            axis = 0 if name in ('rail','mount rail') else (2 if name=='upright' else 1)
            a = np.where(normal==(axis+1)%3,(axis+2)%3,(axis+1)%3)
            q = np.arange(len(p))
            fraction = (p[q,a]-lo[a])/(hi[a]-lo[a]); slot = abs(fraction-.5)
            grain = 3*np.cos(3800*p[:,axis]+p[q,a]*82)
            base += (grain+9*np.cos(24*np.pi*fraction)-77*np.exp(-(slot/.082)**6)-13*np.exp(-((slot-.34)/.018)**2))[:,None]
        elif name=='deck':
            dx = np.mod(p[:,0]+.0125,.025)-.0125
            dy = np.mod(p[:,1]+.0125,.025)-.0125
            rad = np.hypot(dx,dy)
            hole = np.exp(-(rad/.0025)**4)
            glint = np.exp(-((rad-.003)/.0008)**2)*np.clip((dx-dy)/.003,-1,1)
            base += ((-67*hole+23*glint+3*np.cos(p[:,0]*3600))*(normal==2))[:,None]
        elif name=='cabinet':
            ridge = np.cos(p[:,2]*165)
            base += (3*np.cos(p[:,0]*1800)+5*ridge-15*(ridge>.98))[:,None]
        elif name=='controller':
            weight = valid[sel]*margin[sel]
        col = base*(1-weight[:,None])+observed[sel]*weight[:,None]
        img[sel] = col.clip(0,255).astype(np.uint8)

    canvas = Canvas(cam,img)
    canvas.depth[:] = np.where(ids>=0,1/depth,0.)
    draw_equipment(canvas)
    return canvas.image


@lru_cache(maxsize=1)
def equipment():
    from meshes import shaft
    from scipy.spatial.transform import Rotation
    geometry = []
    # Cable endpoints and intermediate heights use the photographed faceplate and rail as landmarks.
    paths = [
        ([(573,286,.232),(579,294,.215),(551,301,.222),(530,306,.247),(514,323,.252),(500,353,.206)],.0043,[43,40,43]),
        ([(588,291,.223),(587,310,.198),(568,321,.230),(551,353,.182),(541,399,.099),(533,462,-.05)],.0040,[178,181,183]),
        ([(609,293,.212),(606,305,.191),(572,311,.211),(535,321,.261),(516,347,.234),(500,377,.164)],.0063,[35,32,33]),
        ([(639,353,.199),(620,344,.218),(596,334,.242),(554,325,.273),(537,342,.259),(517,383,.155)],.0100,[45,40,39]),
        ([(638,371,.236),(627,391,.256),(611,422,.215),(600,476,.103),(598,520,.003)],.0090,[46,42,42]),
    ]
    for index,(nodes,radius,color) in enumerate(paths):
        points = np.array([camera.unproject(node[:2],node[2]) for node in nodes])
        local = (points-BENCH_ORIGIN)@BENCH_AXES
        x,y,h = local[-1]
        # The leads descend below the front extrusion and enter the cabinet.
        tail = [[x+.026,y-.007,h-.083],[x+.052,y+.002,-.13],
                [x+.11,.006,-.32],[x+.13,.030,-.36]]
        if index>=3:
            x0,y0,h0 = local[0]
            local = np.vstack([[1.24,.77,-.16],[1.20,.705,.12],[1.12,.62,.179],
                               [x0+.16,y0+.11,.185],[x0+.06,y0+.045,h0-.008],local])
        local = np.vstack([local,tail])
        points = BENCH_ORIGIN+local@BENCH_AXES.T
        length = np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        curve = CubicSpline(length,points)(np.linspace(0,length[-1],114))
        geometry.append((tube(curve,radius,color),IDENTITY,[0,0,0],13))
        if index<3:
            socket_rotation = BENCH_AXES@Rotation.from_euler('y',np.pi/2).as_matrix()
            x,y,h = local[0]
            for cx,rad,half,col in [(.329,.012,.004,[150,151,150]),(.338,.009,.007,[192,194,194]),
                                    (.349,radius*1.45,.005,[83,82,83])]:
                geometry.append((shaft(rad,half,col,.00075),socket_rotation,BENCH_ORIGIN+BENCH_AXES@[cx,y,h],14))
    # The projecting red cap sits proud of the top, even from the side.
    center = camera.unproject([607,258],.294)
    for height,rad,half,color in [(.281,.017,.003,[45,178,208]),(.290,.014,.006,[51,49,190]),(.296,.013,.002,[64,63,207])]:
        geometry.append((shaft(rad,half,color,.001),IDENTITY,[*center[:2],height],19))
    return geometry


def draw_equipment(canvas):
    for shape,rotation,center,shine in equipment():
        canvas.draw(shape,rotation,center,4,shine=shine)
