from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from appearance import box_faces, paper_light, clean_plate, novel_camera, novel_plate
from arm import fk
from meshes import ROOT, Canvas, combine, grid_faces, ellipsoid, mesh, place, rounded, shaft, tube
from scene import Camera, VERT, camera
from room import stage, trace, draw_equipment

IDENTITY = np.eye(3)


def hand_mesh(name, kind, size, material):
    if material == 'pad':
        # The white rubber cap has parallel cheeks and a rounded nose.
        shape = rounded(size,[229,239,242],min(size[1:])*.60)
        vertices = shape[0].copy()
        radial = 1.0-.055*(vertices[:,0]/size[0])
        vertices[:,1:3] *= radial[:,None]
        return vertices,shape[1]
    if material == 'palm':
        parts = [rounded(size, [31, 30, 27], .0035),
                 place(rounded([.035,.055,.005], [28,27,25]), [.001,0,-.017])]
        for x in (-.026,.026):
            for y in (-.046,.046):
                parts.append(place(shaft(.0023,.0008,[115,117,118]), [x,y,-.022]))
        for y in (-.043,0.,.043):
            parts.append(place(rounded([.011,.014,.0024],[42,39,40],.002),[.027,y,-.017]))
            for sy in (-.008,.008):
                parts.append(place(shaft(.0017,.0007,[101,101,99]),[.030,y+sy,-.0198]))
        return combine(parts)

    x, y, z = size
    parts = [rounded([x*.91,y*.93,z*.90], [35,32,35], .003)]
    side = Rotation.from_euler('x', np.pi/2).as_matrix()
    for sign in (-1,1):
        parts.append(place(rounded([x*.89,.0013,z*.81], [26,23,25],.0008), [0,sign*y,0]))
        hub = [-x*.47,sign*(y+.0017),0]
        parts.append(place(shaft(z*.61,.0013,[61,56,54]),hub,side))
        parts.append(place(shaft(.0024,.0013,[153,155,149]),[hub[0],sign*(y+.0029),0],side))
        for h in (-.51*z,.51*z):
            parts.append(place(shaft(.0016,.0008,[115,118,119]), [x*.57,sign*(y+.0016),h],side))

    # The opposite side of the actuator has a black faceplate and four fasteners.
    parts.append(place(rounded([x*.76,y*.82,.0012],[43,41,41],.0008),[-x*.035,0,z*.93]))
    for end in (-1,1):
        for side_sign in (-1,1):
            point = [end*x*.61,side_sign*y*.66,z+.0009]
            parts.append(place(shaft(.0016,.00065,[114,117,120]),point))
    if name in ('end0','middle2','thumbmiddle'):
        parts.append(place(rounded([.0028,.0009,.0011],[79,55,24],.0005),[0,-y-.0018,z*.32]))

    # Dorsal motor cover, recessed lid screws, connector and the flexible lead.
    parts.append(place(rounded([x*.60,y*.76,.0021], [51,44,47],.0017), [-x*.12,0,-z*.91]))
    for lateral in (-.53*y,.53*y):
        parts.append(place(shaft(.00175,.00065,[131,128,124]), [x*.24,lateral,-z*1.07]))
    if name.startswith(('knuckle','middle','end','thumb')):
        parts.append(place(rounded([.0051,.006,.0031],[24,24,28]),[-.48*x,.36*y,-z]))
        for k in range(2):
            t = np.linspace(0, 1, 28)
            sign = -1 if 'thumb' in name else 1
            path = np.stack([x*(1.66-3.35*t),
                             sign*y*(.53+(2.05 if name in ('middle0','end0','thumbmiddle') else 1.11)*np.sin(t*np.pi)+.16*k),
                             -z*(.65+(1.34 if name.startswith(('middle','end')) else .85)*np.sin(t*np.pi))-.0014*k], axis=1)
            parts.append(tube(path,.00080,[47,42,43] if k==0 else [49,44,48]))
    return combine(parts)


def sleeve_mesh(color, radius, half):
    # The sleeve carries bearing bands, screws and a printed caution symbol.
    # The circumferential albedo is fitted in the rotating flange coordinates.
    rows,cols = color.shape[:2]
    bevel = .0007
    side_z = np.linspace(-half+bevel,half-bevel,rows)
    z = np.r_[-half,-half,-half+.3*bevel,side_z,half-.3*bevel,half,half]
    r = np.r_[0,radius-bevel,radius-.3*bevel,np.full(rows,radius),radius-.3*bevel,radius-bevel,0]
    nz = np.r_[-1,-1,-.7071,np.zeros(rows),.7071,1,1]
    a = np.linspace(0,2*np.pi,cols+1)
    def rings(rad,height):
        return np.stack(np.broadcast_arrays(rad[:,None]*np.cos(a),rad[:,None]*np.sin(a),height[:,None]),axis=-1).reshape(-1,3)
    albedo = np.pad(color,((3,3),(0,0),(0,0)),mode='edge')
    albedo = np.concatenate([albedo,albedo[:,:1]],axis=1).reshape(-1,3)
    return mesh(rings(r,z),rings(np.sqrt(1-nz**2),nz),grid_faces(len(z),len(a)),albedo)


@lru_cache(maxsize=1)
def arm_meshes():
    data = np.load(ROOT/'arm_surfaces.npz')
    offset = [-.190,.035,-.136,.036,-.198,-.038,-.040]
    radius = [.044,.044,.043,.042,.042,.040,.036]
    width = [.020,.009,.015,.010,.015,.011,.0235]
    neutral = fk(np.zeros(7))
    out = []
    for i in range(7):
        parts = []
        if i < 6:
            vertices, normals, faces = [data[f'{key}{i}'] for key in 'vnf']
            color = data[f'c{i}'].astype(float) if f'c{i}' in data else np.full_like(vertices,246.)
            # The band continues across the circumference of intersecting castings.
            point, orient = neutral[i]
            for j in (i,i+1):
                jp, jr = neutral[j]
                axis = jr[:,2] @ orient
                rel = vertices - ((jp-point) @ orient + axis*offset[j])
                axial = rel @ axis
                radial = np.linalg.norm(rel-axial[:,None]*axis, axis=1)
                band = np.clip((width[j] - abs(axial))/.0018, 0, 1)*(radial < .055)
                metal = np.array([203,201,194]) + 4*np.cos(axial[:,None]*1500)
                color = color*(1-band[:,None]) + metal*band[:,None]
            parts.append(mesh(vertices,normals,faces,color))
        sleeve = (sleeve_mesh(data['flange_color'],radius[i]+.0014,width[i]) if i==6 else
                  shaft(radius[i]+.0014,width[i],[199,198,190]))
        parts.append(place(sleeve,[0,0,offset[i]]))
        if i == 6:
            parts.append(place(shaft(.035,.007,[177,179,180]), [0,0,-.011]))
            parts.append(place(shaft(.032,.004,[64,66,69]), [0,0,-.002]))
            for angle in np.arange(4)*np.pi/2:
                ax = np.array([np.cos(angle),np.sin(angle),0])
                orient = Rotation.from_rotvec(np.cross([0,0,1],ax)*np.pi/2).as_matrix()
                parts.append(place(shaft(.0046,.0015,[99,100,94]), [0,0,-.031]+ax*.036,orient))
                parts.append(place(shaft(.0026,.001,[52,53,53]), [0,0,-.031]+ax*.0375,orient))
        out.append(combine(parts))
    return out


def fit_initial_robot_pose(robot,first):
    # Some logs start with a held encoder sample followed by a discontinuity.
    # Use the photograph to resolve which measured pose describes that initial hold.
    q = robot['joints']
    different = np.flatnonzero(np.linalg.norm(q-q[0],axis=1)>1.e-6)
    if len(different)==0:
        return
    end = different[0]
    if end<3 or np.linalg.norm(q[end]-q[0])<.16:
        return
    # An independently edited wrist trajectory retains its own initial conditions.
    for i in [0,end]:
        p,r = fk(q[i])[-1]
        if np.linalg.norm(p+[0.,0.,.12]-robot['hand'][i])>.002 or np.linalg.norm(r-robot['hand_rot'][i])>.01:
            return
    candidates = []
    for i in [0,end]:
        canvas = Canvas(camera)
        for g,(p,r) in zip(arm_meshes(),fk(q[i])):
            canvas.draw(g,r,p+[0,0,.12],1)
        candidates.append(canvas.ids)
    roi = cv2.dilate(candidates[0]|candidates[1],np.ones((13,13),np.uint8)).astype(bool)
    roi[266:]=False
    white = cv2.cvtColor(first,cv2.COLOR_BGR2GRAY)>105
    errors = [np.sum((white!=(m>0))&roi) for m in candidates]
    if errors[1]<.80*errors[0]:
        for name in ('joints','hand','hand_rot'):
            robot[name][:end]=robot[name][end]


def base_mesh(z):
    with np.load(ROOT/'arm_surfaces.npz') as data:
        steel, column = data['mount_plate'],data['mount_column']
    rows,cols = steel.shape[:2]
    x,y = np.meshgrid(np.linspace(-.080,.080,cols),np.linspace(-.077,.077,rows))
    plate = np.stack([x,y,np.full_like(x,z+.0061)],axis=-1).reshape(-1,3)
    surface = mesh(plate,np.broadcast_to([0,0,1],plate.shape),grid_faces(rows,cols),steel.reshape(-1,3))
    parts = [surface,place(rounded([.082,.079,.003],[142,145,149]),[0,0,z+.003]),
             place(shaft(.053,.004,[172,172,166]),[0,0,z+.009]),
             place(sleeve_mesh(column,.045,.045),[0,0,z+.052])]
    for x in (-.067,.067):
        for y in (-.065,.065):
            parts.append(place(shaft(.005,.003,[61,64,66]),[x,y,z+.008]))
    # Flat steel upright under the control plate, with a slotted mounting hole.
    post_y = -.113
    upper = .326
    parts.append(place(rounded([.0032,.0064,(upper-z)*.5],[117,119,113],.001),
                       [-.046,post_y,(upper+z)*.5]))
    parts.append(place(rounded([.0006,.0017,.005],[57,59,54],.0005),[-.0424,post_y,.306]))
    parts.append(place(rounded([.017,.024,.0024],[128,130,130],.0015),[-.046,-.098,z+.0024]))
    panel = np.array([-.04,-.084,.334])
    orient = Rotation.from_euler('x',-.11).as_matrix()
    parts.append(place(rounded([.006,.060,.027],[118,120,112],.006),panel,orient))
    parts.append(tube([[-.053,-.066,z+.011],[-.062,-.066,.207],[-.056,-.082,.305],[-.048,-.085,.334]],.0048,[52,52,49]))
    for lateral in (-.036,.036):
        parts.append(place(shaft(.0021,.00065,[75,75,72]),panel+[.006,lateral,.014],Rotation.from_euler('y',np.pi/2).as_matrix()))
    for k in range(2):
        t = np.linspace(0,1,20)
        cable = np.stack([-.039+.019*t,-.065+.05*t-.013*np.sin(np.pi*t)+.002*k,
                          .32-.181*t],axis=1)
        parts.append(tube(cable,.0017,[34,33,32]))
    return combine(parts)


# Directions and apparent angular widths of the two lights reflected by the worktop.
# The warm and cool sources have distinct BGR contributions.
AREA_LIGHTS = [(-.242,-.511,40.95,.316,[.144,.192,.203]),
               (.112,1.483,35.15,1.122,[.095,.033,.025])]


def ground_shadow(bg, cam, z, geometry, receiver):
    height = np.maximum(0,geometry[:,:,2]-z)
    shade = np.zeros((120,160,3),np.float32)
    mean = geometry.mean(axis=(0,1))
    magnification = cam.f/camera.f*camera.coords(mean)[2]/max(.15,cam.coords(mean)[2])
    magnification = np.clip(magnification,.5,2.)
    for dx,dy,spread,decay,power in AREA_LIGHTS:
        projected = geometry.copy()
        projected[:,:,0] += dx*height
        projected[:,:,1] += dy*height
        projected[:,:,2] = z+.0001
        xy = (cam.project(projected)*.25).round().astype('int32')
        exposure = []
        for start,end in [(0,1),(1,len(geometry))]:
            patch = np.zeros((120,160),np.uint8)
            for polygon in xy[start:end]:
                cv2.fillConvexPoly(patch,cv2.convexHull(polygon),255,cv2.LINE_AA)
            h = height[start:end].mean()
            blur = max(.5,(.68+spread*h)*magnification)
            exposure.append(cv2.GaussianBlur(patch,(0,0),blur)*(np.exp(-decay*h)/255.))
        shade += np.maximum(*exposure)[:,:,None]*np.array(power)
    attenuation = cv2.resize(shade,(640,480),interpolation=cv2.INTER_LINEAR)
    attenuation *= receiver[:,:,None]
    return np.uint8(bg*(1.-attenuation))


def light_camera():
    center = np.array([.73,.87,2.03])
    forward = np.array([.32,0,.33])-center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.,0.,1.])
    right /= np.linalg.norm(right)
    return Camera(center, [right,np.cross(forward,right),forward], 950, [256,256])


class SceneRenderer:
    def __init__(self, first, mask, robot, state, table, paint, exposure=None):
        self.p, self.rot, self.size, self.geoms, joints = state
        self.exposure = exposure
        self.mid = np.arange(len(self.p)) if exposure is None else exposure[:,exposure.shape[1]//2]
        chains = [fk(q) for q in joints]
        arm_pos = np.array([[pos+[0,0,.12] for pos,_ in chain] for chain in chains])
        arm_rot = np.array([[rot for _,rot in chain] for chain in chains])
        palm = self.geoms[0]
        arm_rot[:,-1] = palm[4]
        arm_pos[:,-1] = palm[3] - palm[4] @ [.009,.005,.013]
        self.positions = np.concatenate([self.p[:,None],arm_pos,np.stack([g[3] for g in self.geoms],axis=1)],axis=1)
        self.rotations = np.concatenate([self.rot[:,None],arm_rot,np.stack([g[4] for g in self.geoms],axis=1)],axis=1)
        if exposure is None:
            relative = self.rotations[:-1].transpose(0,1,3,2) @ self.rotations[1:]
            self.spins = (Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(*relative.shape[:2],3)
                          if len(relative) else np.zeros((0,len(self.positions[0]),3)))
        self.table = table
        self.paint = paint
        self.arm = arm_meshes()
        self.hand = [hand_mesh(name,shape,size,mat) for name,shape,size,_,_,mat in self.geoms]
        index = {g[0]:j for j,g in enumerate(self.geoms)}
        self.cable_joints = [(index[a+str(j)],index[b+str(j)],1 if j==0 else -1, j==0)
                             for j in range(3) for a,b in [('knuckle','middle'),('middle','end')]]
        self.thumb_motor = index['thumbprox']
        self.cable_cache = {}
        # The printed outer skin surrounds the contact core by one sheet thickness.
        self.outer_size = self.size+.00045
        self.box = box_faces(self.outer_size, self.p[0], self.rot[0], first, mask)
        self.face_normals = np.stack([element[0][0][0,3:6] for element in self.box])
        self.base = base_mesh(table)
        bounds = []
        for vertices,_ in [self.base]+self.arm+self.hand:
            low,high = vertices[:,:3].min(0),vertices[:,:3].max(0)
            bounds.append((low+high)/2+VERT*(high-low)/2)
        self.local_bounds = np.stack(bounds)
        self.novel = novel_camera()
        self.light = light_camera()
        self.cached_light = (-1,None)
        if paint:
            initial = Canvas(camera)
            self.draw(initial,0)
            self.bg = clean_plate(first,mask,np.uint8(initial.ids==2))
            self.nbg = novel_plate(self.bg,self.novel,table)

        if paint:
            self.casters = np.stack([(VERT*self.size)@self.rot.transpose(0,2,1)+self.p[:,None]]+
                                    [(VERT*g[2])@g[4].transpose(0,2,1)+g[3][:,None] for g in self.geoms],axis=1)
        self.receivers = {}
        self.static_depth = {}
        for view in ([camera,self.novel] if paint else [camera]):
            _,ids,_,near = trace(view,stage(table))
            self.receivers[view] = (ids==0)|(ids==1)
            depth = np.where(ids>=0,1/near,0).astype('float32')
            scaled = Camera(view.center,view.rot,view.f*1.5,(view.principal+.5)*1.5)
            static = Canvas(scaled,shape=(720,960))
            static.depth[:] = cv2.resize(depth,(960,720),interpolation=cv2.INTER_NEAREST)
            draw_equipment(static)
            self.static_depth[view] = static.depth

    def poses(self, t, fraction):
        if self.exposure is not None:
            middle = self.exposure.shape[1]//2
            sample = self.exposure[t,middle+int(round(middle*fraction/.17))]
            return self.positions[sample],self.rotations[sample]
        pos = self.positions[t]
        rot = self.rotations[t]
        other = min(len(self.p)-1, t+1) if fraction>0 else max(0,t-1)
        if fraction and other!=t:
            pos = pos + abs(fraction)*(self.positions[other]-pos)
            rot = rot @ Rotation.from_rotvec(fraction*self.spins[min(t,other)]).as_matrix()
        return pos,rot

    def cables(self,t,fraction,pos,rot):
        key = (t,fraction)
        if key in self.cable_cache:
            return self.cable_cache[key]
        if len(self.cable_cache)>18:
            self.cable_cache.clear()
        parts = []
        u = np.linspace(0,1,15)[:,None]
        for a,b,sign,outer in self.cable_joints:
            wa,ha = self.geoms[a][2][1:]
            wb,hb = self.geoms[b][2][1:]
            ra,rb = rot[8+a],rot[8+b]
            for n in range(2 if outer else 1):
                start = pos[8+a]+ra @ [.004,sign*(wa+.001),-ha*.65]
                end = pos[8+b]+rb @ [-.003,sign*(wb+.001),-hb*.70]
                offset = .026 if outer else .011
                first = start+ra @ [.017,sign*(offset+.0017*n),-.008]
                last = end+rb @ [-.017,sign*(offset+.0017*n),-.010-.0015*n]
                line = (1-u)**3*start+3*(1-u)**2*u*first+3*(1-u)*u*u*last+u**3*end
                parts.append(tube(line,.00075,[41,38,39] if n==0 else [47,39,41]))
        # Power and data leads bridge the moving thumb motor and its palm connector.
        arm = 8+self.thumb_motor
        span = self.geoms[self.thumb_motor][2]
        for strand in (0,1):
            start = pos[8]+rot[8]@[-.018,-.057,.004+.0017*strand]
            end = pos[arm]+rot[arm]@[-.55*span[0],-span[1],-.5*span[2]+.0016*strand]
            first = start+rot[8]@[-.008,-.013,.019]
            last = end+rot[arm]@[-.011,-.015,-.008]
            line = (1-u)**3*start+3*(1-u)**2*u*first+3*(1-u)*u*u*last+u**3*end
            parts.append(tube(line,.00073,[39,36,38] if strand==0 else [51,45,44]))
        wires = combine(parts)
        self.cable_cache[key] = wires
        return wires

    def occluders(self,cam,pos,rot):
        # A depth-only view needs just the geometry whose projection can intersect the carton.
        centers = np.concatenate([np.zeros((1,3)),pos[1:]])
        axes = np.concatenate([IDENTITY[None],rot[1:]])
        bounds = cam.coords(self.local_bounds @ axes.transpose(0,2,1)+centers[:,None])
        carton = cam.coords((VERT*self.outer_size) @ rot[0].T+pos[0])
        if np.min(carton[:,2])<.02:
            return np.ones(len(bounds),bool)
        uv = cam.f*carton[:,:2]/carton[:,2,None]
        xy = cam.f*bounds[:,:,:2]/np.maximum(.01,bounds[:,:,2,None])
        overlap = (xy.max(1)>=uv.min(0)-2).all(1)&(xy.min(1)<=uv.max(0)+2).all(1)
        overlap |= (bounds[:,:,2].min(1)<.02)
        return overlap&(bounds[:,:,2].min(1)<carton[:,2].max()+.002)

    def draw(self, target, t, fraction=0., mask_view=None):
        pos,rot = self.poses(t,fraction)
        if target.image is not None:
            normals = self.face_normals @ rot[0].T
            diffuse = np.maximum(0,normals @ [.38,-.45,.808])
            neutral = .80+.065*normals[:,2]-.033*normals[:,1]+.19*diffuse
            light = paper_light(normals)/neutral[:,None]
        for j,(shape,tex,correction) in enumerate(self.box):
            if target.image is not None:
                shape[0][:,6:9] = 255*correction*light[j]
            target.draw(shape,rot[0],pos[0],1,tex if target.image is not None else None)
        draw = self.occluders(mask_view,pos,rot) if mask_view is not None else None
        if draw is None or draw[0]:
            target.draw(self.base,IDENTITY,[0,0,0],2,shine=10)
        for i,shape in enumerate(self.arm,1):
            if draw is None or draw[i]:
                target.draw(shape,rot[i],pos[i],2,shine=9,material=2 if i==7 else 1)
        for i,(shape,geom) in enumerate(zip(self.hand,self.geoms),8):
            if draw is None or draw[i]:
                target.draw(shape,rot[i],pos[i],2,shine=16 if geom[-1]=='servo' else 4,
                            material=4 if geom[-1]=='pad' else 3)

        target.draw(self.cables(t,fraction,pos,rot),IDENTITY,[0,0,0],2,shine=7)

    def frame(self, t, novel=False):
        cam = self.novel if novel else camera
        bg = None
        if self.paint:
            bg = ground_shadow(self.nbg if novel else self.bg,cam,self.table,self.casters[self.mid[t]],self.receivers[cam])
            if self.cached_light[0]!=t:
                shadow = Canvas(self.light,shape=(512,512))
                self.draw(shadow,t)
                self.cached_light = (t,shadow)
        scale = 1.5
        scaled = Camera(cam.center,cam.rot,cam.f*scale,(cam.principal+.5)*scale)
        background = None if bg is None else cv2.resize(bg,(960,720))

        def sample(fraction):
            target = Canvas(scaled,background,shape=(720,960))
            target.depth[:] = self.static_depth[cam]
            target.shadow = self.cached_light[1]
            self.draw(target,t,fraction,None if self.paint else cam)
            return target

        target = sample(0.)
        visible = cv2.resize(np.uint8(target.ids==1)*255,(640,480),interpolation=cv2.INTER_AREA)>127
        if bg is not None:
            coverage = target.ids
            image = target.image
            # Integrate a short camera exposure when the projected bodies cross several pixels.
            ends = np.clip([t-1,t+1],0,len(self.mid)-1)
            screen = cam.project(self.positions[self.mid[ends]])
            speed = np.linalg.norm(screen[1]-screen[0],axis=1).max()/max(1,ends[1]-ends[0])
            if speed>5:
                count = 3 if speed<17 else (5 if speed<36 else 9)
                blend = image.astype(np.uint16)*2
                coverage = coverage.copy()
                # Integrate the shutter with smaller intervals for rapid drops.
                # The endpoint samples each cover half a temporal interval.
                for j,fraction in enumerate(np.linspace(-.17,.17,count)):
                    if j==count//2:
                        continue
                    part = sample(fraction)
                    blend += part.image
                    if 0<j<count-1:
                        blend += part.image
                    coverage |= part.ids
                divisor = 2*(count-1)
                image = ((blend+divisor//2)//divisor).astype(np.uint8)
            drawn = cv2.resize(coverage.astype('float32'),(640,480),interpolation=cv2.INTER_AREA)>0
            foreground = cv2.resize(image,(640,480),interpolation=cv2.INTER_AREA)
            foreground = cv2.GaussianBlur(foreground,(3,3),.56)
            drawn = cv2.dilate(drawn.astype('uint8'),np.ones((3,3),np.uint8))>0
            bg[drawn] = foreground[drawn]
        return bg,visible
