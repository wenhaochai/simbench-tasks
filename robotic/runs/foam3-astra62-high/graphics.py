from ctypes import CDLL, c_void_p, c_int
import numpy as np, cv2
from scipy.ndimage import gaussian_filter
from scipy.interpolate import CubicSpline
from scene import ROOT, CAL, CAMERA, RIGHT, CORNERS, corners, FACES, tray
from physics import sample_frame
from surface import surface
lib = CDLL(str(ROOT / 'raster.so'))
lib.raster.argtypes = [c_void_p, c_void_p, c_int, c_void_p, c_int, c_int, c_int, c_void_p, c_void_p, c_void_p]
lib.raster.restype = None


class Camera:

    def __init__(self, eye, r, f, center, size=(640, 480), dist=0):
        self.eye = np.array(eye)
        self.r = np.array(r)
        self.f = f
        self.center = np.array(center)
        self.w, self.h = size
        self.dist = dist
        y, x = np.mgrid[:self.h, :self.w].astype('float32')
        uv = (np.stack((x, y), axis=2) - self.center) / f
        orig = uv
        for i in range(4):
            uv = orig / (1 + dist * (uv * uv).sum(-1, keepdims=True))
        self.rays = (np.concatenate([uv, np.ones((*uv.shape[:2], 1))], axis=2) @ r).astype('float32')

    def project(self, v):
        p = (v - self.eye) @ self.r.T
        uv = p[:, :2] / np.maximum(0.001, p[:, 2:3])
        return np.ascontiguousarray(np.column_stack((self.center + self.f * uv * (1 + self.dist * (uv * uv).sum(1, keepdims=True)), p[:, 2])), np.float32)

    def at_plane(self, z):
        depth = (z - self.eye[2]) / np.minimum(self.rays[:, :, 2], -1e-05)
        return (self.eye + self.rays * depth[:, :, None], depth.astype('float32'))


def look(eye, target, f, size):
    z = np.array(target) - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return Camera(eye, np.array([x, y, z]), f, (size[0] / 2, size[1] / 2), size)


class Buffer:

    def __init__(self, cam, depth=None, color=None, shade=True):
        self.cam = cam
        shape = (cam.h, cam.w)
        self.depth = np.full(shape, 1000.0, np.float32) if depth is None else depth.copy()
        self.ids = np.zeros(shape, np.uint8)
        self.img = np.zeros((*shape, 3), np.uint8) if color is None else color.copy()
        self.shade = shade

    def draw(self, v, faces, color, idx):
        p = self.cam.project(v)
        fill = self.shade and color is not None
        c = np.ascontiguousarray(color, np.float32) if fill else None
        lib.raster(p.ctypes.data, faces.ctypes.data, len(faces), c.ctypes.data if fill else None, idx, self.cam.w, self.cam.h, self.depth.ctypes.data, self.ids.ctypes.data, self.img.ctypes.data if fill else None)


def normals(v, f):
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for i in range(3):
        np.add.at(n, f[:, i], fn)
    return n / np.maximum(1e-10, np.linalg.norm(n, axis=1, keepdims=True))


def foamsurface(dimensions, inset, rise):
    """Mesh the mold, rounding the lower edge continuously between collision sections."""
    width, length, height = dimensions
    boxes = tray(width, length, height)
    spacing = .0035
    vertices = corners(boxes).reshape(-1,3)
    axes = [np.arange(a-.014,b+.015,spacing)
            for a,b in zip(vertices.min(0),vertices.max(0))]
    x,y,z = np.meshgrid(*axes,indexing='ij',sparse=True)
    field = np.full(tuple(map(len,axes)),-1.)
    for center, half in boxes:
        dx,dy,dz = [r-abs(axis-origin) for r,axis,origin in zip(half,(x,y,z),center)]
        field = np.maximum(field,np.minimum(np.minimum(dx,dy),dz))
    u = np.clip((abs(x)-(width*.5-inset))/inset,0.,1.)
    bed = rise*(1.-np.sqrt(1.-u*u))
    field = np.minimum(field,z-bed)
    field = gaussian_filter(np.clip(field/spacing+.5,0,1),1.05)-.46
    vertices,faces = surface(field,axes,spacing)
    return vertices,np.ascontiguousarray(faces,np.int32),normals(vertices,faces)


def cyl(a, b, r, rad2=None, detail=16):
    a = np.array(a)
    b = np.array(b)
    z = b - a
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1] if abs(z[2]) < 0.95 else [0, 1, 0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    angle = np.arange(detail) * 2 * np.pi / detail
    ring = x * np.cos(angle[:, None]) + y * np.sin(angle[:, None])
    v = np.vstack((a + r * ring, b + (r if rad2 is None else rad2) * ring, a, b))
    faces = []
    for i in range(detail):
        j = (i + 1) % detail
        faces.extend([[i, j, j + detail], [i, j + detail, i + detail], [2 * detail, j, i], [2 * detail + 1, i + detail, j + detail]])
    f = np.array(faces, np.int32)
    return (v, f, normals(v, f))


def cube(p, h):
    v = np.array(p) + np.array(h) * CORNERS
    v = v[FACES].reshape(-1, 3)
    f = np.array([np.array(tri) + 4 * i for i in range(6) for tri in [[0, 1, 2], [0, 2, 3]]], np.int32)
    return (v, f, normals(v, f))


def cable(points, radius=0.0038):
    """Thin round insulated lead, represented by rings along its centerline."""
    knots = np.asarray(points)
    path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=1))]
    spline = CubicSpline(path, knots, bc_type='natural')
    t = np.linspace(0.0, path[-1], 34)
    center, tangent = (spline(t), spline(t, 1))
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = np.cross(tangent, [0.0, 0.0, 1.0])
    side /= np.maximum(0.001, np.linalg.norm(side, axis=1, keepdims=True))
    up = np.cross(tangent, side)
    angles = np.arange(7)[:, None] * (2 * np.pi / 7)
    n = side[:, None] * np.cos(angles) + up[:, None] * np.sin(angles)
    v = center[:, None] + n * radius
    a = np.arange((len(t) - 1) * 7).reshape(-1, 7)
    b = np.roll(a, -1, axis=1)
    f = np.vstack([np.stack([a, b, a + 7], -1).reshape(-1, 3), np.stack([b, b + 7, a + 7], -1).reshape(-1, 3)])
    return (v.reshape(-1, 3), np.ascontiguousarray(f, np.int32), n.reshape(-1, 3), np.tile([28.0, 24.0, 21.0], (v.size // 3, 1)))


class MovingScene:

    def __init__(self, boxes, states, frames, data, c):
        from scipy.spatial.transform import Rotation
        extent = np.ptp(corners(boxes).reshape(-1,3),axis=0)
        self.foam = foamsurface(extent,c['inset'],c['rise'])
        self.state = states
        self.rots = Rotation.from_quat(states[:, [4, 5, 6, 3]]).as_matrix()
        self.links = []
        self.cam = Camera(CAL[5:8], CAMERA, CAL[0], CAL[1:3], dist=CAL[4])
        self.floor = c['floor']
        times = np.asarray(data['t'])
        self.motion = []
        self.light = np.array([1.74, 0.45, 2.33])
        self.lightcam = look(self.light, [0.4, 0.02, 0.01], 1250, (1024, 800))
        for l in range(4):
            d = np.load(ROOT / f'cad{l}.npz')
            v = d['verts'].astype(float)
            if l == 0:
                # The tapered portion terminates at the calibrated tip. Keep
                # the wrist connection fixed while adjusting the printed jaws.
                x = v[:,0].copy()
                v[:,2] += np.clip((x+.090)/.054,0,1)*(c['zoff']+.022)
                v[:,0] += np.clip((x+.065)/.067,0,1)*(c['tip']-.002)
            f = d['faces']
            n = d['norm']
            color = d['color'].astype(float)
            self.links.append((v, f, n, color))
        for j, s in enumerate(frames):
            self.motion.append([])
            for p, r in s:
                pos, rot = sample_frame(times, times - c['delay'], p, r)
                self.motion[-1].append((pos, rot.as_matrix()))
        self.cables = [
            cable([[-.147,.021,.026], [-.137,-.017,.032], [-.116,-.059,.022],
                   [-.119,-.093,.011], [-.128,-.099,.009], [-.132,-.073,.019],
                   [-.135,-.026,.035], [-.156,.014,.027]]),
            cable([[-.094,-.027,.009], [-.066,-.053,.019], [-.037,-.069,.023],
                   [-.010,-.072,.019], [.001,-.063,.015], [-.020,-.040,.015],
                   [-.064,-.023,.015]])]
        rear = np.array([[-.115,.020,.025], [-.153,.049,.039], [-.205,.078,.054],
                         [-.236,.075,.056], [-.261,.028,.032], [-.282,.005,.009]])
        self.rear_cables = [cable(rear,.0033), cable(rear*[1,-.42,.85],.0033)]
        self.rear_mount = []
        for j, arm in enumerate(self.motion):
            v, _, n, _ = self.rear_cables[j]
            hand, wrist = arm[0], arm[1]
            start = v@hand[1][0].T+hand[0][0]
            end = (start-wrist[0][0])@wrist[1][0]
            end_n = n@hand[1][0].T@wrist[1][0]
            weight = np.clip((-.145-v[:,:1])/.105,0.,1.)
            self.rear_mount.append((end,end_n,weight))
        self.gap = [np.interp(times - c['delay'], times, data['gripper_' + side]) for side in ('left', 'right')]
        self.floor_depth = self.cam.at_plane(self.floor)[1]
        self.fixed = []
        for j in range(2):
            rot = np.eye(3) if j == 0 else RIGHT
            offset = (np.array([c["lx"],c["ly"],0.]) if j==0 else
                      CAL[11:14]+[c["rx"],c["ry"],c["rz"]])
            for v, f, n in [cyl([0, 0, -0.013], [0, 0, 0.063], 0.036), cube([0, 0, -0.005], [0.046, 0.049, 0.013]), cyl([0.014, 0, 0.035], [0.019, 0, 0.101], 0.027)]:
                self.fixed.append((v @ rot.T + offset, f, n @ rot.T, np.tile([26.0, 23.0, 18.0], (len(v), 1)), 20))

    def meshes(self, t):
        R = self.rots[t]
        v, f, n = self.foam
        vs = v @ R.T + self.state[t, :3]
        yield (vs, f, n @ R.T, None, 1)
        for j, arm in enumerate(self.motion):
            for l, (p, r) in enumerate(arm):
                v, f, n, col = self.links[l]
                rot = r[t]
                vv = v
                if l == 0:
                    gap = max(0.0, self.gap[j][t])
                    if gap > 0.0002:
                        vv = v.copy()
                        sel = v[:, 0] > -0.063
                        vv[sel, 1] += np.sign(v[sel, 1]) * gap / 2
                yield (vv @ rot.T + p[t], f, n @ rot.T, col, 2 + j * 4 + l)
            p, rot = (arm[0][0][t], arm[0][1][t])
            v,f,n,col = self.cables[j]
            yield v@rot.T+p,f,n@rot.T,col,12+2*j
            v,f,n,col = self.rear_cables[j]
            end,end_n,weight = self.rear_mount[j]
            wrist,wr = arm[1][0][t],arm[1][1][t]
            vertices = (1-weight)*(v@rot.T+p)+weight*(end@wr.T+wrist)
            normals = (1-weight)*(n@rot.T)+weight*(end_n@wr.T)
            yield vertices,f,normals,col,13+2*j
        yield from self.fixed

    def mask(self, t):
        b = Buffer(self.cam, self.floor_depth, shade=False)
        for v, f, n, col, i in self.meshes(t):
            b.draw(v, f, None, i)
        return b.ids == 1


def close_mask(m, n):
    return cv2.dilate(m.astype('uint8'), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))).astype(bool)


def clean_background(scene, img, mask, meshes):
    cam = scene.cam
    b = Buffer(cam, shade=False)
    shadow = np.zeros(mask.shape, np.uint8)
    light = scene.light
    floor = scene.floor
    for v, f, n, color, i in meshes:
        b.draw(v, f, None, i)
        if i != 20:
            v2 = light + (v - light) * ((floor - light[2]) / (v[:, 2:3] - light[2]))
            uv = cam.project(v2)[:, :2]
            for group in np.array_split(uv, max(1, len(v) // 1800)):
                cv2.fillConvexPoly(shadow, cv2.convexHull(np.int32(np.round(group))), 1)
    remove = close_mask((b.ids != 0) | mask, 17) | close_mask(shadow, 13)
    # Include the flexing cable loops which extend beyond the metal links.
    arm = close_mask(b.ids >= 2, 47)
    dark = img.max(2) < 81
    remove |= close_mask(arm & dark, 5)
    H = cv2.getPerspectiveTransform(np.float32([[135, 189], [514, 182], [589, 449], [75, 460]]), np.float32([[0, 0], [639, 0], [639, 439], [0, 439]]))
    shape = (640, 440)
    rect = cv2.warpPerspective(img, H, shape)
    removed = cv2.warpPerspective(remove.astype('uint8'), H, shape) > 0
    wood = (rect[:, :, 2].astype(float) > rect[:, :, 0] * 0.91) & (rect[:, :, 2] > 57)
    woodvalid = wood & ~removed
    # A low-frequency illumination estimate and resampled grain from clear areas
    # preserve the horizontal courses in the occluded portion of the worktop.
    rng = np.random.default_rng(492)
    valid = woodvalid.astype('float32')
    woodf = rect.astype('float32')

    def smooth(sigma):
        w = cv2.GaussianBlur(valid, (0, 0), sigma)
        rgb = cv2.GaussianBlur(woodf * valid[:, :, None], (0, 0), sigma)
        return (rgb / np.maximum(1e-06, w[:, :, None]), w)
    broad, _ = smooth(59)
    mid, w = smooth(15)
    alpha = np.minimum(1.0, w / 0.24)[:, :, None]
    ambient = mid * alpha + broad * (1 - alpha)
    rowdelta = woodf - ambient
    for y in range(len(valid)):
        good = woodvalid[y]
        tone = np.median(rowdelta[y, good], axis=0) if good.sum() > 12 else 0
        ambient[y] += np.clip(tone, -13, 13)
    residual = np.clip(woodf - ambient, -26, 26)
    texture = np.zeros_like(ambient)
    weight = np.zeros(valid.shape, 'float32')
    ph, pw = (25, 87)
    ys, xs = np.where(cv2.erode(valid, np.ones((ph, pw), 'uint8'), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0.99)
    if len(xs) > 0:
        blend = (np.hanning(ph + 2)[1:-1, None] * np.hanning(pw + 2)[None, 1:-1]).astype('float32')
        for yc in range(0, 440 + ph // 2, ph // 2):
            for xc in range(0, 640 + pw // 2, pw // 2):
                choice = np.where(abs(ys - yc) < 45)[0]
                i = rng.choice(choice) if len(choice) else rng.integers(len(xs))
                sy, sx = (ys[i], xs[i])
                top = yc - ph // 2
                left = xc - pw // 2
                y0 = max(0, top)
                y1 = min(440, top + ph)
                x0 = max(0, left)
                x1 = min(640, left + pw)
                if x0 >= x1 or y0 >= y1:
                    continue
                patch = residual[sy - ph // 2:sy + ph // 2 + 1, sx - pw // 2:sx + pw // 2 + 1]
                sl = np.s_[y0 - top:y1 - top, x0 - left:x1 - left]
                texture[y0:y1, x0:x1] += patch[sl] * blend[sl][:, :, None]
                weight[y0:y1, x0:x1] += blend[sl]
    plane = np.uint8(np.clip(ambient + texture / np.maximum(0.001, weight[:, :, None]), 0, 255))
    back = cv2.inpaint(cv2.resize(img, (320, 240)), cv2.resize(remove.astype('uint8'), (320, 240), interpolation=0), 5, cv2.INPAINT_TELEA)
    back = cv2.resize(back, (cam.w, cam.h))
    warped = cv2.warpPerspective(plane, np.linalg.inv(H), (640, 480))
    region = cv2.warpPerspective(np.ones((440, 640), np.uint8), np.linalg.inv(H), (640, 480)).astype(bool)
    back[region] = warped[region]
    # Copy fixed extrusions across the arm occlusion using rectified rail coordinates.
    for quad in [[[153, 188], [182, 188], [138, 454], [97, 454]], [[443, 185], [469, 185], [537, 453], [498, 453]]]:
        M = cv2.getPerspectiveTransform(np.float32(quad), np.float32([[0, 0], [39, 0], [39, 269], [0, 269]]))
        rail = cv2.warpPerspective(img, M, (40, 270))
        rm = cv2.warpPerspective(remove.astype('uint8'), M, (40, 270)) > 0
        valid = (~rm).mean(1) > 0.91
        if np.count_nonzero(valid) < 2:
            continue
        rows = np.flatnonzero(valid)
        source = rows[np.abs(np.arange(270)[:, None] - rows).argmin(1)]
        patch = rail[source]
        rp = cv2.warpPerspective(patch, np.linalg.inv(M), (640, 480))
        sel = cv2.warpPerspective(np.ones((270, 40), np.uint8), np.linalg.inv(M), (640, 480)).astype(bool)
        back[sel] = rp[sel]
    alpha = cv2.GaussianBlur(close_mask(remove, 3).astype('float32'), (0, 0), 1.2)[:, :, None]
    return np.uint8(img * (1 - alpha) + back * alpha)


def novel_room(cam, recorded, background, floor, light):
    from scene import unproject
    # The fixed curtain and workbench have different depths. Intersect the
    # secondary camera rays separately with the room, tabletop, and fascia.
    ray = cam.rays
    ground, fd = cam.at_plane(floor - 0.38)
    rim = np.float32([[130,188],[515,181],[593,455],[56,462]])
    top = unproject(rim,floor)
    # The board blocks the key light from reaching the floor below it.
    cast = light+(top-light)*((floor-.38-light[2])/(top[:,2:3]-light[2]))
    shade = np.zeros(fd.shape,np.float32)
    cv2.fillConvexPoly(shade,np.int32(np.rint(cam.project(cast)[:,:2])),1.)
    shade = cv2.GaussianBlur(shade,(0,0),6.)
    tone = np.clip(.83+.10*ground[:,:,0]+.11*ground[:,:,1],.60,1.08)
    color = np.uint8(tone[:,:,None]*np.array([159,144,84])*
                     (1.-shade[:,:,None]*[.47,.52,.56]))
    depth = fd.copy()
    for axis, limit in [(1, 0.66), (0, -0.29), (0, 1.16)]:
        t = (limit - cam.eye[axis]) / np.where(abs(ray[:, :, axis]) < 1e-07, 1e-07, ray[:, :, axis])
        hit = cam.eye + t[:, :, None] * ray
        at = (t > 0) & (t < depth) & (hit[:, :, 2] > floor - 0.38)
        u = np.float32(hit[:, :, 1 - axis] * 470 % 1238)
        u = np.minimum(u, 1238 - u) + 9
        vv = np.float32(np.clip(121.0 - hit[:, :, 2] * 115, 2, 132))
        fabric = cv2.remap(background, u, vv, cv2.INTER_LINEAR)
        color[at] = fabric[at]
        depth[at] = t[at]
    # The table perimeter is stationary in the calibrated camera.
    center = top.mean(axis=0)
    bottom = top - [0, 0, 0.047]
    room = Buffer(cam, depth, color)
    faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    for i in range(4):
        j = (i + 1) % 4
        verts = np.array([top[i], top[j], bottom[j], bottom[i]])
        room.draw(verts, faces, np.float32([[91, 111, 132], [87, 107, 125], [53, 67, 79], [57, 70, 82]]), 0)
        upper = top[i] * 0.94 + center * 0.06 - [0, 0, 0.047]
        lower = upper - [0, 0, 0.34]
        v, f, n = cube((upper + lower) * 0.5, [0.02, 0.02, 0.17])
        room.draw(v, f, np.float32(22 + 9 * (n + 1)), 0)
    world, td = cam.at_plane(floor)
    uv = recorded.project(world.reshape(-1, 3))[:, :2].reshape(cam.h, cam.w, 2)
    texture = cv2.remap(background, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    cover = np.zeros((cam.h, cam.w), np.uint8)
    cv2.fillConvexPoly(cover, np.int32(cam.project(top)[:, :2].round()), 1)
    valid = (cover > 0) & (td < room.depth + 0.002)
    room.depth[valid] = td[valid]
    room.img[valid] = texture[valid]
    # Give the fixed black extrusions their height when seen from the side.
    rails = [([165,194],[114,452],.017),([180,192],[141,453],.014),
             ([459,188],[507,448],.016),([475,190],[533,449],.015),
             ([161,194],[474,187],.011),([65,459],[562,451],.019)]
    for start,end,width in rails:
        a,b = unproject([start,end], floor+.021)
        along = b-a
        transverse = np.cross(along,[0.,0.,1.]);transverse /= np.linalg.norm(transverse)
        edge = transverse*width/2
        for sign in (-1,1):
            p,q = a+sign*edge,b+sign*edge
            wall = np.array([p,q,q-[0,0,.021],p-[0,0,.021]])
            room.draw(wall,faces,np.tile([22.,19.,14.],(4,1)),0)
        bounds = [-1.,-.7,-.24,.19,.70,1.]
        for lo,hi,albedo in zip(bounds,bounds[1:],[32.,44.,13.,36.,24.]):
            strip = np.array([a+lo*edge,b+lo*edge,b+hi*edge,a+hi*edge])
            tint = np.tile(np.array([1.08,1.,.87])*albedo,(4,1))
            room.draw(strip,faces,tint,0)
    return (room.depth, room.img)


class Renderer:

    def __init__(self, scene, img, mask):
        self.scene = scene
        self.cam = scene.cam
        self.lightcam = scene.lightcam
        self.first = img
        self.metal_source = cv2.GaussianBlur(img,(3,3),.60).astype('float32')
        initial = list(scene.meshes(0))
        self.bg = clean_background(scene, img, mask, initial)
        self.floor = scene.floor
        self.novel = look(np.array([0.91, -0.94, 0.78]), [0.45, 0.015, 0.14], 500.0, (640, 480))
        self.novel_tone = np.uint8(np.rint(255*(np.arange(256)/255.)**.91))
        self.planes = []
        for cam in (self.cam, self.novel):
            if cam is self.novel:
                depth, bg = novel_room(cam, self.cam, self.bg, self.floor, scene.light)
            else:
                _, depth = cam.at_plane(self.floor)
                bg = self.bg
            self.planes.append((cam, depth, bg))
        # Project the input appearance onto the reconstructed metal, giving
        # high weight to surfaces visible in the supplied first frame.
        b = Buffer(self.cam, shade=False)
        for v, f, n, col, i in initial:
            b.draw(v, f, None, i)
        self.initial_geometry = b
        self.initial_foam = mask
        self.foam_residual = None

    def project_metal(self, target, ids, surface, t):
        """Look up the supplied frame at the same material point on a moving link."""
        for j, arm in enumerate(self.scene.motion):
            for link, (pos, rot) in enumerate(arm):
                code = 2 + 4 * j + link
                y, x = np.where(ids == code)
                if len(x) == 0:
                    continue
                local = (surface[y, x] - pos[t]) @ rot[t]
                if link == 0:
                    fingers = local[:, 0] > -0.063
                    local[fingers, 1] += np.sign(local[fingers, 1]) * (self.scene.gap[j][0] - self.scene.gap[j][t]) * 0.5
                uv = self.cam.project(local @ rot[0].T + pos[0])
                u, v = uv[:, :2].T
                xx = np.clip(np.int32(u + 0.5), 0, 639)
                yy = np.clip(np.int32(v + 0.5), 0, 479)
                valid = (self.initial_geometry.ids[yy, xx] == code) & (abs(self.initial_geometry.depth[yy, xx] - uv[:, 2]) < 0.008) & ~self.initial_foam[yy, xx]
                # Wood remains visible through the open metal brackets.
                c = self.metal_source[yy,xx]
                blue,green,red = c.T
                led = (green>1.24*blue) & (green>1.55*red)
                dark_metal = (red<.98*blue+3) & (blue<157) & (red<112)
                # Exclude cyan floor and wood visible through the open brackets.
                dark_metal &= (blue<63) | (red>.56*blue)
                valid &= dark_metal | led
                y, x = (y[valid], x[valid])
                c = c[valid]
                target[y, x] = 0.19 * target[y, x] + 0.81 * c

    def material_texture(self, t, cam, surface, foam, shadow, rgb):
        # Estimate the visible surface reflectance from the first photograph
        # after accounting for its predicted irradiance. Project that texture
        # onto the same material points as the free body turns.
        if t == 0 and cam is self.cam:
            good = self.initial_foam & foam & (self.first.max(axis=2)>115)
            difference = self.first.astype('float32') - rgb
            self.foam_residual = np.clip(difference,-34,34).astype('float32')
            self.foam_residual[~good] = 0
            self.initial_shadow = shadow
        if self.foam_residual is None or not np.any(foam):
            return
        scene = self.scene
        local = (surface[foam]-scene.state[t,:3]) @ scene.rots[t]
        uv = self.cam.project(local @ scene.rots[0].T + scene.state[0,:3])
        x = np.clip(np.int32(uv[:,0]+.5),0,self.cam.w-1)
        y = np.clip(np.int32(uv[:,1]+.5),0,self.cam.h-1)
        visible = ((self.initial_geometry.ids[y,x]==1) &
                   (abs(self.initial_geometry.depth[y,x]-uv[:,2])<.006))
        light_match = 1.-np.abs(shadow[foam]-self.initial_shadow[y,x])
        change = np.trace(scene.rots[t].T @ scene.rots[0])/3.
        weight = visible*(.35+.50*max(0.,change))*(.25+.75*light_match)
        rgb[foam] = np.clip(rgb[foam]+self.foam_residual[y,x]*weight[:,None],0,255)

    def soft_shadow(self, depth, near_depth, surface):
        h, w = surface.shape[:2]
        proj = self.lightcam.project(surface.reshape(-1, 3)).reshape(h, w, 3)
        uv = np.ascontiguousarray(proj[:, :, :2])
        z = proj[:, :, 2] - 0.007

        def lookup(image, coords):
            return cv2.remap(image, coords, None, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1000.0)
        # A finite source casts a wider penumbra when the receiver is far below
        # the blocker. Compare depth along several rays across the source.
        radius = (1.15 + np.clip((z - lookup(near_depth, uv)) * 32.0, 0.0, 8.0))[:, :, None]
        visibility = (z > lookup(depth, uv)).astype('float32')
        for direction in ((0.88, 0.24), (-0.66, 0.69), (-0.24, -0.9), (0.25, 0.75), (-0.8, -0.2), (0.76, -0.68)):
            xy = uv + radius * np.float32(direction)
            visibility += z > lookup(depth, xy)
        return cv2.GaussianBlur(visibility / 7.0, (0, 0), 1.5)

    def render(self, t):
        scene = self.scene
        meshes = list(scene.meshes(t))
        light = scene.light
        shadowmap = Buffer(self.lightcam, shade=False)
        prepared = []
        for v, f, n, col, idx in meshes:
            shadowmap.draw(v, f, None, idx)
            L = light - v
            L /= np.linalg.norm(L, axis=1, keepdims=True)
            nl = np.maximum(0.0, (L * n).sum(-1, keepdims=True))
            sky = np.clip(n[:, 2:3] * 0.48 + 0.52, 0, 1)
            if col is None:
                base = (v, f, (n + 1) * 127.5, idx)
            else:
                lit = col * (0.74 + 0.26 * sky + 0.32 * nl) + nl ** 7 * 4
                base = (v, f, np.clip(lit, 0, 255), idx)
            prepared.append((*base,n if col is not None else None))
        sd = shadowmap.depth
        near = cv2.erode(sd, np.ones((13, 13), 'uint8'))
        results = []
        for cam, depth, bg in self.planes:
            buf = Buffer(cam, depth, bg)
            for v, f, c, idx, normal in prepared:
                if normal is not None:
                    center=v.mean(0)
                    source=light-center;source/=np.linalg.norm(source)
                    view=cam.eye-center;view/=np.linalg.norm(view)
                    half=source+view;half/=np.linalg.norm(half)
                    facing=np.maximum(0.,normal@half)
                    highlight=16.*facing**16+19.*facing**60
                    c=c+highlight[:,None]*[1.10,1.03,.91]
                buf.draw(v, f, c, idx)
            surface = cam.eye + cam.rays * buf.depth[:, :, None]
            shadow = self.soft_shadow(sd, near, surface)
            if cam is self.novel:
                shadow[(buf.ids == 0) & (abs(surface[:, :, 2] - self.floor) > 0.004)] = 0.0
            self.project_metal(buf.img, buf.ids, surface, t)
            weight = np.where(buf.ids >= 2, 0.22, 1.0).astype('float32')
            img = buf.img * (1.0 - (weight * shadow)[:, :, None] * np.array([0.33, 0.39, 0.46], np.float32))
            foam = buf.ids == 1
            n = buf.img[foam].astype('float32') / 127.5 - 1.0
            L = light - surface[foam]
            L /= np.linalg.norm(L, axis=1, keepdims=True)
            direct = np.maximum(0.0, (n * L).sum(axis=1, keepdims=True))
            vis = 1.0 - shadow[foam, None]
            ambient = np.float32([192.0, 174.0, 113.0]) + n @ np.float32([[1, 7, -14], [6, 8, -27], [1, -3, 1]])
            ambient += np.maximum(0, n[:, 2:3]) * [8, -2, 12]
            # Diffuse light scattering in the thin white foam softens the
            # transition from bright rims to shaded recesses.
            scatter = cv2.GaussianBlur(((1 - shadow) * foam).astype('float32'), (0, 0), 5.5)[foam, None]
            ambient += np.maximum(scatter - vis, 0.0) * [20, 17, 11]
            img[foam] = np.clip(ambient + vis * (np.float32([42, 13, 0]) + direct * [24, 120, 150]), 0, 255)
            self.material_texture(t,cam,surface,foam,shadow,img)
            # Antialias thin metal and blend the soft blooming foam boundary.
            img = np.uint8(img)
            blur = cv2.GaussianBlur(img, (3, 3), 0.67)
            moving = close_mask(buf.ids != 0, 3)
            img[moving] = blur[moving]
            if cam is self.novel:
                img=cv2.LUT(img,self.novel_tone)
            results.append((img, foam))
        return results
