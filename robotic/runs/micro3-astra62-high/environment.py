import cv2
import numpy as np
import subprocess
import imageio_ffmpeg
from model import Raster,ROOT
from scene import Camera,case_to_world,mounting
from appliance import quad,cuboid,interior_geom
from robotmesh import RobotMesh


def other_camera():
    cam = Camera([535, 0.53, 0, 0, 0, 2.0, 0])
    cam.center = np.array([1.65, -2.15, 1.01])
    target = np.array([0.49, -0.24, -0.32])
    forward = target - cam.center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    cam.R = np.stack([right, down, forward])
    cam.T = -cam.R @ cam.center
    return cam


def background(cam, first, mask, door, robots):
    table = cv2.resize(cv2.imread(str(ROOT / 'table.jpg')), (640, 310))
    clean_floor = np.pad(table, ((170, 0), (0, 0), (0, 0)), mode='edge')
    ras = Raster(cam)
    for robot in robots:
        RobotMesh.draw(ras, robot.place(0))
    hands = cv2.dilate(np.uint8(ras.ids == 2), np.ones((43, 43), np.uint8))
    mix = cv2.GaussianBlur(hands.astype('float32'), (0, 0), 4)[:, :, None]
    plate = np.uint8((1 - mix) * first + mix * clean_floor)

    # Construct separate material samples for the floor and the hanging cloth.
    # Smoothly extend each into the regions hidden by the cabinet.
    outside = cuboid(-0.028, 1.26, -0.079, 0.9, -0.732, 0.025)
    pix = cam.proj(case_to_world(outside, door.pose))
    cover = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(cover, cv2.convexHull(np.int32(pix)), 1)
    cover = cv2.dilate(cover, np.ones((19, 19), np.uint8))
    distance = cv2.distanceTransform(1 - cover, cv2.DIST_L2, 5)
    clear = np.clip(distance / 22, 0, 1)
    yy, xx = np.indices(mask.shape)
    u = np.float32(10 + np.abs((xx + 39 + 3 * np.sin(yy / 65)) % 155 - 77))
    v = np.float32(np.clip(yy, 0, 149))
    drape = cv2.remap(first, u, v, cv2.INTER_LINEAR)
    left = cv2.GaussianBlur(drape, (0, 0), 2.0)
    right = np.flip(left, axis=1) * 0.64 + 0.36 * first[:, :1].mean((0, 1))
    weight = np.clip((xx - 270) / 180, 0, 1)[:, :, None]
    drape = np.uint8((1 - weight) * left + weight * right)
    wall_mix = (clear * np.clip((166 - yy) / 22, 0, 1))[:, :, None]
    wall = np.uint8(wall_mix * plate + (1 - wall_mix) * drape)
    floor_mix = (clear * np.clip((yy - 162) / 20, 0, 1))[:, :, None]
    ground = np.uint8(floor_mix * plate + (1 - floor_mix) * clean_floor)
    return (plate, wall, ground)


def backdrop(view, cam, wall, ground):
    y, x = np.indices((480, 640))
    rays = view.rays(np.stack((x, y), axis=-1))
    c = view.center
    floor_dist = (-0.728 - c[2]) / np.minimum(rays[:, :, 2], -1e-05)
    rear_dist = (0.72 - c[1]) / np.maximum(0.001, rays[:, :, 1])
    points = c + np.minimum(floor_dist, rear_dist)[:, :, None] * rays
    pix = cam.proj(points).astype('float32')
    u, v = (pix[:, :, 0], pix[:, :, 1])
    inset = np.minimum.reduce([u, 639 - u, v, 479 - v])
    alpha = np.clip((inset + 4) / 40, 0, 1)[:, :, None]
    surface = cv2.remap(ground, pix, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    xw, yw = (points[:, :, 0], points[:, :, 1])
    tone = 3.4 * np.cos(4 * xw + 3 * yw) + 1.5 * np.cos(14 * xw - 6 * yw)
    surface = np.uint8(alpha * surface + (1 - alpha) * (np.array([142, 144, 140]) + tone[:, :, None]))
    wall_uv = np.stack((u, abs((v + 140) % 280 - 140)), axis=-1)
    cloth = cv2.remap(wall, wall_uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    cloth = cv2.GaussianBlur(cloth, (0, 0), 1.25)
    # The cloth bends onto the table over a narrow strip.
    blend = np.clip((rear_dist - floor_dist) / 0.045 + 0.5, 0, 1)[:, :, None]
    return np.uint8(blend * surface + (1 - blend) * cloth)


def side_panel():
    im = np.empty((290, 400, 3), 'uint8')
    rows = np.arange(290)[:, None] / 290
    im[:] = np.uint8(np.array([110, 119, 126])[None, :] * (1.03 - 0.14 * rows))[:, None, :]
    cv2.rectangle(im, (12, 9), (389, 280), (104, 112, 119), 2)
    for j in range(8):
        for k in range(8):
            x = 236 + 15 * k
            y = 39 + j * 6
            cv2.line(im, (x, y), (x + 8, y), (78, 86, 94), 2)
    for x in [13,388]:
        for y in [16, 274]:
            cv2.circle(im, (x, y), 2, (69, 74, 80), -1)
    return im


class FloorMirror(Camera):
    def __init__(self, view):
        self.f, self.k = (view.f, view.k)
        plane = -0.728
        flip = np.diag([1.0, 1.0, -1.0])
        self.R = view.R @ flip
        self.T = view.T + view.R @ np.array([0.0, 0.0, 2 * plane])
        self.center = -self.T @ self.R

    def proj(self, points):
        return (super().proj(points) + 0.5) * 0.25 - 0.5


class Movie:
    def __init__(self,cam,first,mask,door,robots,out):
        self.cam = cam
        self.first = first
        self.door = door
        self.robots = robots
        self.views = [cam, other_camera()]
        plate, wall, ground = background(cam, first, mask, door, robots)
        self.bases = []
        self.pipes = []
        self.mirrors = []
        self.floor_layers = []
        initial = [robot.place(0) for robot in robots]
        for j,view in enumerate(self.views):
            im = backdrop(view, cam, wall, ground) if j else plate.copy()
            if j==0:
                cut = np.zeros(mask.shape, 'uint8')
                pix = cam.proj(case_to_world(door.simple_v, door.pose))
                cv2.fillConvexPoly(cut, cv2.convexHull(np.int32(pix)), 1)
                cut = cv2.dilate(cut | mask.astype('uint8'), np.ones((5, 5), 'uint8'))
                im[cut > 0] = ground[cut > 0]
            ras = Raster(view, im)
            self.shell(ras, first, door)
            self.contact_shadow(ras, door)
            self.bases.append((ras.im, ras.z, ras.ids))
            filename = ['camera.mp4', 'novel.mp4'][j]
            self.pipes.append(subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '640x480', '-r', '10', '-i', '-', '-vcodec', 'libx264', '-threads', '1', '-preset', 'veryfast', '-crf', '17', '-pix_fmt', 'yuv420p', str(out / filename)], stdin=subprocess.PIPE))
            mirror = FloorMirror(view)
            sky = np.empty((120, 160, 3), 'uint8')
            sky[:] = [155, 157, 153]
            reflected = Raster(mirror, sky)
            self.shell(reflected, first, door)
            back = (reflected.im, reflected.z)
            reference = self.reflection(mirror, back, 0.0, initial)
            self.mirrors.append((mirror, back, reference))

            initial_shade = self.floor_shadow(0.0, initial, view)
            y, x = np.indices((120, 160))
            rays = view.rays(np.stack((4 * x + 1.5, 4 * y + 1.5), axis=-1))
            dist = (-0.728 - view.center[2]) / np.minimum(rays[:, :, 2], -1e-05)
            plane = view.center + dist[:, :, None] * rays
            R, T = mounting(door.pose)
            local = (plane - T) @ R
            # Irradiance from four area samples on the cavity opening.
            irradiance = np.zeros(dist.shape)
            for bulb in [[.24,.05,-.43],[.73,.05,-.43],[.24,.05,-.23],[.73,.05,-.23]]:
                v = bulb - local
                irradiance += np.maximum(v[:, :, 2], 0) * np.maximum(v[:, :, 1], 0) / (v * v).sum(-1) ** 2
            irradiance *= local[:, :, 1] < 0.012
            visible_ground = (plane[:, :, 1] < 0.72) & (dist > 0)
            self.floor_layers.append((initial_shade, irradiance[:, :, None] * np.array([0.1, 1.15, 4.0]), visible_ground))

    def reflection(self,mirror,back,angle,parts):
        im, z = back
        ras = Raster(mirror, im.copy())
        ras.z[:] = z
        self.door.materials(ras, angle, self.door.texture)
        for arm in parts:
            for v, f, c, n in arm:
                ras.mesh(v, f, c, 2)
        return cv2.GaussianBlur(ras.im.astype('float32'), (0, 0), 3.1)

    def shell(self,ras,first,door):
        pose = door.pose
        cam = self.cam
        p = door.p
        def surface(coords,tex,project=False):
            v, f, attr = quad(*coords)
            v = case_to_world(v, pose)
            if project:
                attr = np.c_[cam.proj(v), attr[:, 2]]
            else:
                attr *= np.array([tex.shape[1] - 1, tex.shape[0] - 1, 1])
            ras.mesh(v, f, attr, 4, tex)
        for j, coords in enumerate(interior_geom(p[1])):
            surface(coords, cv2.imread(str(ROOT / f'interior{j}.jpg')))
        box = cuboid(-0.013, 1.236, -0.056, 0.855, -0.709, 0.011)
        side = side_panel()
        surface(box[[2, 1, 5, 6]], side)
        surface(box[[0, 3, 7, 4]], side)
        surface(box[[0, 1, 2, 3]], first, True)
        # The control column and its beveled foot.
        control = cuboid(1.0, 1.236, -p[2], 0.025, -0.71, 0.002)
        surface(control[[0, 3, 7, 4]], side)
        surface(control[[0, 1, 2, 3]], first, True)
        def strip(x0,x1,z0,z1):
            surface([[x0, -p[2], z1], [x1, -p[2], z1], [x1, -p[2], z0], [x0, -p[2], z0]], first, True)
        strip(1, 1.236, -0.533, 0.002)
        strip(1, 1.236, -0.71, -0.679)
        self.button_socket(ras)
        # The feet and recessed lip under the sheet metal leave a narrow dark band.
        base = cuboid(0.02, 1.215, 0.038, 0.8, -0.73, -0.696)
        for ix in ([3,2,6,7],[2,1,5,6],[0,3,7,4]):
            v, f, attr = quad(*base[ix], nu=16, nv=3)
            shade = (1 - 0.22 * attr[:, 1:2]) * np.array([61, 67, 69])
            ras.mesh(case_to_world(v, pose), f, shade, 4)

    def button_socket(self,ras):
        door = self.door
        if not hasattr(self,'button_faces'):
            n = 48
            phi = 2 * np.pi * np.arange(n) / n
            dx, dz = (np.cos(phi), np.sin(phi))
            def rounded(rx,rz,y,power):
                scale = (abs(dx / rx) ** power + abs(dz / rz) ** power) ** (-1 / power)
                return np.c_[1.118 + scale * dx, np.full(n, y), -0.606 + scale * dz]
            y = -door.p[2]
            scale = np.minimum(0.118 / np.maximum(abs(dx), 1e-06), 0.073 / np.maximum(abs(dz), 1e-06))
            outer = np.c_[1.118 + scale * dx, np.full(n, y), -0.606 + scale * dz]
            # Include the exact four corners of the rectangular hole in the ring.
            slope = 0.073 / 0.118
            for sx,sz in [(1,1),(-1,1),(-1,-1),(1,-1)]:
                j = np.argmin((dx - sx / (1 + slope * slope) ** 0.5) ** 2 + (dz - sz * slope / (1 + slope * slope) ** 0.5) ** 2)
                outer[j] = [1.118 + sx * 0.118, y, -0.606 + sz * 0.073]
            rim = rounded(0.087, 0.047, y - 0.012, 4)
            edge = rounded(0.083, 0.044, y - 0.016, 4)
            back = rounded(0.08, 0.042, y + 0.082, 4)
            self.sleeve = np.vstack([outer, rim, edge, back])
            j = np.arange(3 * n)
            k = j // n * n + (j + 1) % n
            self.sleeve_faces = np.vstack([np.c_[j, k, j + n], np.c_[k, k + n, j + n]]).astype('int32')
            attrs = np.c_[self.cam.proj(case_to_world(self.sleeve, door.pose)), np.zeros(4 * n)]
            self.sleeve_uv = attrs
            xy = rounded(0.081, 0.043, y - 0.02, 4)
            self.pad = np.vstack([xy, rounded(0.077, 0.039, y - 0.022, 4), [1.118, y - 0.022, -0.606]])
            j = np.arange(n)
            k = (j + 1) % n
            self.button_faces = np.vstack([np.c_[j, k, j + n], np.c_[k, k + n, j + n], np.c_[j + n, k + n, np.full(n, 2 * n)]]).astype('int32')
            self.pad_uv = np.c_[self.cam.proj(case_to_world(self.pad, door.pose)), np.zeros(len(self.pad))]
        face = self.sleeve_faces
        material = np.all(face < 144, axis=1)
        pts = case_to_world(self.sleeve, door.pose)
        ras.mesh(pts, face[material], self.sleeve_uv, 4, self.first)
        ras.mesh(pts, face[~material], np.tile([68, 74, 78], (len(pts), 1)), 4)

    def rocker(self,ras,travel):
        pts = self.pad.copy()
        pts[:, 1] += travel * (1.225 - pts[:, 0]) / 0.106
        ras.mesh(case_to_world(pts, self.door.pose), self.button_faces, self.pad_uv, 4, self.first)

    def contact_shadow(self,ras,door):
        corners = cuboid(-0.01, 1.24, -0.005, 0.85, -0.724, -0.724)
        v = case_to_world(corners, door.pose)
        m = np.zeros((480, 640), 'uint8')
        cv2.fillConvexPoly(m, cv2.convexHull(np.int32(ras.cam.proj(v))), 150)
        shadow = cv2.GaussianBlur(m, (0, 0), 4.0)
        shadow[ras.ids != 0] = 0
        ras.im[:] = np.uint8(ras.im * (1 - shadow[:, :, None] / 255.0))
    def door_shadow(self,ras,angle,parts):
        face = self.door.transform(np.array([0.5, -0.064, -0.35]), angle)
        normal = self.door.normal_matrix @ np.array([-np.sin(angle), -np.cos(angle), 0])
        ray = np.array([0.36, 0.48, -1.0])
        den = normal @ ray
        if den >= -0.05:
            return
        m = np.zeros((480, 640), 'uint8')
        for arm in parts:
            for v,_,__,___ in arm:
                sub = v[::12]
                dist = -(sub - face) @ normal / den
                ok = (dist > 0) & (dist < 0.95)
                if np.count_nonzero(ok) < 3:
                    continue
                uv = ras.cam.proj(sub[ok] + dist[ok, None] * ray)
                cv2.fillConvexPoly(m, cv2.convexHull(np.int32(uv)), 53)
        sm = cv2.resize(cv2.GaussianBlur(cv2.resize(m, (160, 120)), (0, 0), 2.6), (640, 480))
        sm[ras.ids != 1] = 0
        ras.im[:] = np.uint8(ras.im * (1 - sm[:, :, None] / 255.0))
    def floor_shadow(self,angle,parts,view):
        meshes = [self.door.transform(self.door.simple_v, angle)]
        meshes.extend((v[::24] for arm in parts for v, f, col, n in arm))
        total = np.zeros((120, 160), 'float32')
        for direction,door_weight,arm_weight,blur in [((.93,.79),.275,.17,2.4),((-.80,.78),.084,.14,4.3)]:
            shadow = np.zeros((2, 120, 160), 'uint8')
            for j,v in enumerate(meshes):
                ground = v.copy()
                ground[:, :2] += np.maximum(0.0, ground[:, 2:3] + 0.728) * direction
                ground[:, 2] = -0.728
                uv = np.int32((view.proj(ground) + 0.5) * 16 - 32)
                cv2.fillConvexPoly(shadow[int(j > 0)], cv2.convexHull(uv), 255, shift=6)
            attenuation = shadow[0] * (door_weight / 255) + shadow[1] * (arm_weight / 255)
            total += cv2.GaussianBlur(attenuation, (0, 0), blur)
        return total

    def frame(self,i,angle,button,parts):
        for idx,(view,base,pipe) in enumerate(zip(self.views,self.bases,self.pipes)):
            im, depth, ids = base
            mirror, back, ref = self.mirrors[idx]
            sheen = self.reflection(mirror, back, angle, parts) - ref
            initial_shade, lamp, ground = self.floor_layers[idx]
            shadow = self.floor_shadow(angle, parts, view)
            change = np.clip(initial_shade - shadow, -0.65, 0.65) * ground
            sky_change = (0.075 if idx == 0 else 0.13) * sheen
            lit = lamp * min(1.0, np.sin(angle) / 0.81) + sky_change
            lit *= ground[:, :, None]
            delta = cv2.resize(lit, (640, 480), interpolation=cv2.INTER_LINEAR)
            delta += im * cv2.resize(change, (640, 480))[:, :, None]
            delta[ids != 0] = 0
            ras = Raster(view, np.uint8(np.clip(im + delta, 0, 255)))
            ras.z[:] = depth
            ras.ids[:] = ids
            self.rocker(ras, button)
            self.door.draw(ras, angle, button)
            self.door_shadow(ras, angle, parts)
            for piece in parts:
                RobotMesh.draw(ras, piece)
            if idx == 0 and i == 0:
                ras.im = self.first
            else:
                ras.im = cv2.GaussianBlur(ras.im, (3, 3), 0.61)
            pipe.stdin.write(ras.im.tobytes())
    def close(self):
        for pipe in self.pipes:
            pipe.stdin.close()
            if pipe.wait() != 0:
                raise OSError('video encoder failed')
