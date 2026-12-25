"""Perspective-correct depth, object IDs, textured color and soft shadows."""
import ctypes as ct
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from geometry import Camera
from scene import LIGHT, Robot, norm, box, join

ROOT = Path(__file__).resolve().parent
lib = ct.CDLL(str(ROOT / 'raster.so'))
raster = lib.draw
raster.argtypes = [ct.c_int]*3 + [ct.c_void_p]*4 + [ct.c_int]*4 + [ct.c_void_p]*3
raster.restype = None
shade = lib.shade
shade.argtypes = [ct.c_int] + [ct.c_void_p]*6 + [ct.c_int, ct.c_int, ct.c_float, ct.c_void_p]
shade.restype = None


def project(cam, xyz):
    cp = xyz @ cam.r.T + cam.t
    uv = cp[:, :2] / np.maximum(cp[:, 2:], .002)
    uv = uv * (1 + cam.k * np.sum(uv * uv, axis=1, keepdims=True)) * cam.f + cam.c
    return np.ascontiguousarray(np.column_stack((uv, cp[:, 2])), np.float32)


def draw(tri, screen, attr, tex, mode, obj, depth, ids, image):
    h, w = depth.shape
    raster(w, h, len(tri), tri.ctypes.data, screen.ctypes.data, attr.ctypes.data,
           tex.ctypes.data, tex.shape[1], tex.shape[0], mode, obj,
           depth.ctypes.data, ids.ctypes.data, image.ctypes.data)


def clean_plate(first, mask):
    h, w = mask.shape
    yy, xx = np.mgrid[:h, :w]
    bad = cv2.dilate(mask.astype('uint8'), np.ones((9, 9), np.uint8)) > 0
    corner = ((xx < 142 + (yy - 205) * .11) | (xx > 521 - (yy - 205) * .13))
    bad |= corner & (yy > 193) & (yy < 466)
    weights = (~bad).astype('f4')
    color = first * weights[:, :, None]
    pyramid = [(color, weights)]
    for _ in range(7):
        color, weights = cv2.pyrDown(color), cv2.pyrDown(weights)
        pyramid.append((color, weights))
    fill = color / np.maximum(.001, weights[:, :, None])
    for color, weights in reversed(pyramid[:-1]):
        fill = cv2.pyrUp(fill, dstsize=(color.shape[1], color.shape[0]))
        fill = color + (1 - weights[:, :, None]) * fill

    # Continue the line between the table panels under the initially covered area.
    centers = []
    for y in (7, 15, 26, 37, 310, 330, 350, 380, 410, 440):
        x = round(313 + .05*y)
        scan = first[y, x-8:x+9].mean(1)
        offset = np.argmin(scan)
        if 0 < offset < 16 and np.median(scan) - scan[offset] > 10:
            centers.append((y, x+offset-8))
    if len(centers) >= 3:
        a, b = np.polyfit(*np.array(centers).T, 1)
        line = np.exp(-((xx-(a*yy+b)) / 1.15)**2)
        fill -= 23 * line[:, :, None] * bad[:, :, None]
    return fill.clip(0, 255).astype('uint8')


def look_at(origin, target, principal, focal):
    cam = Camera()
    forward = norm(np.subtract(target, origin))
    right = norm(np.cross(forward, [0, 0, 1]))
    cam.r = np.array([right, np.cross(forward, right), forward])
    cam.t = -cam.r @ origin
    cam.c, cam.f, cam.k = np.array(principal), focal, 0.
    return cam

def novel_background(cam, basecam, plate, table):
    y, x = np.mgrid[:480, :640]
    uv = np.stack([x + .5, y + .5], axis=-1)
    origin = -cam.t @ cam.r
    ground = cam.to_plane(uv, table)
    gx, gy = ground[..., 0], ground[..., 1]
    tabletop = (abs(gy + .28) < .73) & (abs(gx - .40) < .77)
    sample = basecam.project(ground)
    sx, sy = sample.transpose(2, 0, 1)
    albedo = cv2.remap(plate, sx.astype('f4'), sy.astype('f4'), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE).astype(float)
    diffuse = np.median(plate[75:440:4, 145:495:4].reshape(-1, 3), axis=0)
    weight = np.clip(np.minimum.reduce([sx - 125, 505 - sx, sy - 15, 440 - sy]) / 65, 0, 1)
    color = diffuse + weight[:, :, None] * np.clip(albedo - diffuse, -12, 12) * .45
    # The panel joint stays fixed in world coordinates. The glossy reflection
    # moves across the tabletop when viewed from the opposite side.
    seam = np.exp(-((sx - (313. + .05 * sy)) / 1.35) ** 2)
    color -= seam[:, :, None] * 22
    light = np.array([.77, -.615, 1.23])
    reflected = norm(light - ground) * np.array([-1., -1., 1.])
    ray = norm(origin - ground)
    cosine = np.sum(ray * reflected, axis=2).clip(0., 1.)
    noise = np.random.default_rng(28).normal(0., .85, gx.shape)
    color += (105. * cosine ** 145 + 1.2 * np.sin(gy * 19 + gx * 28) + noise)[:, :, None]

    floor_height = table - .71
    floor = cam.to_plane(uv, floor_height)
    fx, fy = floor[:, :, 0], floor[:, :, 1]
    # Ambient fill and a broad shadow from the table fall on the ground plane.
    above = floor + (light - floor) * ((table - floor_height) / (light[2] - floor_height))
    edge = np.maximum(abs(above[:, :, 0] - .4) - .77, abs(above[:, :, 1] + .28) - .73)
    blocked = np.clip((.18 - edge) / .36, 0, 1)
    floor_light = 145 + 28 / (1 + (fx - .77)**2 + (fy + .615)**2) - 31 * blocked
    floor_light += .9 * np.sin(2.3 * fx + 1.1 * fy) + .65 * noise
    room = floor_light[:, :, None] + np.array([3., 2., 0.])
    return np.uint8(np.clip(np.where(tabletop[:, :, None], color, room), 0, 255))


def table_structure(table):
    parts = []
    for x in (-.325, 1.125):
        parts.append(box([x, -.28, table-.024], [.028, .718, .019], .003, [106, 110, 108]))
        for y in (-.964, .406):
            parts.append(box([x, y, table-.34], [.025, .025, .33], .003, [108, 109, 104]))
    for y in (-1.004, .444):
        parts.append(box([.40, y, table-.025], [.77, .007, .024], .002, [119, 124, 124]))
    parts.append(box([-.364, -.28, table-.025], [.007, .73, .024], .002, [137, 140, 138]))
    base_rail = box([-.012, -.28, table+.006], [.035, .402, .012], .004, [32, 35, 33])
    return join(parts), base_rail


def static_buffers(cam, background, rail, supports, ground_depth, scale):
    size = (640*scale, 480*scale)
    image = cv2.resize(background, size, interpolation=cv2.INTER_LINEAR)
    depth = np.zeros(image.shape[:2], 'f4')
    ids = np.zeros(depth.shape, 'uint8')
    if supports is not None:
        for mesh in (supports, rail):
            v, t, c = mesh
            screen = project(cam, v)
            screen[:, :2] *= scale
            draw(t, screen, c, background, 1, 2, depth, ids, image)
            if mesh is supports:
                floor = cv2.resize(ground_depth, size, interpolation=cv2.INTER_NEAREST)
                covered = (floor > 0) & (depth < 1/np.maximum(floor, .001))
                image[covered] = cv2.resize(background, size)[covered]
                depth[covered], ids[covered] = 0, 0
    floor = cv2.resize(ground_depth, size, interpolation=cv2.INTER_NEAREST)
    inv_floor = np.where(floor > 0, 1/np.maximum(.001, floor), 0)
    np.maximum(depth, inv_floor, out=depth)
    return depth, ids, image


class Scene:
    def __init__(self, first, mask, cam, table, pos, chains, tri, render):
        self.cam, self.tri, self.robot = cam, tri, Robot(chains)
        self.first, self.render = first, render
        self.tex = np.zeros((1, 1, 3), 'uint8')
        self.uv = np.zeros((pos[0].size//3, 3), 'f4')
        self.cameras = [cam]
        self.blank = np.zeros((1, 1, 3), 'uint8')
        yy, xx = np.mgrid[:480, :640]
        pixels = np.stack([xx+.5, yy+.5], axis=-1)
        if not render:
            ground = cam.to_plane(pixels, table)
            on_table = (abs(ground[:, :, 1]+.28) < .73) & (abs(ground[:, :, 0]-.40) < .77)
            distance = (ground @ cam.r.T + cam.t)[:, :, 2]
            floor = np.ascontiguousarray(np.where(on_table, distance, 0), 'f4')
            self.floor_depth = np.where(floor > 0, 1/np.maximum(.001, floor), 0)
            return
        novel = look_at([1.49, -1.09, .76], [.30, -.27, .056], [320, 238], 603)
        self.cameras.append(novel)
        near = distance_transform_edt(~mask, return_distances=False, return_indices=True)
        self.tex = np.ascontiguousarray(first[tuple(near)])
        self.uv[:, :2] = cam.project(pos[0].reshape(-1, 3))
        plate = clean_plate(first, mask)
        backgrounds = [plate, novel_background(novel, cam, plate, table)]
        self.shadow_cam = look_at(LIGHT, [.35, -.27, table], [320, 320], 635)
        sc = self.shadow_cam
        supports, rail = table_structure(table)
        self.rays, self.native, self.fine = [], [], []
        for index, view in enumerate(self.cameras):
            center = -view.t @ view.r
            ground = view.to_plane(pixels, table)
            depth = (ground @ view.r.T + view.t)[:, :, 2]
            world_ray = (ground-center) / depth[:, :, None]
            on_table = (abs(ground[:, :, 1]+.28) < .73) & (abs(ground[:, :, 0]-.40) < .77)
            floor = np.ascontiguousarray(np.where(on_table, depth, 0), 'f4')
            self.rays.append((np.ascontiguousarray(world_ray @ sc.r.T, 'f4'), floor,
                              np.ascontiguousarray(center @ sc.r.T + sc.t, 'f4')))
            fixed = supports if index else None
            self.native.append(static_buffers(view, backgrounds[index], rail, fixed, floor, 1))
            self.fine.append(static_buffers(view, backgrounds[index], rail, fixed, floor, 2))
        self.rest = []
        for pp, rr, op in chains:
            displacement = np.linalg.norm(pp-pp[0], axis=2).max(1)
            rotation = np.linalg.norm(rr[:, 6]-rr[0, 6], axis=(1, 2))
            movement = displacement + .04*rotation + .05*abs(op-op[0])
            self.rest.append(np.exp(-(movement/.006)**2))
        self.rest_masks = [np.float32(side & (yy > 185) & ~mask) for side in (xx < 150, xx > 510)]
        self.rest_masks = [cv2.GaussianBlur(m, (0, 0), 4)[:, :, None] for m in self.rest_masks]

    def shadow_map(self, robot, cloth):
        depth = np.zeros((640, 640), 'f4')
        ids = np.zeros(depth.shape, 'uint8')
        v, t, c = robot
        draw(t, project(self.shadow_cam, v), c, self.tex, 0, 2, depth, ids, self.blank)
        draw(self.tri, project(self.shadow_cam, cloth), self.uv, self.tex, 0, 1, depth, ids, self.blank)
        return depth

    def frame(self, index, sheet):
        geometry = self.robot.meshes(index, self.render)
        v, t, c = geometry[:3]
        cloth = sheet.reshape(-1, 3)
        images = []
        if self.render:
            shadow = self.shadow_map(geometry[:3], cloth)
            normal = norm(np.cross(np.gradient(sheet, axis=0), np.gradient(sheet, axis=1))).reshape(-1, 3)
            light = norm(LIGHT-cloth)
        for view_index, cam in enumerate(self.cameras):
            if self.render:
                depth, ids = [a.copy() for a in self.native[view_index][:2]]
            else:
                depth, ids = self.floor_depth.copy(), np.zeros((480, 640), 'uint8')
            towel_screen, robot_screen = project(cam, cloth), project(cam, v)
            draw(self.tri, towel_screen, self.uv, self.tex, 0, 1, depth, ids, self.blank)
            draw(t, robot_screen, c, self.tex, 0, 2, depth, ids, self.blank)
            if view_index == 0:
                mask = ids == 1
            if not self.render:
                continue

            # Shade the side of the material that faces the current camera.
            center = -cam.t @ cam.r
            side = np.where(np.sum((center-cloth)*normal, axis=1) >= 0, 1., -1.)
            cosine = np.sum(normal*light, axis=1)*side
            self.uv[:, 2] = np.clip((.44 + .56*np.maximum(cosine, 0))/(.44 + .56*light[:, 2]), .44, 1.11)
            paint = self.robot.colors(v, c, geometry[3], center)
            high_depth, high_ids, image = [buf.copy() for buf in self.fine[view_index]]
            towel_screen[:, :2] *= 2
            robot_screen[:, :2] *= 2
            draw(self.tri, towel_screen, self.uv, self.tex, 2, 1, high_depth, high_ids, image)
            draw(t, robot_screen, paint, self.tex, 1, 2, high_depth, high_ids, image)
            image = cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA)
            rays, floor, origin = self.rays[view_index]
            attenuation = np.zeros(depth.shape, 'f4')
            shade(depth.size, rays.ctypes.data, floor.ctypes.data, depth.ctypes.data, ids.ctypes.data,
                  origin.ctypes.data, shadow.ctypes.data, 640, 640, self.shadow_cam.f, attenuation.ctypes.data)
            attenuation = cv2.GaussianBlur(attenuation, (0, 0), 2.1)
            image = (image * (1-attenuation[:, :, None]*np.array([1.085,.993,.924], dtype='f4'))).astype('uint8')
            if view_index == 0:
                # Retain observed appearance for hardware resting at its first-frame pose.
                for b in (0, 1):
                    weight = self.rest[b][index]
                    if weight > .002:
                        blend = weight * self.rest_masks[b] * (ids != 1)[:, :, None]
                        image = np.uint8(image*(1-blend) + self.first*blend)
            images.append(image)
        return mask, images


class Video:
    def __init__(self, path):
        import imageio_ffmpeg
        command = [imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-y', '-threads', '1',
                   '-filter_threads', '1', '-filter_complex_threads', '1', '-f', 'rawvideo',
                   '-pix_fmt', 'bgr24', '-s', '640x480', '-r', '10', '-i', '-', '-c:v', 'libx264',
                   '-threads', '1', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', str(path)]
        self.pipe = subprocess.Popen(command, stdin=subprocess.PIPE)

    def write(self, frame):
        self.pipe.stdin.write(frame.tobytes())

    def close(self):
        self.pipe.stdin.close()
        if self.pipe.wait():
            raise RuntimeError('Video encoder failed')
