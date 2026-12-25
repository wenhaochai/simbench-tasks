import numpy as np
import cv2
from model import ROOT
from scene import turn, case_to_world


def quad(a,b,c,d,nu=12,nv=10):
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
    u = u.ravel()[:, None]
    v = v.ravel()[:, None]
    a, b, c, d = map(np.array, [a, b, c, d])
    verts = (1 - v) * (a * (1 - u) + b * u) + v * (d * (1 - u) + c * u)
    inds = np.arange(nu * nv).reshape(nv, nu)[:-1, :-1].ravel()
    faces = np.vstack([np.stack([inds, inds + 1, inds + nu], 1), np.stack([inds + 1, inds + nu + 1, inds + nu], 1)]).astype('int32')
    return (verts, faces, np.c_[u, v, np.zeros(len(u))])

def cuboid(x0,x1,y0,y1,z0,z1):
    return np.array([[x0, y1, z1], [x1, y1, z1], [x1, y0, z1], [x0, y0, z1], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0], [x0, y0, z0]])

SURF = [[0, 1, 2, 3], [3, 2, 6, 7], [2, 1, 5, 6], [1, 0, 4, 5], [0, 3, 7, 4], [7, 6, 5, 4]]
APERTURE = (0.079, 0.875, 0.017, 0.665, -0.62, -0.098)

def interior_geom(h):
    x0, x1, y0, y1, z0, z1 = APERTURE
    def front(l, r, b, t):
        return [[l, y0, t], [r, y0, t], [r, y0, b], [l, y0, b]]
    cavity = cuboid(*APERTURE)
    return [front(0, 1, z1, 0.003), front(0, 1, -h, z0), front(0, x0, z0, z1), front(x1, 1, z0, z1)] + [cavity[f].tolist() for f in [[4, 5, 6, 7], [0, 1, 5, 4], [3, 0, 4, 7], [1, 2, 6, 5], [3, 2, 1, 0]]]


class Door:
    def __init__(self,p,pose,cam,first,mask=None):
        from scene import mounting,panel
        from scipy.ndimage import distance_transform_edt
        self.p = p
        self.pose = pose
        self.parts = []
        asset = np.load(ROOT / 'panel.npz')
        self.simple_v = asset['v']
        self.simple_f = asset['f']
        self.pivot = asset['pivot']
        R, T = mounting(pose)
        self.normal_matrix = R
        C = (cam.center - T) @ R
        self.texture = first.copy()
        if mask is not None:
            y, x = np.where(mask)
            bb = np.s_[max(y.min() - 20, 0):min(y.max() + 21, 480), max(x.min() - 20, 0):min(x.max() + 21, 640)]
            inside = mask[bb]
            indices = distance_transform_edt(~inside, return_distances=False, return_indices=True)
            self.texture[bb] = first[bb][tuple(indices)]
        window = cam.proj(case_to_world(panel(p)[:4], pose))
        self.gmask = np.zeros(first.shape[:2], 'uint8')
        cv2.fillConvexPoly(self.gmask, cv2.convexHull(np.int32(window)), 255)
        self.gmask = cv2.GaussianBlur(cv2.dilate(self.gmask, np.ones((9, 9), 'uint8')), (0, 0), 1.5)
        x, y, w, h = cv2.boundingRect(self.gmask)
        self.roi = np.s_[y:y + h, x:x + w]
        g = cv2.cvtColor(self.texture[self.roi], cv2.COLOR_BGR2GRAY)
        self.alpha = (self.gmask[self.roi] / 255.0 * np.clip((95.0 - g) / 36.0, 0, 1))[:, :, None]
        self.glass = self.texture[self.roi].astype('float32')
        self.liner = cv2.imread(str(ROOT / 'liner.jpg'))
        ypix, xpix = np.indices((h, w))
        rays = cam.rays(np.stack((xpix + x, ypix + y), axis=-1)) @ R
        self.window_points = C + rays * ((-p[2] - C[1]) / rays[:, :, 1])[:, :, None]
        groups = [[], [], []]
        triangles = [[], [], []]
        attributes = [[], [], []]
        counts = [0, 0, 0]
        for ids,normal in zip(self.simple_f,asset['n']):
            poly = self.simple_v[ids]
            cent = poly.mean(0)
            front = normal @ (C - cent) > 0
            back = normal[1] > 0.68 and cent[1] > -0.028
            material = 0 if front else 1 if back else 2
            # Tessellate to preserve the nonlinear calibration of the source lens.
            level = max(1, int(np.ceil(np.max(np.linalg.norm(poly - np.roll(poly, 1, axis=0), axis=1)) / 0.11)))
            v = []
            f = []
            index = {}
            for a in range(level+1):
                for b in range(level-a+1):
                    index[a, b] = len(v)
                    v.append(poly[0] + (poly[1] - poly[0]) * a / level + (poly[2] - poly[0]) * b / level)
            for a in range(level):
                for b in range(level-a):
                    f.append([index[a, b], index[a + 1, b], index[a, b + 1]])
                    if a + b < level - 1:
                        f.append([index[a, b + 1], index[a + 1, b], index[a + 1, b + 1]])
            v = np.array(v)
            if material == 0:
                attr = np.c_[cam.proj(case_to_world(v, pose)), np.zeros(len(v))]
            elif material == 1:
                attr = np.c_[(1 - v[:, 0]) * (self.liner.shape[1] - 1), -v[:, 2] / p[1] * (self.liner.shape[0] - 1), np.zeros(len(v))]
            else:
                br = 0.83 + 0.41 * normal[2] + 0.12 * np.cos((v[:, 1] + 0.062) * 20) + 0.055 * v[:, 2]
                attr = br[:, None] * (np.array([89, 98, 107]) + max(0, normal[2]) * np.array([5, 1, -4]))
            groups[material].append(v)
            attributes[material].append(attr)
            triangles[material].append(np.int32(f) + counts[material])
            counts[material] += len(v)
        for j in range(3):
            if groups[j]:
                self.parts.append((np.vstack(groups[j]), np.vstack(triangles[j]), np.vstack(attributes[j]), j, 1))
        faces = np.array([f for ix in SURF for f in ([ix[0], ix[1], ix[2]], [ix[0], ix[2], ix[3]])], np.int32)
        for height in [-.20,-.43]:
            q = cuboid(0.974, 0.987, -0.002, 0.071, height - 0.027, height)
            q[q[:, 1] > 0.035, 2] -= 0.009
            self.parts.append((q, faces, np.tile([19, 21, 24], (8, 1)), 2, 3))
            q = cuboid(0.974, 0.987, 0.048, 0.071, height - 0.049, height - 0.009)
            self.parts.append((q, faces, np.tile([16, 18, 21], (8, 1)), 2, 3))
    def transform(self, v, a):
        return case_to_world(turn(v - self.pivot, -a) + self.pivot, self.pose)
    def materials(self,raster,angle,tex):
        for v,f,attr,mat,lab in self.parts:
            material = tex if mat == 0 else self.liner if mat == 1 else None
            raster.mesh(self.transform(v, angle), f, attr, lab, material)

    def draw(self,raster,angle,button=0.):
        if not raster.color:
            raster.mesh(self.transform(self.simple_v, angle), self.simple_f, self.simple_v, 1)
            return
        centre = self.transform(np.array([0.5, -0.065, -0.35]), angle)
        eye = raster.cam.center - centre
        eye /= np.linalg.norm(eye)
        normal = self.normal_matrix @ turn(np.array([0, -1, 0]), -angle)
        cosine = max(0.0, normal @ eye)
        grazing = np.clip((1 - cosine) ** 2.3, 0, 1)
        lamp = max(np.clip((button - 0.002) / 0.004, 0, 1), np.clip(angle / 0.002, 0, 1))
        source_uv = raster.cam.proj(self.transform(self.window_points, angle)).astype('float32')
        behind = cv2.remap(raster.im, source_uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        behind = cv2.GaussianBlur(behind, (0, 0), 1.5)
        inside = cv2.remap(raster.ids, source_uv, None, cv2.INTER_NEAREST) == 4
        # The tinted perforated window transmits the lit cavity and reflects
        # the diffuse surroundings at grazing incidence.
        gain = 0.6 * lamp * inside[:, :, None] * (1 - grazing)
        transmitted = np.maximum(behind.astype('float32') - [41, 47, 46], 0) * [0.26, 0.34, 0.66]
        reflection = grazing ** 0.85 * 0.88
        glass = self.glass + gain * transmitted
        glass = (1 - reflection) * glass + reflection * np.array([134, 132, 126])
        gain = np.sin(angle) ** 2 * np.array([0.095, 0.049, -0.014]) + 1
        tex = np.uint8(np.clip(self.texture * gain, 0, 255))
        tex[self.roi] = np.uint8(np.clip(self.glass + (glass - self.glass) * self.alpha, 0, 255))
        self.materials(raster, angle, tex)
