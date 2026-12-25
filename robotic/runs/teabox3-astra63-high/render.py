"""Camera and material setup for the triangle rasterizer in draw.cpp."""
import ctypes
from pathlib import Path

import cv2
import numpy as np
from scene import camP, camR, f, center, project, rotate, Z

raster = ctypes.CDLL(str(Path(__file__).with_name('draw.so'))).render
ptr = ctypes.c_void_p
raster.argtypes = [ptr, ptr, ptr, ptr, ctypes.c_int, ctypes.c_int, ptr, ptr]
raster.restype = None


def unit(v):
    return v / np.linalg.norm(v)


def view(novel, aa=1):
    if not novel:
        return np.r_[camP, camR[1], camR[0], -camR[2], f*aa, (center+.5)*aa-.5, .0422]
    eye = np.array([482., 72., 371.])
    z = unit(np.array([-40., 547., 153.]) - eye)
    x = unit(np.cross(z, Z))
    y = np.cross(z, x)
    return np.r_[eye, z, x, y, 643.*aa, 302*aa, 261*aa, 0.]


def textures():
    rng = np.random.default_rng(6)

    def noise(x, y):
        return cv2.resize(rng.standard_normal((y, x)), (512, 512), interpolation=cv2.INTER_CUBIC)

    wood = 1 + .041*noise(8, 4) + .021*noise(165, 6) + .045*noise(24, 2) + .016*noise(450, 100)
    wood -= np.maximum(noise(89, 3)-1.05, 0)*.13
    front = 1 + .023*noise(12, 3) + .018*noise(52, 12) + .013*noise(145, 51)
    logo = np.zeros((512, 512), np.uint8)
    cv2.putText(logo, 'Tea box', (119, 275), cv2.FONT_HERSHEY_COMPLEX, 1.95, 175, 1, cv2.LINE_AA)
    return np.array([wood, front, logo/255], np.float32)


tex = textures()


def layer(s, q, par, v, aa, mask=False):
    shape = (480*aa, 640*aa)
    out = np.zeros(shape if mask else (*shape, 4), np.uint8)
    raster(s.ctypes.data, q.ctypes.data, par.ctypes.data, v.ctypes.data,
           aa, mask, out.ctypes.data, tex.ctypes.data)
    return out


def draw(s, q, par, novel=False, mask=False, aa=2):
    if mask:
        return layer(s, q, par, view(novel), 1, mask=True)
    out = layer(s, q, par, view(novel, aa), aa)
    return cv2.resize(out, (640, 480), interpolation=cv2.INTER_AREA)


def project_to(v, p):
    d = p-v[:3]
    local = (d @ v[6:12].reshape(2, 3).T) / (d @ v[3:6])[..., None]
    return v[13:15] + v[12]*local*(1 + v[15]*(local*local).sum(axis=-1, keepdims=True))


def room(im, pose, x, y):
    # Retain unobstructed parts of the stationary room. Extend wall colors
    # across the regions occupied by the robot and cabinet in the input.
    wall = im.astype(np.float32)
    corners = np.array([[0,119,240], [35,8,224], [35,8,116]])
    xy = project(corners @ rotate(pose[2]).T + [*pose[:2], 0])
    boundary = int(np.clip(np.ceil(xy[0, 0])+3, 35, 305))
    limit = max(boundary, int(np.clip(xy[2, 0]+5, 35, 320)))
    fill = np.mean(wall[:, 320:355], axis=1, keepdims=True)
    fill = fill*np.clip(1.-.00027*(boundary-x[:, :limit]), .91, 1)[:, :, None]
    # The small pot and shelf can extend behind the far side of the box.
    if 155 < boundary < 245:
        edge = wall[:, boundary:boundary+1]
        feather = np.maximum(boundary-x[:, :boundary], 0)
        weight = np.maximum(np.exp(-((y[:, :boundary]-144)/32.)**4 - (feather/47.)**2),
                            np.exp(-(feather/10.)**2))
        fill[:, :boundary] += weight[:, :, None]*(edge-fill[:, :boundary])
    wall[:, :boundary] = fill[:, :boundary]
    low = int(np.clip(xy[2, 1], 22, 458))
    strip = slice(low-18, low+18)
    wall[strip, :limit] = wall[strip, limit:limit+3].mean(axis=1, keepdims=True)
    # Sample an unoccluded strip along the right edge for the far wall.
    ref = cv2.GaussianBlur(wall[:, 611:635], (0, 0), 4).mean(axis=1)
    wall[:, 407:411] = wall[:, 402:406]
    right = x[:, 411:]
    seam = np.exp(-((right-488)/1.35)**2)*np.clip(y[:, 411:]/100, 0, 1)
    level = (640-right)*.043 - 10*seam - 3*(right > 545)
    wall[:, 411:] = ref[:, None, :] + level[:, :, None]
    return wall


def side_room(v, x, y):
    # A distant, defocused floating shelf on the back wall.
    factor = np.clip(1.02-.19*(x/640)**2-.15*((y-230)/260)**2, .56, 1)
    factor *= np.where(x < 273, .95, 1.)
    wall = factor[:, :, None]*[214, 193, 181]
    slab = [[-585,1090,289], [-130,1090,289], [-130,1270,289], [-585,1270,289]]
    points = np.int32(project_to(v, np.array(slab)))
    shadow = np.zeros_like(x)
    cv2.fillConvexPoly(shadow, points+[10, 19], .26)
    wall *= 1-cv2.GaussianBlur(shadow, (0, 0), 8)[:, :, None]
    for a, b in [(0, 1), (1, 2)]:
        side = points[[a,b,b,a]] + np.int32([[0,0],[0,0],[0,9],[0,9]])
        cv2.fillConvexPoly(wall, side, (122, 111, 109) if a == 0 else (97, 86, 84))
    cv2.fillConvexPoly(wall, points, (175, 165, 161))
    for a in [0,1]:
        cv2.line(wall, points[3-a]+[0,7], points[3-a]+[0,-69], (87, 81, 77), 3)
        cv2.line(wall, points[a], points[3-a]+[0,-69], (71, 63, 60), 4)
    pot = np.int32(project_to(v, np.array([-240., 1170., 289.])))
    cv2.ellipse(wall, pot, (24, 4), 0, 0, 360, (98, 86, 84), -1)
    for i in range(-20, 21):
        c = round(33 + 28*np.exp(-((i+10)/4)**2) + .7*abs(i))
        cv2.line(wall, pot+[i, 0], pot+[i, -43], (c+16, c+2, c), 2)
    rng = np.random.default_rng(75)
    for a in rng.uniform(-1.3, 1.3, 24):
        tip = np.int32(pot + [np.sin(a)*26, -44-np.cos(a)*rng.uniform(9, 22)])
        cv2.line(wall, pot+[0,-42], tip, (60,72,59), 1)
        cv2.ellipse(wall, tip, (11,4), 58*a-90, 0, 360, (54,61+int(9*a),43), -1)
    return cv2.GaussianBlur(wall, (0, 0), 2.4)


class Stage:
    def __init__(self, im, pose, novel):
        self.novel = novel
        v = self.v = view(novel)
        y, x = np.mgrid[:480, :640].astype(np.float32)
        if novel:
            wall = side_room(v, x, y)
            edge = project_to(v, np.array([[-510.,110.,0], [-510.,1000.,0], [400.,1000.,0]]))
            line = np.interp(x, *edge.T)
            bright = .18+.82*np.exp(-((x-275)/258)**2-((y-230)/170)**2)
        else:
            wall = room(im, pose, x, y)
            line = np.maximum(318+.181*(x-285), 318-.05*(x-285))
            bright = .17+.83*np.exp(-((x-315)/204)**2-((y-304)/107)**2)
        self.floor = cv2.GaussianBlur(np.float32(np.clip(y-line+.5, 0, 1)), (5, 5), .65)[:, :, None]
        rng = np.random.default_rng(1)
        self.base = np.float32(wall*(1-self.floor))
        self.table = np.float32((bright**1.15)[:, :, None]*[121,104,93] + rng.normal(size=(480,640,1))*.52)
        self.table *= self.floor
        self.vignette = np.float32(1.-.096*((x-320)/320)**2-.05*((y-240)/240)**2)[:, :, None]
        self.noise = np.float32(rng.normal(size=(480,640,1))*.91)
        # Reflection seen from a virtual camera below the work surface
        self.mirror = v.copy()
        self.mirror[2:12:3] *= -1

    def frame(self, s, q, par):
        surface = draw(s, q, par, self.novel, False, 2)
        refl = layer(s, q, par, self.mirror, 1)
        refl = cv2.GaussianBlur(refl, (0, 0), 7, sigmaY=10).astype(np.float32)
        color = np.float32([.30,.23,.17])
        table = self.table*(1-.81/255*refl[:, :, 3:]) + refl[:, :, :3]*color*self.floor
        shade = np.zeros((480, 640), np.float32)
        feet = np.array([[a,b,0.] for a in [-110,0] for b in [-119,119]]) @ s[3:12].reshape(3,3) + s[:3]
        base = np.array([[a,b,0.] for a in [68.,178.] for b in [542.,624.]])
        for pts in (feet, base):
            xy = project_to(self.v, pts)
            cv2.fillConvexPoly(shade, cv2.convexHull(np.int32(xy)), 1.)
        soft = cv2.GaussianBlur(cv2.resize(shade, (160, 120)), (0, 0), 5.)
        shade = cv2.GaussianBlur(shade, (0, 0), 4)*.48 + cv2.resize(soft, (640, 480))*.52
        table *= 1-shade[:, :, None]
        bkg = self.base+table
        frame = surface[:, :, :3]*self.vignette + bkg*(1.-surface[:, :, 3:] * np.float32(1/255))
        frame = cv2.GaussianBlur(frame, (5,5), .53 if self.novel else .68)
        return (frame+self.noise).clip(0, 255).astype(np.uint8)
