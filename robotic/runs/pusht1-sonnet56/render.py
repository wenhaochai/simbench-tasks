"""Software renderer (painter's algorithm with supersampling), so no GPU or OpenGL is needed."""
import os
import numpy as np, cv2
from scene import CAM, DZ, GEOM, camera, project, footprint
from robot import cylinder

SS = 3
RED = (30, 28, 168)
LIGHT = np.array([.35, -.2, .9]); LIGHT /= np.linalg.norm(LIGHT)

def block_faces(pose):
    F = []; h = GEOM[4]; z0, z1 = -DZ, -DZ + h
    Lb, wb, ls, ws = GEOM[:4]; x, y, th = pose
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    W = lambda a, b, z: np.r_[R @ (a, b) + (x, y), z]
    outline = [(-Lb/2, -wb/2), (Lb/2, -wb/2), (Lb/2, wb/2), (ws/2, wb/2), (ws/2, wb/2+ls),
               (-ws/2, wb/2+ls), (-ws/2, wb/2), (-Lb/2, wb/2)]
    for i in range(8):
        a, b = np.array(outline[i]), np.array(outline[(i+1) % 8])
        e = b - a; nm = np.r_[R @ (e[1], -e[0]) / np.linalg.norm(e), 0]
        k = int(np.ceil(np.linalg.norm(e)/.02))
        for j in range(k):
            p, q = a + e*j/k, a + e*(j+1)/k
            F.append((np.array([W(*p, z0), W(*q, z0), W(*q, z1), W(*p, z1)]), RED, nm))
    top = np.array([W(a, b, z1) for a, b in outline])
    return F, (top, RED, np.array([0, 0, 1.]))

def shade(color, nm):
    k = 0.55 + 0.55*max(0., float(nm @ LIGHT))
    return tuple(float(min(255, c*k)) for c in color)

class View:
    def __init__(self, cam, size):
        self.cam, self.size = cam, size
        R, t, f, c = camera(cam, size)
        self.R, self.t, self.f, self.c = R, t, f, c
        self.eye = -R.T @ t

    def poly(self, img, P, color):
        """Fill a world polygon, clipped against the near plane."""
        q = P @ self.R.T + self.t
        if (q[:, 2] < .05).any():
            out = []
            for i in range(len(q)):
                a, b = q[i], q[(i+1) % len(q)]
                if a[2] >= .05: out.append(a)
                if (a[2] >= .05) != (b[2] >= .05): out.append(a + (b-a)*(.05 - a[2])/(b[2]-a[2]))
            if len(out) < 3: return
            q = np.array(out)
        uv = (self.f*q[:, :2]/q[:, 2:] + self.c)*SS - .5
        uv = np.clip(uv, -20000, 20000)
        cv2.fillPoly(img, [np.round(uv*16).astype(np.int32)], color, cv2.LINE_8, 4)

    def solids(self, img, faces):
        """Visible faces of (vertices, colour, normal) as (distance, vertices, shaded colour)."""
        items = []
        for P, col, nm in faces:
            m = P.mean(0)
            if nm @ (self.eye - m) <= 0: continue
            d = np.linalg.norm(m - self.eye)
            items.append((d, P, shade(col, nm)))
        return items

    def paint(self, img, faces, block=None):
        items = sorted(self.solids(img, faces), key=lambda i: -i[0])
        if block is None:
            for _, P, col in items: self.poly(img, P, col)
            return
        sides, top = block
        ztop = top[0][:, 2].max()
        # the camera is above the block: nothing higher than the block can be hidden by it
        low = [i for i in items if i[1][:, 2].max() <= ztop + .01]
        high = [i for i in items if i[1][:, 2].max() > ztop + .01]
        mid = np.linalg.norm(top[0].mean(0) - self.eye)
        bl = sorted(self.solids(img, sides), key=lambda i: -i[0])
        if self.eye[2] > ztop: bl.append((0, top[0], shade(top[1], top[2])))
        # low parts (the end of the stick) go before or after the block according to the side they are on
        before = [i for i in low if i[0] > mid]; after = [i for i in low if i[0] <= mid]
        for _, P, col in before + bl + after + high:
            self.poly(img, P, col)

def upscale(img):
    return cv2.resize(img, None, fx=SS, fy=SS, interpolation=cv2.INTER_CUBIC)

def downscale(img, size):
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)

def shadows(img, view, faces, pose):
    """Soft contact shadows on the table."""
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.uint8)
    for P, _, _ in faces[::2]:
        if P[:, 2].max() < .25:
            Q = P.copy(); Q[:, :2] -= Q[:, 2:]*LIGHT[:2]/LIGHT[2]*.5; Q[:, 2] = -DZ
            view.poly(m, Q, 255)
    for q in footprint(pose):
        view.poly(m, np.c_[q + [-.006, .004], np.full(4, -DZ)], 255)
    # only on the table
    t = np.zeros_like(m); view.poly(t, TABLE, 255)
    m = cv2.GaussianBlur(np.minimum(m, t), (0, 0), 4*SS).astype(np.float32)/255.
    return (img*(1 - .22*m[..., None])).astype(np.uint8)

def _table_corner(u, v):
    R, t, f, c = camera()
    o = -R.T @ t; d = R.T @ np.r_[(np.array((u, v)) - c)/f, 1]
    return o + d*(-DZ - o[2])/d[2]

# table corners and markings, measured in the recorded image (320x240 pixels)
TABLE = np.array([_table_corner(*p) for p in [(14, 72), (313, 71.5), (352, 230.5), (-28, 230.5)]])
GOAL = np.array([_table_corner(u/3, v/3) for u, v in
                 [(353, 380), (480, 326), (497, 352), (460, 372), (512, 452), (470, 468), (418, 390), (368, 408)]])
DOT = np.array([_table_corner(243.3 + 4.5*np.cos(a), 85.7 + 3*np.sin(a)) for a in np.linspace(0, 2*np.pi, 16)])

def clean_background(first, mask_T, robot_mask, plate):
    """Static scene without block and robot: the calibration plate, colour matched to the first frame."""
    hole = cv2.dilate(((mask_T > 127) | (robot_mask > 0)).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if plate is None: return cv2.inpaint(first, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    ratio = (first.astype(float) + 1)/(plate.astype(float) + 1)
    table = ~hole & (plate.min(2) > 110)
    gain = np.array([np.median(ratio[..., k][table if table.any() else ~hole]) for k in range(3)])
    return np.clip(plate*gain, 0, 255).astype(np.uint8)

def novel_camera():
    """A view from the front-side of the table, well away from the recorded camera."""
    eye = np.array([1.30, 0.85, 0.75]); target = np.array([0.45, -0.02, 0.05])
    f = target - eye; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    return np.r_[cv2.Rodrigues(R)[0].ravel(), -R @ eye, 620.], (640, 480)

def environment(view):
    w, h = view.size
    img = np.full((h*SS, w*SS, 3), (62, 66, 68), np.uint8)
    quad = lambda pts, col: view.poly(img, np.array(pts, float), col)
    zf = -.75
    for i in range(-8, 9):              # floor tiles
        for j in range(-8, 9):
            a, b = i*.4, j*.4
            quad([(a, b, zf), (a+.4, b, zf), (a+.4, b+.4, zf), (a, b+.4, zf)], (86, 88, 90) if (i+j) % 2 else (78, 80, 82))
    x = -.55                             # back wall
    quad([(x, -1.8, zf), (x, 1.8, zf), (x, 1.8, 1.3), (x, -1.8, 1.3)], (120, 134, 140))
    quad([(x+.001, -1.8, zf), (x+.001, 1.8, zf), (x+.001, 1.8, -.25), (x+.001, -1.8, -.25)], (70, 76, 80))
    for y in (-.85, -.6, .7):           # frame posts
        view.paint(img, cylinder((-.3, y, zf), (-.3, y, .9), .018, (25, 25, 25), n=8, seg=.2))
    view.paint(img, cylinder((0, 0, zf), (0, 0, -.01), .065, (45, 44, 44), seg=.2))
    lo, hi = TABLE[:, :2].min(0), TABLE[:, :2].max(0)
    x0, x1, y0, y1 = TABLE[:2, 0].mean(), TABLE[2:, 0].mean(), TABLE[[0, 3], 1].mean(), TABLE[[1, 2], 1].mean()
    for lx in (x0+.05, x1-.05):
        for ly in (y0+.05, y1-.05):
            view.paint(img, cylinder((lx, ly, zf), (lx, ly, -DZ-.04), .025, (30, 30, 30), n=10, seg=.2))
    z, zb = -DZ, -DZ - .045
    ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for i in range(4):
        a, b = np.array(ring[i]), np.array(ring[(i+1) % 4])
        n = np.r_[(a+b)/2 - (x0+x1, y0+y1) * np.array(.5), 0]
        if n @ (view.eye - np.r_[(a+b)/2, z]) > 0:
            quad([(*a, z), (*b, z), (*b, zb), (*a, zb)], (130, 130, 132))
    quad([(*p, z) for p in ring], (185, 181, 182))
    cv2.polylines(img, [np.round(project_to(view, GOAL)*SS).astype(np.int32)], True, (170, 135, 110), SS, cv2.LINE_AA)
    cv2.polylines(img, [np.round(project_to(view, DOT)*SS).astype(np.int32)], True, (150, 130, 125), SS, cv2.LINE_AA)
    return img

def project_to(view, X):
    q = X @ view.R.T + view.t
    return view.f*q[:, :2]/q[:, 2:] + view.c
