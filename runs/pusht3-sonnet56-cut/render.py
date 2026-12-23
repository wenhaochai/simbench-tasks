"""Painter's-algorithm renderer: the recorded camera (over a clean background plate) and a novel view."""
import os
import numpy as np, cv2
import imageio_ffmpeg
from geom import Camera, t_polys, place

LIGHT = np.array([0.45, -0.25, 0.86]); LIGHT = LIGHT/np.linalg.norm(LIGHT)
SILVER, GREY, DARK, BLACK, BLUE, RED, STICK = (168,168,170), (112,108,105), (62,62,64), (26,26,28), (120,172,196), (178,32,36), (46,48,56)
BASE_Z = -0.015

# ---------------------------------------------------------------- primitives: (polygon (n,3), normal, rgb)
def cylinder(p0, p1, r, col, piece=0.025, n=18):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    a = p1 - p0; L = np.linalg.norm(a)
    if L < 1e-6: return []
    a /= L
    u = np.cross(a, [0, 0, 1] if abs(a[2]) < .9 else [1, 0, 0]); u /= np.linalg.norm(u); v = np.cross(a, u)
    ang = np.linspace(0, 2*np.pi, n+1)
    rim = np.outer(np.cos(ang), u) + np.outer(np.sin(ang), v)
    k = max(1, int(np.ceil(L/piece))); F = []
    for i in range(k):
        q0, q1 = p0 + a*L*i/k, p0 + a*L*(i+1)/k
        for j in range(n):
            nm = rim[j] + rim[j+1]; nm /= np.linalg.norm(nm)
            F.append((np.array([q0+r*rim[j], q0+r*rim[j+1], q1+r*rim[j+1], q1+r*rim[j]]), nm, col))
    F.append((p0 + r*rim[:-1], -a, col)); F.append((p1 + r*rim[:-1], a, col))
    return F

def block_faces(dim, pose, table_z, col=RED, cell=0.015):
    H = dim[4]; F = []
    bar, stem = t_polys(dim)
    for poly in (bar, stem):
        (x0, y0), (x1, y1) = poly[0], poly[2]
        xs = np.linspace(x0, x1, int(np.ceil((x1-x0)/cell))+1); ys = np.linspace(y0, y1, int(np.ceil((y1-y0)/cell))+1)
        for i in range(len(xs)-1):
            for j in range(len(ys)-1):
                q = place(np.array([[xs[i],ys[j]],[xs[i+1],ys[j]],[xs[i+1],ys[j+1]],[xs[i],ys[j+1]]]), pose)
                F.append((np.c_[q, np.full(4, table_z+H)], np.array([0,0,1.]), col))
    O = [bar[0], stem[3], stem[0], stem[1], stem[2], bar[1], bar[2], bar[3]]
    for i in range(8):
        a, b = O[i], O[(i+1) % 8]
        k = max(1, int(np.ceil(np.linalg.norm(b-a)/cell)))
        e = place(np.array([a, b]), pose); d = e[1]-e[0]; nm = np.array([d[1], -d[0], 0]); nm /= np.linalg.norm(nm)
        for j in range(k):
            p, q = e[0] + d*j/k, e[0] + d*(j+1)/k
            F.append((np.array([[*p, table_z], [*q, table_z], [*q, table_z+H], [*p, table_z+H]]), nm, col))
    return F

# ---------------------------------------------------------------- robot (UR5-like, pose from the stick position)
def robot_faces(tip):
    """Arm pose from the stick position: tool vertical, analytic inverse kinematics of a UR5."""
    tx, ty = float(tip[0]), float(tip[1])
    d4, a2, a3 = 0.109, 0.425, 0.392
    z = np.array([0, 0, 1.])
    T = np.array([tx, ty, 0.])
    # wrist housings: heading and height matched to the recorded camera
    k = -0.16*np.arctan2(ty, tx)
    w = np.array([np.cos(k), np.sin(k), 0]); m = np.array([-w[1], w[0], 0])
    W2 = T + 0.335*z; W1 = W2 - 0.095*w
    S = np.array([0, 0, BASE_Z + 0.089])
    Ef = W1 + d4*m                                          # wrist-1 end of the forearm
    rho = max(np.hypot(Ef[0], Ef[1]), d4 + 0.05)
    th = np.arctan2(Ef[1], Ef[0]) - np.arcsin(d4/rho)
    u = np.array([np.cos(th), np.sin(th), 0]); n = np.array([-u[1], u[0], 0])
    r = np.dot(Ef, u); h = Ef[2] - S[2]
    D = np.clip(np.hypot(r, h), 0.08, a2 + a3 - 1e-3)
    q1 = np.arctan2(h, r) + np.arccos(np.clip((a2**2 + D**2 - a3**2)/(2*a2*D), -1, 1))
    E = S + a2*(np.cos(q1)*u + np.sin(q1)*z)                 # elbow (elbow-up)
    F = []
    F += cylinder(T, T + 0.128*z, 0.0125, STICK)
    F += cylinder(T + .128*z, T + .150*z, 0.046, BLACK)
    F += cylinder(T + .150*z, T + .166*z, 0.043, SILVER)
    F += cylinder(T + .166*z, W2 + .030*z, 0.042, GREY)
    F += cylinder(W2 - .060*w, W2 + .044*w, 0.047, GREY)
    F += cylinder(W2 + .044*w, W2 + .060*w, 0.046, BLUE)
    F += cylinder(W1, W2 - .060*w, 0.040, GREY)
    F += cylinder(W1 - .042*m, W1 + .140*m, 0.045, GREY)
    F += cylinder(W1 + .140*m, W1 + .156*m, 0.044, BLUE)
    Eq = E + d4*n
    F += cylinder(Eq + (Ef-Eq)*0.82, Ef, 0.040, SILVER)
    F += cylinder(Eq + (Ef-Eq)*0.75, Eq + (Ef-Eq)*0.82, 0.043, BLACK)
    F += cylinder(Eq, Eq + (Ef-Eq)*0.75, 0.037, SILVER)
    F += cylinder(E - .06*n, E + .15*n, 0.055, GREY) + cylinder(E - .076*n, E - .06*n, 0.053, BLUE)
    F += cylinder(S, E, 0.052, SILVER, 0.04)
    F += cylinder(np.array([0,0,BASE_Z]), S + .05*z, 0.062, GREY)
    F += cylinder(S - .07*n, S + .08*n, 0.06, GREY) + cylinder(S + .08*n, S + .098*n, 0.058, BLUE)
    # cable along the wrist
    P = np.array([T + .150*z + .04*m, T + .15*z + .15*m, W1 + .10*z + .17*m, W1 + .04*z + .07*m])
    s = np.linspace(0, 1, 16)[:, None]
    C = (1-s)**3*P[0] + 3*(1-s)**2*s*P[1] + 3*(1-s)*s**2*P[2] + s**3*P[3]
    for i in range(len(C)-1): F += cylinder(C[i], C[i+1], 0.005, BLACK, 0.05, 6)
    return F

def draw(img, cam, faces, ss):
    """Draw faces back to front (with back-face culling) onto a supersampled image."""
    pos = cam.pos; vis = []
    for poly, nm, col in faces:
        c = poly.mean(0); view = pos - c
        if np.dot(nm, view) <= 0: continue
        Xc = cam.cam(poly)
        if Xc[:, 2].min() < 0.05: continue
        lam = max(0.0, float(np.dot(nm, LIGHT)))
        hv = view/np.linalg.norm(view) + LIGHT; spec = max(0.0, float(np.dot(nm, hv/np.linalg.norm(hv))))**20
        shade = 0.50 + 0.52*lam
        rgb = [min(255, v*shade + (70*spec if col in (SILVER, BLUE, GREY) else 8*spec)) for v in col]
        vis.append((float(np.linalg.norm(Xc.mean(0))), (cam.project_cam(Xc)+0.5)*ss - 0.5, rgb))
    for _, uv, rgb in sorted(vis, key=lambda v: -v[0]):
        cv2.fillConvexPoly(img, np.round(uv*16).astype(np.int32), rgb, cv2.LINE_8, 4)

def shadow(img, cam, faces, table_z, ss, strength):
    m = np.zeros(img.shape[:2], np.uint8)
    for poly, nm, _ in faces:
        if nm[2] < 0.2 or poly[:, 2].mean() > 0.6: continue
        h = (poly[:, 2] - table_z)[:, None]
        g = poly - h*LIGHT/LIGHT[2]
        if cam.cam(g)[:, 2].min() < 0.05: continue
        cv2.fillConvexPoly(m, np.round(((cam.project(g)+0.5)*ss-0.5)*16).astype(np.int32), 255, 8, 4)
    m = cv2.GaussianBlur(m, (0, 0), 5*ss).astype(np.float32)/255
    img[:] = (img*(1 - strength*m[..., None])).astype(np.uint8)

def writer(path, size):
    w = imageio_ffmpeg.write_frames(path, size, fps=10, codec='libx264', macro_block_size=8,
                                    output_params=['-crf', '18', '-threads', '1'])
    w.send(None)
    return w

# ---------------------------------------------------------------- static scene of the novel view
def table_extent(cam, table_z):
    c = cam.ray_plane(np.array([[15, 71.8], [308, 71.8], [-22, 230], [341, 228.]]), table_z)
    return (float(c[:2, 0].mean()), float(c[2:, 0].mean()), float(c[[0, 2], 1].mean()), float(c[[1, 3], 1].mean()))

def novel_background(cam0, plate, nv, table_z, size, ss):
    x0, x1, y0, y1 = table_extent(cam0, table_z)
    W, H = size[0]*ss, size[1]*ss
    img = np.full((H, W, 3), (62, 60, 58), np.uint8)
    def quad(pts, col, tone_normal=None):
        Xc = nv.cam(np.array(pts, float))
        # clip against the near plane
        out = []
        for i in range(len(Xc)):
            a, b = Xc[i], Xc[(i+1) % len(Xc)]
            if a[2] > 0.05: out.append(a)
            if (a[2] > 0.05) != (b[2] > 0.05): out.append(a + (b-a)*(0.05-a[2])/(b[2]-a[2]))
        if len(out) < 3: return
        uv = (nv.project_cam(np.array(out))+0.5)*ss-0.5
        cv2.fillConvexPoly(img, np.round(uv*16).astype(np.int32), col, 8, 4)
    zf = table_z - 0.75
    quad([[-1.6,-2,zf],[2,-2,zf],[2,2,zf],[-1.6,2,zf]], (84, 80, 76))                  # floor
    quad([[-0.45,-1.6,zf],[-0.45,1.6,zf],[-0.45,1.6,1.0],[-0.45,-1.6,1.0]], (158, 156, 148))   # back wall
    quad([[-0.449,-1.6,-.12],[-0.449,1.6,-.12],[-0.449,1.6,-.05],[-0.449,-1.6,-.05]], (60, 58, 54))
    for y in (-0.62, -0.40):                                                           # wall sockets
        quad([[-0.448,y,.14],[-0.448,y+.09,.14],[-0.448,y+.09,.21],[-0.448,y,.21]], (90, 84, 74))
    for y in (-0.95, -0.85, 0.85, 0.95):                                               # black frame posts
        quad([[-0.3,y,zf],[-0.3,y+.025,zf],[-0.3,y+.025,.8],[-0.3,y,.8]], (22, 22, 24))
    # table: legs, edges and the top, textured with the plate (which carries the drawn T target)
    for x in (x0+.05, x1-.09):
        for y in (y0+.05, y1-.09):
            for f in ([[x,y],[x+.04,y]], [[x+.04,y],[x+.04,y+.04]], [[x+.04,y+.04],[x,y+.04]], [[x,y+.04],[x,y]]):
                quad([[*f[0],zf],[*f[1],zf],[*f[1],table_z-.04],[*f[0],table_z-.04]], (40, 40, 42))
    C = [[x0,y0],[x1,y0],[x1,y1],[x0,y1]]
    for i in range(4):
        a, b = C[i], C[(i+1)%4]
        na = np.array([b[1]-a[1], a[0]-b[0], 0]); 
        if np.dot(na, nv.pos - np.array([*a, table_z])) > 0:
            quad([[*a,table_z],[*b,table_z],[*b,table_z-.045],[*a,table_z-.045]], (128, 128, 132))
    top = np.array([[*c, table_z] for c in C])
    n = 400
    gx, gy = x0 + (x1-x0)*np.arange(n)/(n-1), y0 + (y1-y0)*np.arange(2*n)/(2*n-1)
    src = cam0.project(np.stack(np.broadcast_arrays(gx[None,:], gy[:,None], table_z), -1)).astype(np.float32)
    tex = cv2.remap(plate, src[..., 0], src[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    A = np.array([[(x1-x0)/(n-1), 0, x0], [0, (y1-y0)/(2*n-1), y0], [0, 0, 1]])          # texel -> table (x, y)
    P = np.array([[nv.f, 0, nv.cx], [0, nv.f, nv.cy], [0, 0, 1]]) @ np.c_[nv.R[:, :2], nv.R[:, 2]*table_z + nv.t]
    S = np.array([[ss, 0, (ss-1)/2], [0, ss, (ss-1)/2], [0, 0, 1]])
    warped = cv2.warpPerspective(tex, S @ P @ A, (W, H))
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, np.round(((nv.project(top)+0.5)*ss-0.5)*16).astype(np.int32), 255, 8, 4)
    img[m > 0] = warped[m > 0]
    return img

def look_at(pos, target, f, cx, cy):
    z = np.array(target, float) - pos; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.array([x, y, z])
    from scipy.spatial.transform import Rotation
    return Camera(Rotation.from_matrix(R).as_rotvec(), -R @ pos, f, cx, cy)

def render(out, cam, dim, table_z, tip, poses, first_rgb):
    here = os.path.dirname(os.path.abspath(__file__))
    plate = cv2.imread(os.path.join(here, 'plate.png'))[..., ::-1].copy()
    # match the plate's exposure to this video using the lower, rarely occluded, part of the table
    gain = np.median(first_rgb[180:220, 20:120].reshape(-1, 3), 0) / np.maximum(np.median(plate[180:220, 20:120].reshape(-1, 3), 0), 1)
    plate = np.clip(plate*np.clip(gain, .85, 1.15), 0, 255).astype(np.uint8)
    ss = 3
    bg = cv2.resize(plate, (320*ss, 240*ss), interpolation=cv2.INTER_CUBIC)
    nsize = (640, 480)
    nv = look_at(np.array([1.05, 0.98, 0.72]), [0.33, -0.02, 0.05], 560, 320, 240)
    nbg = novel_background(cam, plate, nv, table_z, nsize, 2)
    pedestal = cylinder([0,0,table_z-.75], [0,0,BASE_Z-.02], .045, DARK, .1) + cylinder([0,0,BASE_Z-.02], [0,0,BASE_Z], .075, SILVER)
    w1, w2 = writer(os.path.join(out, 'camera.mp4'), (320, 240)), writer(os.path.join(out, 'novel.mp4'), nsize)
    for p, q in zip(tip, poses):
        rob, blk = robot_faces(p), block_faces(dim, q, table_z)
        a = bg.copy()
        shadow(a, cam, blk + rob, table_z, ss, 0.10)
        draw(a, cam, blk + rob, ss)
        w1.send(np.ascontiguousarray(cv2.resize(a, (320, 240), interpolation=cv2.INTER_AREA)))
        b = nbg.copy()
        shadow(b, nv, blk + rob, table_z, 2, 0.16)
        # pedestal stands behind the table: only its part above the table top is visible
        draw(b, nv, pedestal[-18*2:], 2)
        draw(b, nv, blk + rob, 2)
        w2.send(np.ascontiguousarray(cv2.resize(b, nsize, interpolation=cv2.INTER_AREA)))
    w1.close(); w2.close()
