"""Software renderer (painter's algorithm) for camera.mp4 and novel.mp4."""
import numpy as np, cv2, imageio_ffmpeg
from core import *

SS = 2  # supersampling
LIGHT = np.array([0.5, 0.3, 0.8]); LIGHT /= np.linalg.norm(LIGHT)

def basis(a):
    a = a/np.linalg.norm(a); b = np.cross(a, [0, 0, 1.] if abs(a[2]) < .9 else [1., 0, 0]); b /= np.linalg.norm(b)
    return a, b, np.cross(a, b)

def capsule_faces(a, b, r, n=14):
    """convex faces of a capsule: list of (verts, normal)"""
    d = b - a; L = np.linalg.norm(d)
    ax, u, v = basis(d if L > 1e-6 else np.array([0, 0, 1.]))
    ang = np.linspace(0, 2*np.pi, n+1); ring = np.cos(ang)[:, None]*u + np.sin(ang)[:, None]*v
    lev = [(-np.pi/2, a), (-np.pi/3, a), (-np.pi/6, a), (0, a)] + [(0, a + d*k/4) for k in (1, 2, 3, 4)] + [(np.pi/6, b), (np.pi/3, b), (np.pi/2, b)]
    pts = [c + r*(np.cos(e)*ring + np.sin(e)*ax) for e, c in lev]
    nrm = [np.cos(e)*ring + np.sin(e)*ax for e, _ in lev]
    out = []
    for i in range(len(lev)-1):
        for j in range(n):
            V = np.array([pts[i][j], pts[i][j+1], pts[i+1][j+1], pts[i+1][j]])
            N = nrm[i][j] + nrm[i+1][j+1]
            out.append((V, N/np.linalg.norm(N)))
    return out

def box_faces(center, R, half):
    out = []
    for ax in range(3):
        for s in (-1, 1):
            u, v = [i for i in range(3) if i != ax]
            V = []
            for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3); p[ax] = s*half[ax]; p[u] = su*half[u]; p[v] = sv*half[v]; V.append(center + R @ p)
            out.append((np.array(V), R[:, ax]*s))
    return out

class View:
    def __init__(self, R, t, f, pos):
        self.R, self.t, self.f, self.pos = R, t, f, pos
    def uv(self, P):
        uv, z = project(P, self.R, self.t, self.f)
        return np.clip(uv, -3000, 3000), z
    def poly(self, img, V, color):
        uv, z = self.uv(V)
        if (z < 0.05).any(): return
        cv2.fillConvexPoly(img, np.round(uv*SS*4).astype(np.int32), [float(c) for c in color], 8, 2)
    def draw(self, img, faces):
        """faces: (verts, normal, bgr, bias)"""
        vis = []
        for V, N, col, bias in faces:
            c = V.mean(0); e = self.pos - c
            if N @ e <= 0: continue
            vis.append((np.linalg.norm(e) - bias, V, N, col))
        vis.sort(key=lambda a: -a[0])
        for _, V, N, col in vis:
            sh = 0.62 + 0.45*max(0, N @ LIGHT)
            self.poly(img, V, np.clip(np.array(col)*sh, 0, 255))

def recorded_view():
    return View(RC, TC, F, CPOS)

def look_at(pos, target, f):
    z = target - pos; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.stack([x, y, z])
    return View(R, -R @ pos, f, pos)

def on_table(u, v, z=0.0):
    d = np.array([(u-320)/F, (v-240)/F, 1]) @ RC
    return CPOS + d*(z - CPOS[2])/d[2]

TAPE = [[(283, 428), (381, 437), (379, 444), (277, 437)], [(289, 370), (298, 372), (287, 433), (278, 431)],
        [(364, 374), (372, 374), (381, 440), (371, 440)], [(180, 337), (189, 337), (134, 431), (121, 430)]]
TABLE = [(205, 275), (461, 283), (575, 515), (75, 505)]
WOOD = [(-60, 268), (204, 275), (75, 505), (-260, 520)]

def draw_tape(view, img):
    for q in TAPE:
        view.poly(img, np.array([on_table(u, v) for u, v in q]), (235, 140, 90))

def static_scene(view, img):
    view.poly(img, np.array([on_table(u, v, -0.004) for u, v in WOOD]), (115, 165, 200))
    view.poly(img, np.array([on_table(u, v, -0.002) for u, v in TABLE]), (222, 220, 218))
    draw_tape(view, img)

def scene_faces(rob, k, state, dims, p, label_sign, box_color):
    caps, pv = robot_shapes(rob['joints'][k], state, p)
    cols = dict(arm=(240, 240, 240), hand=(45, 42, 40), tip=(225, 235, 240), wrist=(200, 195, 190))
    faces = []
    for a, b, r, kind in caps:
        faces += [(V, N, cols[kind], 0) for V, N in capsule_faces(a, b, r, 16 if kind in ('arm', 'wrist') else 10)]
    # aluminium rings at the joints of the arm
    A = arm_fk(rob['joints'][k])
    for i, z0 in ((1, .04), (3, .045), (5, -.1), (7, -.055)):
        a = A[i][:3, 3] + A[i][:3, 2]*(z0-.008); b = A[i][:3, 3] + A[i][:3, 2]*(z0+.008)
        faces += [(V, N, (170, 170, 170), .012) for V, N in capsule_faces(a, b, .052, 16) if abs(N @ A[i][:3, 2]) < .5]
    faces += [(V, N, (38, 36, 34), 0) for V, N in box_faces(pv.mean(0), state[4], PALM_BOX[1])]
    pos, q = state[0], state[1]
    R = Rot.from_quat(np.r_[q[1:], q[0]]).as_matrix()
    half = np.array(dims)/2
    for V, N in box_faces(pos, R, half):
        # split into tiles so that the depth sorting against the fingers works
        g = np.linspace(0, 1, 6)
        P = lambda s, t: (V[0]*(1-s) + V[1]*s)*(1-t) + (V[3]*(1-s) + V[2]*s)*t
        for i in range(5):
            for j in range(5):
                faces.append((np.array([P(g[i], g[j]), P(g[i+1], g[j]), P(g[i+1], g[j+1]), P(g[i], g[j+1])]), N, box_color, 0))
    lab = np.array([[x*label_sign, y, half[2]+.0005] for x, y in ((half[0]-.038, -.030), (half[0]-.004, -.030), (half[0]-.004, .022), (half[0]-.038, .022))])
    faces.append((lab @ R.T + pos, R[:, 2], (245, 245, 245), .035))
    return faces

def background(first, rob, state0, dims, p):
    """first frame with the robot and the box painted out."""
    view = recorded_view()
    m = np.zeros((480*SS, 640*SS, 3), np.uint8)
    for V, N, col, bias in scene_faces(rob, 0, state0, dims, p, 1, (255, 255, 255)):
        view.poly(m, V, (255, 255, 255))
    for V, N in capsule_faces(np.array([0, 0, 0.]), np.array([0, 0, .12]), .06):
        view.poly(m, V, (255, 255, 255))
    m = cv2.resize(m[..., 0], (640, 480), interpolation=cv2.INTER_AREA)
    m = cv2.dilate((m > 20).astype(np.uint8)*255, np.ones((13, 13), np.uint8))
    bg = cv2.inpaint(first, m, 5, cv2.INPAINT_TELEA)
    big = cv2.resize(bg, (640*SS, 480*SS))
    tape = big.copy(); draw_tape(view, tape)
    mm = cv2.resize(m, (640*SS, 480*SS)) > 127
    big[mm] = tape[mm]
    return big

def pedestal():
    return [(V, N, (185, 182, 180), 0) for V, N in capsule_faces(np.array([0, 0, .0]), np.array([0, 0, .12]), .045, 18)]

def write_video(path, frames):
    w = imageio_ffmpeg.write_frames(path, (640, 480), fps=10, macro_block_size=8, quality=7)
    w.send(None)
    for f in frames:
        w.send(np.ascontiguousarray(f[..., ::-1]))
    w.close()

def render_all(out, first, rob, states, dims, p):
    # which end of the box carries the label (brighter in the first frame)
    pos, q = states[0][0], states[0][1]
    R = Rot.from_quat(np.r_[q[1:], q[0]]).as_matrix()
    def bright(s):
        uv, _ = project(np.array([[s*(dims[0]/2-.021), -.004, dims[2]/2]]) @ R.T + pos)
        u, v = np.clip(uv[0].astype(int), 5, [634, 474])
        return np.percentile(cv2.cvtColor(first[v-5:v+6, u-5:u+6], cv2.COLOR_BGR2GRAY), 80)
    sign = 1 if bright(1) >= bright(-1) else -1
    uv, _ = project(np.array([[-sign*.03, 0, dims[2]/2]]) @ R.T + pos)
    u, v = np.clip(uv[0].astype(int), 5, [634, 474])
    col = np.median(first[v-4:v+5, u-4:u+5].reshape(-1, 3), 0)/(0.62 + 0.45*LIGHT[2])
    bg = background(first, rob, states[0], dims, p)
    cam = recorded_view()
    nov = look_at(np.array([1.25, -1.15, 1.0]), np.array([0.3, 0.02, 0.24]), 600)
    base = np.zeros((480*SS, 640*SS, 3), np.uint8); base[:] = (40, 32, 28)
    static_scene(nov, base)
    def frames(view, back):
        for k, s in enumerate(states):
            img = back.copy()
            view.draw(img, scene_faces(rob, k, s, dims, p, sign, col) + pedestal())
            yield cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
    write_video(os.path.join(out, 'camera.mp4'), frames(cam, bg))
    write_video(os.path.join(out, 'novel.mp4'), frames(nov, base))
