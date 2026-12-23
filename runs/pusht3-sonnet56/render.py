"""Software renderer (flat shaded faces, painter's order) for the recorded view and a novel view.
The arm is a stand-in: only the stick position is recorded, the joints are solved here for the picture."""
import os
import numpy as np, cv2, imageio_ffmpeg
from scene import Camera, G, outline, place

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE_Z = G[5]
LIGHT = np.array([0.35, -0.2, 0.9]); LIGHT /= np.linalg.norm(LIGHT)
BLUE, DARK, GREY, SILVER, STICK, RED = (125, 168, 190), (38, 38, 42), (95, 95, 98), (170, 170, 176), (32, 36, 46), (165, 32, 28)
GOAL = (0.485, -0.137, 2.11)         # the outline drawn on the table
SS = 3


def shade(col, n):
    return tuple(int(min(255, v * (0.55 + 0.55 * max(0.0, float(n @ LIGHT))))) for v in col)


def prism(faces, q, z0, z1, col):
    """vertical prism over polygon q (any winding); only faces turned to the camera survive later"""
    if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) < 0:
        q = q[::-1]
    for i in range(len(q)):
        a, b = q[i], q[(i + 1) % len(q)]
        n = np.array([b[1] - a[1], a[0] - b[0], 0.0]); n /= np.linalg.norm(n)
        faces.append((np.array([[*a, z0], [*b, z0], [*b, z1], [*a, z1]]), n, col, 0.0))
    faces.append((np.c_[q, np.full(len(q), z1)], np.array([0, 0, 1.0]), col, -0.002))


def cylinder(faces, p0, p1, r, col, sides=14, pieces=1):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    ln = np.linalg.norm(d)
    if ln < 1e-6:
        return
    d = d / ln
    u = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0]); u /= np.linalg.norm(u)
    v = np.cross(d, u)
    ang = np.linspace(0, 2 * np.pi, sides + 1)
    ring = [np.cos(a) * u + np.sin(a) * v for a in ang]
    for k in range(pieces):
        a0, a1 = p0 + d * ln * k / pieces, p0 + d * ln * (k + 1) / pieces
        for i in range(sides):
            n = ring[i] + ring[i + 1]; n /= np.linalg.norm(n)
            faces.append((np.array([a0 + r * ring[i], a0 + r * ring[i + 1], a1 + r * ring[i + 1], a1 + r * ring[i]]), n, col, 0.0))
    faces.append((np.array([p1 + r * x for x in ring[:-1]]), d, col, -0.001))
    faces.append((np.array([p0 + r * x for x in ring[:-1]]), -d, col, -0.001))


def draw(img, cam, faces):
    out = []
    for X, n, col, bias in faces:
        ctr = X.mean(0)
        if n @ (cam.pos - ctr) <= 0:
            continue
        Y = cam.view(X)
        if Y[:, 2].min() < 0.05:
            continue
        out.append((np.linalg.norm(cam.pos - ctr) + bias, X, shade(col, n)))
    for _, X, col in sorted(out, key=lambda f: -f[0]):
        uv = cam.project(X) * SS + (SS - 1) / 2
        cv2.fillPoly(img, [(np.clip(uv, -4000, 4000) * 16).astype(np.int32)], col, cv2.LINE_AA, 4)


def arm(faces, tip):
    """UR-like arm: shoulder on the column behind the table, two links, wrist above the stick"""
    x, y = tip
    stick_top = np.array([x, y, 0.145])
    cylinder(faces, [x, y, 0.0], stick_top, 0.0125, STICK, pieces=4)
    cylinder(faces, stick_top, stick_top + [0, 0, 0.022], 0.047, DARK)
    cylinder(faces, [x, y, 0.167], [x, y, 0.215], 0.043, GREY)
    cylinder(faces, [x, y, 0.215], [x, y, 0.285], 0.045, BLUE)
    shoulder = np.array([0.08, 0.0, 0.40])
    back = shoulder[:2] - [x, y]
    back = back / (np.linalg.norm(back) + 1e-9)
    w1 = np.array([x, y, 0.262])
    w2 = w1 + np.r_[back * 0.11, 0.0]
    cylinder(faces, w1, w2, 0.040, GREY, pieces=2)
    w3 = w2 + [0, 0, 0.085]
    cylinder(faces, w2 - [0, 0, 0.03], w3 + [0, 0, 0.035], 0.044, BLUE, pieces=2)
    # two-link inverse kinematics, elbow up
    d = w3 - shoulder
    r = np.linalg.norm(d)
    L1 = L2 = max(0.43, r / 2 + 1e-3)
    u = d / (r + 1e-9)
    up = np.array([0, 0, 1.0]) - u[2] * u; up /= np.linalg.norm(up) + 1e-9
    elbow = shoulder + d / 2 + up * np.sqrt(max(L1**2 - (r / 2)**2, 0))
    cylinder(faces, shoulder, elbow, 0.052, SILVER, pieces=6)
    cylinder(faces, elbow, w3, 0.040, SILVER, pieces=6)
    for p, rad in ((shoulder, 0.065), (elbow, 0.058)):
        side = np.cross(u, up); side /= np.linalg.norm(side) + 1e-9
        cylinder(faces, p - side * 0.055, p + side * 0.055, rad, GREY)
        cylinder(faces, p + side * 0.056, p + side * 0.075, rad * 0.92, BLUE)


def block(faces, pose):
    prism(faces, place(outline(), pose), TABLE_Z, TABLE_Z + G[4], RED)


def table_quad():
    """table top, from its corners in the recorded image"""
    return Camera.recorded().on_plane(np.array([[15, 72], [305, 72], [324, 228], [-4, 228]], float), TABLE_Z)


def novel_background(cam):
    img = np.zeros((960, 1280, 3), np.uint8)
    img[:] = (70, 70, 66)
    faces = []
    floor = -0.75
    q = np.array([[-0.45, -1.4], [1.7, -1.4], [1.7, 1.4], [-0.45, 1.4]])
    faces.append((np.c_[q, np.full(4, floor)], np.array([0, 0, 1.0]), (105, 100, 92), 100))
    wall = np.array([[-0.3, -1.4, floor], [-0.3, 1.4, floor], [-0.3, 1.4, 0.75], [-0.3, -1.4, 0.75]])
    faces.append((wall, np.array([1.0, 0, 0]), (170, 170, 158), 90))
    draw(img, cam, faces)
    post = []                                     # the robot's column, below the table top (behind the table)
    cylinder(post, [0.08, 0, floor], [0.08, 0, TABLE_Z], 0.042, (55, 55, 55), pieces=4)
    draw(img, cam, post)
    t = table_quad()
    for p in t:                                   # legs
        leg = []
        prism(leg, p + np.array([[-.02, -.02], [.02, -.02], [.02, .02], [-.02, .02]]) , floor, TABLE_Z - 0.03, (45, 45, 48))
        draw(img, cam, leg)
    slab = []
    prism(slab, t, TABLE_Z - 0.035, TABLE_Z - 0.0005, (190, 188, 192))
    draw(img, cam, slab)
    goal = np.c_[place(outline(), GOAL), np.full(8, TABLE_Z)]
    cv2.polylines(img, [(cam.project(goal) * SS * 16).astype(np.int32)], True, (110, 130, 175), 2, cv2.LINE_AA, 4)
    return img


def writer(path, size):
    w = imageio_ffmpeg.write_frames(path, size, fps=10, codec='libx264', quality=7, macro_block_size=8,
                                    output_params=['-threads', '1'])
    w.send(None)
    return w


def render_videos(out, poses, t, tip, first, mask):
    cam = Camera.recorded()
    plate = cv2.imread(os.path.join(HERE, 'plate.png'))[..., ::-1]
    bg = cv2.resize(plate, (320 * SS, 240 * SS), interpolation=cv2.INTER_LINEAR)
    # novel view: from the side and above, twice the resolution
    nv = Camera.look_at([1.30, 0.98, 0.85], [0.40, -0.02, 0.10], 560)
    nvs = Camera(nv.R, nv.t, 560 * 2 / SS, (np.array([320.0, 240.0]) + 0.5) * 2 / SS - 0.5)   # canvas 1280x960
    nvbg = novel_background(nvs)
    column = []
    cylinder(column, [0.08, 0, TABLE_Z], [0.08, 0, 0.36], 0.042, (55, 55, 55), pieces=5)
    a, b = writer(os.path.join(out, 'camera.mp4'), (320, 240)), writer(os.path.join(out, 'novel.mp4'), (640, 480))
    for pose, p in zip(poses, tip):
        img = bg.copy()
        f = []
        block(f, pose)
        draw(img, cam, f)
        f = []
        arm(f, p)
        draw(img, cam, f)                        # the arm is always above or in front of the block here
        a.send(np.ascontiguousarray(cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)))
        img = nvbg.copy()
        f = list(column)
        block(f, pose)
        arm(f, p)
        draw(img, nvs, f)
        b.send(np.ascontiguousarray(cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)))
    a.close(); b.close()

