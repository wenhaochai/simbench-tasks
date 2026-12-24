"""camera.mp4 (recorded viewpoint) and novel.mp4 (another viewpoint) from the simulated poses."""
import os
import numpy as np, cv2, imageio_ffmpeg
from scipy.spatial.transform import Rotation as R
import scene as S, render

RED, DRED, BLUE, MOTOR = (10, 10, 215), (8, 8, 180), (135, 52, 8), (14, 14, 16)
LIGHT = np.array([-.3, -.4, .87]); LIGHT /= np.linalg.norm(LIGHT)

def beam(p0, p1, half_x, w0, w1, x_off=0.0, side=0.0):
    """box from p0 to p1 in a link frame; thickness along local x, width perpendicular to the beam."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0; d /= np.linalg.norm(d)
    e = np.cross([1, 0, 0], d); e /= np.linalg.norm(e)
    return np.array([p + e * (s * w / 2 + side) + [t * half_x + x_off, 0, 0]
                     for p, w in ((p0, w0), (p1, w1)) for s in (-1, 1) for t in (-1, 1)])

def build_parts():
    P = render.Part
    links = [[], [], [], [], []]
    base = [P(S.box(-.045, .045, -.09, .01, 0, .05), BLUE)]
    links[0] = [P(S.box(-.028, .028, -.01, .045, -.022, .05), RED), P(beam((0, 0, 0), (0, .1025, .0306), .018, .035, .035), BLUE)]
    for k, end in ((1, (0, .11257, .028)), (2, (0, .0052, .1349))):
        links[k] = [P(beam((0, 0, 0), end, .020, .028, .028), RED), P(beam((0, 0, 0), end, .016, .010, .010, side=.017), BLUE),
                    P(S.box(-.023, .023, -.018, .018, -.018, .018), RED), P(S.box(-.025, .025, -.007, .007, -.007, .007), BLUE)]
    links[3] = [P(S.box(-.022, .022, -.018, .018, -.018, .018), RED), P(beam((0, -.008, 0), (0, -.058, 0), .019, .033, .037), RED),
                P(beam((0, -.014, 0), (0, -.050, 0), .0215, .024, .027), MOTOR), P(beam((0, -.005, 0), (0, -.052, 0), .016, .012, .012, side=-.022), BLUE)]
    grip = [P(S.box(-.022, .030, -.030, -.004, -.015, .011), BLUE), P(S.box(-.024, .004, -.040, -.008, -.017, .013), MOTOR)]
    sec = S.FIXED_SEC
    mid = [(y, lo + .45 * (hi - lo)) for y, lo, hi in sec]
    grip += [P(v, BLUE) for v in S.prism([(y, lo, m) for (y, lo, _), (_, m) in zip(sec, mid)], S.FIXED_HALF)]
    grip += [P(v, DRED) for v in S.prism([(y, m, hi) for (y, _, hi), (_, m) in zip(sec, mid)], S.FIXED_HALF)]
    moving = [P(v, RED) for v in S.moving_parts()]
    moving += [P(v, BLUE) for v in S.prism([(y, hi - .002, hi + .0006) for y, _, hi in S.MOVING_SEC[-3:]], S.MOVING_HALF[-3:])]
    return base, links, grip, moving

def bodies(parts, joints, sim, k):
    base, links, grip, moving = parts
    out = [(q, np.eye(4)) for q in base]
    frames = S.fk(joints[k])
    G = sim['grip'][k]
    shift = G[:3, 3] - frames[4][:3, 3]
    for q_list, M in zip(links[:4], frames[:4]):
        M = M.copy(); M[:3, 3] += shift
        out += [(q, M) for q in q_list]
    c, s = np.cos(sim['jaw'][k]), np.sin(sim['jaw'][k])
    Mm = G @ S.mat([[c, -s, 0], [s, c, 0], [0, 0, 1]], [S.PIVOT[0], S.PIVOT[1], 0])
    return out + [(q, G) for q in grip] + [(q, Mm) for q in moving]

def background(img, cube_mask, black_mask, first_bodies):
    """the empty scene, made from the first frame: cubes and robot removed and filled in."""
    _, tag, col = render.cast(first_bodies)
    robot = (col.sum(-1) > 0).astype(np.uint8)
    b, g, r = [img[..., i].astype(float) for i in range(3)]
    colored = (((r > 2.0 * g + 15) & (r > 40)) | ((b > 1.6 * r + 15) & (b > 40))).astype(np.uint8)
    m = cv2.dilate(colored, np.ones((13, 13), np.uint8))
    near = cv2.dilate(robot | colored, np.ones((31, 31), np.uint8))
    dark = ((img.max(2) < 60) & (near > 0)).astype(np.uint8)
    wire = (cv2.morphologyEx(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8)) > 12) & (near > 0)
    m |= cv2.dilate(dark | wire.astype(np.uint8) | robot, np.ones((11, 11), np.uint8))
    # the robot reaches in from the left edge over wall and table, which vary mostly from top to bottom:
    # continue each row to the left from its first free pixels
    out = img.copy()
    rng = np.random.default_rng(0)
    for y in range(S.H):
        xs = np.nonzero(m[y])[0]
        if not len(xs): continue
        end = xs.max() + 1
        free = img[y, end + 2:end + 26].astype(float)
        fill = np.median(free, axis=0) if len(free) else np.median(img[y], axis=0)
        sel = xs
        out[y, sel] = np.clip(fill + rng.normal(0, 1.0, (len(sel), 1)), 0, 255)
    soft = cv2.GaussianBlur(out, (1, 5), 0)
    out[m > 0] = soft[m > 0]
    cubes = np.zeros_like(m)
    reddish = (r > 1.17 * g + 3)
    for extra in (cube_mask, black_mask):
        if extra is None: continue
        ys = np.nonzero(extra)[0]
        core = cv2.dilate(extra.astype(np.uint8), np.ones((9, 9), np.uint8))
        cubes |= core
        for dy in range(0, int(ys.max() - ys.min()) + 1, 4):    # also its reflection in the glossy table
            cubes |= (np.roll(core, dy, axis=0) > 0) & (reddish if extra is cube_mask else img.max(2) < 135)
    out = cv2.inpaint(out, cubes, 7, cv2.INPAINT_TELEA)
    # keep the printed dots of the table that the filling would wipe out
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dots = (cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8)) > 14).astype(np.uint8)
    dots[:340] = 0
    for extra in (cube_mask, black_mask, robot > 0, colored > 0):
        if extra is not None: dots[cv2.dilate(extra.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] = 0
    keep = cv2.dilate(dots, np.ones((3, 3), np.uint8)) > 0
    ink = gray / np.maximum(cv2.medianBlur(gray, 11), 1.0)       # print the dots' darkness only, not the colour around them
    out[keep] = np.clip(out[keep] * np.minimum(ink[keep], 1.0)[:, None], 0, 255)
    return out

def shadows(bodies_, cam, z, scale=1):
    sh = np.zeros((S.H, S.W), np.uint8)
    for part, M in bodies_:
        P = part.v @ M[:3, :3].T + M[:3, 3]
        P = P - LIGHT * ((P[:, 2] - z) / LIGHT[2])[:, None]
        u, d = S.project(P, cam)
        if (d < .05).any(): continue
        cv2.fillConvexPoly(sh, cv2.convexHull(u.astype(np.float32)).astype(np.int32), 255)
    return cv2.GaussianBlur(sh, (0, 0), 5) / 255.0

def compose(bg, objs, cam, table_mask):
    base = bg * (1 - 0.22 * shadows(objs, cam, S.Z0) * table_mask)[..., None]
    zb, _, col = render.cast(objs, cam, scale=2)
    alpha = np.isfinite(zb).astype(np.float32)
    col = cv2.resize(col.astype(np.float32), (S.W, S.H), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, (S.W, S.H), interpolation=cv2.INTER_AREA)
    return np.clip(base * (1 - alpha[..., None]) + col, 0, 255).astype(np.uint8)

def look_at(C, target, f):
    C = np.array(C, float); fw = np.array(target) - C; fw /= np.linalg.norm(fw)
    ri = np.cross(fw, [0, 0, 1]); ri /= np.linalg.norm(ri)
    Rm = np.array([ri, np.cross(fw, ri), fw])
    return Rm, -Rm @ C, f

def novel_background(bg, cam):
    Rm, t, f = cam; O = -Rm.T @ t
    xs, ys = np.meshgrid((np.arange(S.W) - S.W / 2) / f, (np.arange(S.H) - S.H / 2) / f)
    D = np.stack([xs, ys, np.ones_like(xs)], -1) @ Rm
    # the wall stands where the table ends in the recorded view (image row about 297)
    d = S.CAM_R.T @ np.array([0, (297 - S.H / 2) / S.FOC, 1])
    wall_x = (S.CAM_O + d * (S.Z0 - S.CAM_O[2]) / d[2])[0]
    with np.errstate(divide='ignore', invalid='ignore'):
        tt = (S.Z0 - O[2]) / D[..., 2]
        P = O + D * tt[..., None]
    table = (D[..., 2] < 0) & (P[..., 0] < wall_x)
    u, z = S.project(np.nan_to_num(P))
    inside = table & (z > .05) & (u[..., 0] >= 0) & (u[..., 0] < S.W - 1) & (u[..., 1] >= 300) & (u[..., 1] < S.H - 1)
    tex = cv2.remap(bg, u[..., 0].astype(np.float32), u[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = np.empty_like(bg)
    out[:] = np.median(bg[60:260, 200:560].reshape(-1, 3), axis=0)
    out[table] = np.median(bg[320:470, 200:420].reshape(-1, 3), axis=0)
    out[inside] = tex[inside]
    return out, table.astype(np.float32)

def writer(path):
    w = imageio_ffmpeg.write_frames(path, (S.W, S.H), fps=30, pix_fmt_in='bgr24', quality=7, output_params=['-threads', '1'])
    w.send(None)
    return w

def write(out, sim, rob, img, mask, black_mask, P, scene_at):
    parts = build_parts()
    joints = rob['joints'].astype(float)
    # cube colour from the first frame
    cube_col = np.median(img[mask], axis=0) / 0.8
    red = render.Part(S.CUBE * S.SIZE, cube_col, 1)
    black = render.Part(S.CUBE * S.BLACK_SIZE, (20, 18, 18), 2)
    def objects(k):
        o = [(red, sim['red'][k])]
        if sim['black']: o.append((black, sim['black'][k]))
        return o + bodies(parts, joints, sim, k)
    bg = background(img, mask, black_mask, bodies(parts, joints, sim, 0))
    main_cam = (S.CAM_R, S.CAM_T, S.FOC)
    table = np.zeros((S.H, S.W), np.float32); table[302:] = 1
    new_cam = look_at((-.50, -.66, .36), (-.03, -.31, .03), 560.0)
    new_bg, new_table = novel_background(bg, new_cam)
    w1, w2 = writer(os.path.join(out, 'camera.mp4')), writer(os.path.join(out, 'novel.mp4'))
    for k in range(len(joints)):
        o = objects(k)
        w1.send(np.ascontiguousarray(compose(bg, o, main_cam, table)))
        w2.send(np.ascontiguousarray(compose(new_bg, o, new_cam, new_table)))
    w1.close(); w2.close()
