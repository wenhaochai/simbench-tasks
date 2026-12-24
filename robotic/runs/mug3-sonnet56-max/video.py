"""camera.mp4 (the recorded camera: the first frame as backdrop, everything that moves drawn over it)
and novel.mp4 (the whole scene in 3D from another side)."""
import os
import numpy as np
import cv2
import imageio_ffmpeg
import scene
import perceive
import physics
import masks
from raster import Canvas

LIGHT = np.array([0.22, -0.18, 1.0]) / np.linalg.norm([0.22, -0.18, 1.0])


def writer(path, size):
    w = imageio_ffmpeg.write_frames(path, size, fps=10, codec='libx264', pix_fmt_in='bgr24',
                                    macro_block_size=2, output_params=['-crf', '20', '-threads', '1'])
    w.send(None)
    return w


def look_at(pos, target, f, size=(360, 640)):
    pos, target = np.array(pos, float), np.array(target, float)
    fw = target - pos
    fw /= np.linalg.norm(fw)
    rt = np.cross(fw, [0, 0, 1])
    rt /= np.linalg.norm(rt)
    R = np.array([rt, np.cross(fw, rt), fw])
    return dict(f=f, R=R, t=-R @ pos, cx=size[1] / 2, cy=size[0] / 2, size=size)


def plane_homography(cam, z):
    """maps (x, y, 1) on the plane at height z to pixels of cam"""
    K = np.array([[cam['f'], 0, cam['cx']], [0, cam['f'], cam['cy']], [0, 0, 1]])
    R, t = cam['R'], cam['t']
    return K @ np.c_[R[:, 0], R[:, 1], R[:, 2] * z + t]


def flatten_shadow(mesh, R=None, t=None):
    """project a mesh along the light onto the mat"""
    V, F, C = mesh
    if R is not None:
        V = V @ R.T + t
    k = (V[:, 2] - scene.ZT) / LIGHT[2]
    V = V - np.outer(np.maximum(k, 0), LIGHT)
    V[:, 2] = scene.ZT + 0.0005
    return V, F, C


def shadow_layer(cam, meshes):
    c = Canvas(cam, ss=1)
    for mesh in meshes:
        c.draw(mesh, 1)
    m = (c.ids == 1).reshape(c.H, c.W).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), 3.0)


def moving_meshes(M, p, R, q, joints, Rm, tm):
    """world meshes of everything that moves, for shadows"""
    out = []
    for mesh, Ri, ti in [(M.body, R, p), (M.fingers[1], R, p + R @ np.array([scene.X0 + q, 0, 0])),
                         (M.fingers[-1], R, p + R @ np.array([scene.X0 - q, 0, 0])), (M.mug, Rm, tm)]:
        out.append((mesh[0] @ Ri.T + ti, mesh[1], mesh[2]))
    out.append(scene.arm_mesh(joints))
    return out


def base_mesh():
    return scene.merge([scene.cylinder((0, 0, 0), (0, 0, 0.012), 0.085, (60, 60, 60), n=28)])


def table_background(cam, first, mug_mask, tree_pose):
    """the empty table seen from cam, textured with the first frame"""
    H, W = cam['size']
    # remove mug and tree from the photo before laying it flat on the table
    c = Canvas(scene.CAMERA, ss=1)
    masks.draw_tree(c, masks.Meshes(), tree_pose)
    tree = (c.ids == masks.ID_TREE).reshape(c.H, c.W)
    hole = (mug_area(first, mug_mask) > 0) | \
           (cv2.dilate((tree | perceive.wood_mask(first)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    clean = cv2.inpaint(first, hole.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
    mat_colour = np.median(first[150:300, 60:300].reshape(-1, 3), 0)

    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(u - cam['cx']) / cam['f'], (v - cam['cy']) / cam['f'], np.ones_like(u, float)], -1) @ cam['R']
    eye = -cam['R'].T @ cam['t']
    with np.errstate(divide='ignore', invalid='ignore'):
        s = (scene.ZT - eye[2]) / rays[..., 2]
    X = eye + rays * s[..., None]
    hit = (s > 0) & np.isfinite(s)
    x, y = np.nan_to_num(X[..., 0]), np.nan_to_num(X[..., 1])
    # backdrop: floor below, wall behind the table
    img = np.empty((H, W, 3), np.float32)
    img[:] = np.linspace(150, 185, H)[:, None, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        sw = (0.45 - eye[1]) / rays[..., 1]
    wz = eye[2] + rays[..., 2] * sw
    wall = (sw > 0) & (wz > 0) & (wz < 0.75)
    img[wall] = (208, 212, 214)
    bench = hit & (x > -1.45) & (x < 0.28) & (y > -0.68) & (y < 0.45)
    img[bench] = (132, 100, 70)
    holes = bench & (np.hypot((x + 10) % 0.025 - 0.0125, (y + 10) % 0.025 - 0.0125) < 0.0032)
    img[holes] = (60, 45, 35)
    mat = hit & (x > -1.40) & (x < -0.10) & (y > -0.635) & (y < 0.34)
    img[mat] = mat_colour
    # photo of the mat, warped through the table plane
    src = plane_homography(scene.CAMERA, scene.ZT)
    Xh = np.stack([x, y, np.ones_like(x)], -1) @ src.T
    with np.errstate(divide='ignore', invalid='ignore'):
        mx = (Xh[..., 0] / Xh[..., 2]).astype(np.float32)
        my = (Xh[..., 1] / Xh[..., 2]).astype(np.float32)
    seen = mat & (Xh[..., 2] > 0.05)
    photo = cv2.remap(clean, np.clip(np.nan_to_num(mx), -640, 1280), np.clip(np.nan_to_num(my), -360, 720),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    img[seen] = photo[seen]
    return np.clip(img, 0, 255).astype(np.uint8), bench


def mug_area(first, mug_mask):
    """pixels to paint out when the mug leaves its place: the mug, its rim and its green reflection"""
    m = mug_mask.astype(np.uint8)
    b, g, r = [first[..., k].astype(int) for k in range(3)]
    greenish = (g - r > 6) & (g - b > 12)
    hole = (cv2.dilate(m, np.ones((11, 11), np.uint8)) > 0) | (greenish & (cv2.dilate(m, np.ones((41, 41), np.uint8)) > 0))
    return cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8)) * 255


def antialiased(c):
    """colour and coverage of a supersampled canvas at image resolution"""
    s = c.ss
    H, W = c.H // s, c.W // s
    a = (c.ids > 0).reshape(H, s, W, s).astype(np.float32)
    col = (c.col.reshape(H, s, W, s, 3) * a[..., None]).sum((1, 3))
    a = a.sum((1, 3))
    col /= np.maximum(a, 1)[..., None]
    return col, a / (s * s)


def write_videos(out, first, mug_mask, rec, run, tree_pose):
    robot = physics.Robot(rec)
    M = masks.Meshes()
    # the mug in the colour it has in this video
    mug_colour = np.median(first[mug_mask], 0)
    M.mug = scene.mug_mesh(color=np.clip(mug_colour * 1.02, 0, 255))
    tf = run['tf']
    p, R, _ = robot.at(tf)
    R = R.as_matrix()
    J = robot.joints_at(tf)

    # ---- recorded camera: photo without the mug as backdrop ----
    cam = scene.CAMERA
    H, W = cam['size']
    backdrop = cv2.inpaint(first, mug_area(first, mug_mask), 5, cv2.INPAINT_TELEA)
    tree_canvas = Canvas(cam, ss=2)
    masks.draw_tree(tree_canvas, M, tree_pose)
    tree_px = tree_canvas.mask(masks.ID_TREE)

    # ---- new viewpoint: from the side of the tree ----
    cam2 = look_at((-1.38, 0.02, 0.60), (-0.53, -0.25, 0.17), 540.0)
    back2, bench = table_background(cam2, first, mug_mask, tree_pose)
    static = Canvas(cam2, ss=2)
    masks.draw_tree(static, M, tree_pose)
    static.draw(base_mesh(), masks.ID_TREE)
    tree_shadow = shadow_layer(cam2, [flatten_shadow(M.tree, scene.rotz(tree_pose[2]),
                                                     np.array([tree_pose[0], tree_pose[1], scene.ZT]))])

    w1 = writer(os.path.join(out, 'camera.mp4'), (W, H))
    w2 = writer(os.path.join(out, 'novel.mp4'), (W, H))
    for i in range(len(tf)):
        Rm, tm = masks.mug_transform(run['mug'][i])
        q = run['finger'][i]
        flat = [flatten_shadow(m) for m in moving_meshes(M, p[i], R[i], q, J[i], Rm, tm)]

        # recorded camera
        c = tree_canvas.copy()
        c.col[:] = 0
        masks.draw_robot(c, M, p[i], R[i], q, J[i])
        c.draw(M.mug, masks.ID_MUG, Rm, tm, ambient=0.86)
        sh = shadow_layer(cam, flat) * ~tree_px
        img = backdrop.astype(np.float32) * (1 - 0.22 * sh[..., None])
        c.ids[c.ids == masks.ID_TREE] = 0      # the photo already shows the tree
        col, a = antialiased(c)
        img = img * (1 - a[..., None]) + col * a[..., None]
        frame = np.clip(img, 0, 255).astype(np.uint8)
        w1.send(np.ascontiguousarray(frame))

        # new viewpoint
        c = static.copy()
        masks.draw_robot(c, M, p[i], R[i], q, J[i])
        c.draw(M.mug, masks.ID_MUG, Rm, tm, ambient=0.86)
        sh = np.maximum(shadow_layer(cam2, flat), tree_shadow) * bench
        img = back2.astype(np.float32) * (1 - 0.25 * sh[..., None])
        col, a = antialiased(c)
        img = img * (1 - a[..., None]) + col * a[..., None]
        frame = np.clip(img, 0, 255).astype(np.uint8)
        cv2.putText(frame, f'novel view   t = {rec["t"][i]:.1f} s', (8, 352), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (30, 30, 30), 1, cv2.LINE_AA)
        w2.send(np.ascontiguousarray(frame))
    w1.close()
    w2.close()
