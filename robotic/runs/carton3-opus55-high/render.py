"""Video rendering: camera.mp4 (recorded viewpoint, composited over the first frame with the
robot and box removed) and novel.mp4 (side view). MuJoCo OpenGL renderer if available,
otherwise the software painter in softrender.py."""
import os, numpy as np, cv2, mujoco
import imageio_ffmpeg
import softrender
from camera import Cam, look_R


class Writer:
    def __init__(self, path, w=640, h=480, fps=10):
        self.g = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec='libx264', pix_fmt_out='yuv420p',
                                             macro_block_size=1, quality=7)
        self.g.send(None)
    def add(self, bgr):
        self.g.send(np.ascontiguousarray(bgr[..., ::-1]))
    def close(self):
        self.g.close()


def mj_camera_from(cam):
    """position + xyaxes for a MuJoCo camera matching our pinhole camera (x right, y down, z fwd)"""
    R = cam.R
    xa = R[0]; ya = -R[1]
    fovy = 2 * np.degrees(np.arctan(240.0 / cam.f))
    return cam.C, xa, ya, fovy


class GLRenderer:
    def __init__(self, m, w=640, h=480):
        self.m = m
        self.r = mujoco.Renderer(m, h, w)
        self.w, self.h = w, h

    def render(self, d, campos, xa, ya, fovy, seg=False):
        c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
        # free camera: set via lookat/distance/azimuth/elevation from position and forward axis
        fwd = np.cross(xa, ya); fwd = -fwd / np.linalg.norm(fwd)  # mj camera looks along -z = -(x cross y)
        dist = 1.0
        c.lookat[:] = campos + fwd * dist; c.distance = dist
        c.azimuth = np.degrees(np.arctan2(fwd[1], fwd[0])); c.elevation = np.degrees(np.arcsin(np.clip(fwd[2], -1, 1)))
        self.m.vis.global_.fovy = fovy
        if seg: self.r.enable_segmentation_rendering()
        else: self.r.disable_segmentation_rendering()
        self.r.update_scene(d, camera=c)
        return self.r.render().copy()


def background(first, sim, q0, cam, boxmask=None):
    """first frame with robot and box painted out"""
    m, d = sim.m, sim.d
    d.qpos[:] = q0; mujoco.mj_kinematics(m, d)
    rob = [g for g in range(m.ngeom) if m.geom_bodyid[g] not in (0, sim.box_body)]
    polys, own = softrender.collect(m, d, rob)
    mask = (softrender.render_ids(cam, polys, own) >= 0).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((15, 15), np.uint8))
    # the real robot is bulkier than our model: grow over neighbouring robot-like pixels
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    robotlike = ((hsv[..., 2] > 150) & (hsv[..., 1] < 60)).astype(np.uint8)
    near = cv2.dilate(mask, np.ones((61, 61), np.uint8))
    near[:] = near & (np.arange(first.shape[0])[:, None] < 300)   # stay off the table area
    grow = mask.copy()
    for _ in range(45):
        grow = cv2.dilate(grow, np.ones((3, 3), np.uint8)) & np.maximum(robotlike & near, mask)
    mask = np.maximum(mask, cv2.dilate(grow, np.ones((7, 7), np.uint8)))
    if boxmask is not None:
        mask = np.maximum(mask, cv2.dilate(boxmask.astype(np.uint8), np.ones((7, 7), np.uint8)))
    return cv2.inpaint(first, mask * 255, 9, cv2.INPAINT_TELEA)


def colors_for(m, own):
    return [tuple(m.geom_rgba[g][:3]) for g in own]


def render_videos(sim, robot_q, poses, cam, IN, OUT, P, q_first=None):
    m, d = sim.m, sim.d
    first = cv2.imread(os.path.join(IN, 'first.png'))
    bm = cv2.imread(os.path.join(IN, 'mask_box.png'), 0) > 127
    bg = background(first, sim, robot_q[0] if q_first is None else q_first, cam, bm)
    n = len(robot_q)
    obj_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0]
    gl = None
    try:
        gl = GLRenderer(m)
        d.qpos[:] = robot_q[0]; mujoco.mj_forward(m, d)
        gl.render(d, *mj_camera_from(cam))
    except Exception as e:  # no OpenGL
        print('OpenGL renderer unavailable, using software renderer:', repr(e)[:120])
        gl = None
    # novel viewpoint: from the side (+y) and higher
    tgt = np.array(P.get('novel_tgt', [0.45, 0.0, 0.2])); C2 = np.array(P.get('novel_C', [0.55, 1.45, 0.95]))
    R2 = look_R(C2, tgt); cam2 = Cam(np.r_[C2, cv2.Rodrigues(R2)[0].ravel(), P.get('novel_f', 520), 320, 240, 0.0])
    w1 = Writer(os.path.join(OUT, 'camera.mp4')); w2 = Writer(os.path.join(OUT, 'novel.mp4'))
    obj_set = np.array(sorted(obj_geoms))
    for i in range(n):
        d.qpos[:] = robot_q[i]; mujoco.mj_forward(m, d)
        if gl is not None:
            pos, xa, ya, fovy = mj_camera_from(cam)
            rgb = gl.render(d, pos, xa, ya, fovy)
            seg = gl.render(d, pos, xa, ya, fovy, seg=True)
            M = np.float32([[1, 0, cam.cx - 320], [0, 1, cam.cy - 240]])
            rgb = cv2.warpAffine(rgb, M, (640, 480)); segid = cv2.warpAffine(seg[..., 0].astype(np.float32), M, (640, 480), flags=cv2.INTER_NEAREST, borderValue=-1)
            segt = cv2.warpAffine(seg[..., 1].astype(np.float32), M, (640, 480), flags=cv2.INTER_NEAREST, borderValue=-1)
            fg = (segt == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(segid.astype(int), obj_set)
            img = bg.copy(); img[fg] = rgb[fg][..., ::-1]
            nov = gl.render(d, *mj_camera_from(cam2))[..., ::-1]
            M2 = np.float32([[1, 0, cam2.cx - 320], [0, 1, cam2.cy - 240]])
            nov = cv2.warpAffine(np.ascontiguousarray(nov), M2, (640, 480))
        else:
            polys, own = softrender.collect(m, d, obj_geoms)
            img = softrender.render_color(cam, polys, colors_for(m, own), bg.copy())
            nov = np.full((480, 640, 3), (60, 60, 64), np.uint8)
            tz = P['table_z']
            tbl = [np.array([[0.0, -0.45, tz], [1.1, -0.45, tz], [1.1, 0.45, tz], [0.0, 0.45, tz]])]
            softrender.render_color(cam2, tbl, [(0.85, 0.85, 0.85)], nov)
            softrender.render_color(cam2, polys, colors_for(m, own), nov)
        cv2.putText(img, f'sim t={i/10:.1f}s', (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(nov, f'novel view t={i/10:.1f}s', (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        w1.add(img); w2.add(nov)
    w1.close(); w2.close()
