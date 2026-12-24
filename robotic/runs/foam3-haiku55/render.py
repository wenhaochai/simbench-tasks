"""Writes camera.mp4 (recorded viewpoint, first frame as background, foam and grippers drawn)
and novel.mp4 (same motion from another viewpoint, table drawn in plain colours)."""
import os, numpy as np, cv2
S = None  # simulator module, set by render_videos

def look_at(C, target, up=np.array([0,0,1.])):
    f = target - C; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    R = np.stack([r, -u, f])   # OpenCV: x right, y down, z forward
    t = -R @ C
    return R, t

def novel_camera():
    global S
    K_cam, R, t = S.K_CAM, S.R_CAM, S.T_CAM
    C = -R.T @ t
    center = np.array([0.4, 0.3, 0.0])
    ang = np.deg2rad(55); c, s = np.cos(ang), np.sin(ang)
    v = C - center; v = np.array([c*v[0]-s*v[1], s*v[0]+c*v[1], v[2]])
    Cn = center + v * 1.1 + np.array([0,0,0.25])
    Rn, tn = look_at(Cn, center + np.array([0,0,0.05]))
    Kn = np.array([[420.,0,320],[0,420.,240],[0,0,1]])
    return Kn, Rn, tn

def draw_scene(bg, st, foam, hw, p, K, R, t, k, shade=True):
    img = bg.copy()
    a, b, h = foam[3:6]
    pts = S.box_pts(st[k], a, b, h)
    uv = S.project(pts, K, R, t)
    hull = cv2.convexHull(uv.astype(np.float32).reshape(-1,1,2))
    cv2.fillConvexPoly(img, np.round(hull).astype(np.int32), (222,224,226))
    cv2.polylines(img, [np.round(hull).astype(np.int32)], True, (120,120,120), 1)
    for j, col in enumerate([(40,40,200),(200,60,40)]):
        q = S.project(hw[k, j][None], K, R, t)[0]
        cv2.circle(img, (int(round(q[0])), int(round(q[1]))), 6, (30,30,30), -1)
    return img

def render_videos(sim_mod, img, fm, st, foam, hw, p, OUT):
    global S
    S = sim_mod
    fps = 10
    bgm = cv2.dilate(fm.astype(np.uint8)*255, np.ones((9,9), np.uint8))
    bg = cv2.inpaint(img, bgm, 7, cv2.INPAINT_TELEA)
    h_, w_ = img.shape[:2]
    vw = cv2.VideoWriter(os.path.join(OUT, 'camera.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w_, h_))
    for k in range(len(st)):
        vw.write(draw_scene(bg, st, foam, hw, p, S.K_CAM, S.R_CAM, S.T_CAM, k))
    vw.release()
    Kn, Rn, tn = novel_camera()
    plain = np.full((h_, w_, 3), (40,45,40), np.uint8)
    table = S.project(np.array([[0,0,0],[0.8,0,0],[0.8,0.6,0],[0,0.6,0]]), Kn, Rn, tn)
    cv2.fillConvexPoly(plain, np.round(table).astype(np.int32), (120,150,170))
    vw = cv2.VideoWriter(os.path.join(OUT, 'novel.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w_, h_))
    for k in range(len(st)):
        vw.write(draw_scene(plain, st, foam, hw, p, Kn, Rn, tn, k))
    vw.release()
