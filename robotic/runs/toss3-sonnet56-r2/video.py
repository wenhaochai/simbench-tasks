"""camera.mp4 (recorded viewpoint) and novel.mp4 (another viewpoint)."""
import numpy as np, cv2, imageio_ffmpeg
from scipy.spatial import ConvexHull
import model as M, render, start

SUN = np.array([.35, .12, .93])          # for the cast shadows
SUN /= np.linalg.norm(SUN)


def background(first, mask, bm, arm, cam):
    """The first frame with the arm and both cubes painted out."""
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    h, s, v = [hsv[:, :, i].astype(int) for i in range(3)]
    col = ((s > 110) & ((h < 12) | (h > 160) | ((h > 95) & (h < 135)))).astype(np.uint8)
    z = cam.depth(M.arm_solids(arm.frames[0]) + M.gripper_solids(arm.R[0], arm.P[0], .02))
    robot = cv2.dilate(np.isfinite(z).astype(np.uint8), np.ones((31, 31), np.uint8))
    # cable, screws and dark parts near the arm
    near = cv2.dilate(robot, np.ones((41, 41), np.uint8))
    thin = near & ((v < 85) | (s > 80)).astype(np.uint8)
    hole = robot | col | thin
    k = np.ones((9, 9), np.uint8)
    for m in (mask, bm):
        if m is not None:
            d = cv2.dilate(m.astype(np.uint8), k)
            d |= np.roll(d, 10, axis=0)          # contact shadow / reflection
            hole |= d
    hole = cv2.dilate(hole, np.ones((5, 5), np.uint8)) > 0
    out = first.astype(np.float32)
    xs = np.arange(first.shape[1])
    # sample each row through a local median, so that stray edge pixels do not become streaks
    src = np.median([np.roll(out, (dy, dx), (0, 1)) for dy in (-3, 0, 3) for dx in (-6, -3, 0, 3, 6)], axis=0)
    src = np.where(hole[:, :, None], np.nan, out * .5 + src * .5)
    for y in range(first.shape[0]):
        bad = hole[y]
        if bad[:220].any():
            bad[:220] |= np.arange(220) <= np.flatnonzero(bad[:220]).max()   # the arm comes in from the left
        good = np.flatnonzero(~bad)
        if bad.any() and len(good) > 40:
            for c in range(3):
                row = src[y, good, c].copy()
                if bad[0]:                       # nothing to the left: average, then extend
                    row[0] = np.median(row[8:40])
                    row[1:8] = row[0]
                out[y, bad, c] = np.interp(xs[bad], good, row)
    soft = cv2.GaussianBlur(out, (1, 15), 0)
    out[hole] = soft[hole]
    return out.astype(np.uint8)


def shadows(img, cam, solids):
    m = np.zeros(img.shape[:2], np.float32)
    for s in solids:
        v = s.v - np.outer((s.v[:, 2] - M.TABLE_Z) / SUN[2], SUN)
        uv = cam.project(v)
        if np.abs(uv).max() > 5000:
            continue
        h = uv[ConvexHull(uv).vertices]
        cv2.fillConvexPoly(m, h.astype(np.int32), 1.0, cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), 4)
    return (img * (1 - .22 * m[:, :, None])).astype(np.uint8)


def look_at(pos, target, f):
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    Rm = np.array([right, np.cross(fwd, right), fwd])
    return render.Camera(Rm, -Rm @ pos, f)


def scenery(view, src, bg):
    """Table and wall seen from another camera, textured from the background of the recorded camera."""
    wall_x = start.table_point(src, 320, 300, M.TABLE_Z)[0]
    C, D = view.C, view.rays
    with np.errstate(divide='ignore', invalid='ignore'):
        tt = (M.TABLE_Z - C[2]) / D[:, :, 2]
        tw = (wall_x - C[0]) / D[:, :, 0]
    tt = np.where(tt > 0, tt, np.inf)
    tw = np.where(tw > 0, tw, np.inf)
    table = (tt < tw)
    t = np.where(table, tt, tw)
    ok = np.isfinite(t)
    X = C + D * np.where(ok, t, 1.0)[:, :, None]
    Y = X.reshape(-1, 3) @ src.R.T + src.t
    uv = src.f * Y[:, :2] / np.maximum(Y[:, 2:], .08) + [src.w / 2, src.h / 2]
    u = uv[:, 0].reshape(ok.shape).astype(np.float32)
    v = uv[:, 1].reshape(ok.shape).astype(np.float32)
    # keep each surface inside its own part of the texture
    u = np.clip(u, 8, src.w - 9)
    v = np.where(table, np.clip(v, 312, src.h - 4), np.clip(v, 4, 285)).astype(np.float32)
    img = cv2.remap(bg, u, v, cv2.INTER_LINEAR)
    # plain colours where the recorded camera saw nothing
    raw_u = uv[:, 0].reshape(ok.shape)
    raw_v = uv[:, 1].reshape(ok.shape)
    out = np.maximum.reduce([-raw_u, raw_u - src.w, np.where(table, raw_v - src.h, -raw_v), np.zeros(ok.shape)])
    w = np.clip(out / 60.0, 0, 1)[:, :, None]
    plain_t = np.median(bg[330:].reshape(-1, 3), 0)
    plain_w = np.median(bg[:250].reshape(-1, 3), 0)
    img = img * (1 - w) + np.where(table[:, :, None], plain_t, plain_w) * w
    img[~ok] = plain_w
    return img.astype(np.uint8)


def cable(img, cam, frame, Rm, p):
    """The servo cable: a loose loop from the forearm to the jaw servo (cosmetic)."""
    a = frame[1][2] + frame[0][2] @ [-.012, -.012, .004]
    d = p + Rm @ [-.012, .088, .012]
    out = Rm @ [0, -.3, 1.0]
    out *= np.sign((cam.R @ out)[0]) or 1.0       # bulge to the right in the picture
    b, c = a + out * .045, d + out * .045
    t = np.linspace(0, 1, 30)[:, None]
    X = (1 - t)**3 * a + 3 * (1 - t)**2 * t * b + 3 * (1 - t) * t**2 * c + t**3 * d
    pts = (cam.project(X) * 4).astype(np.int32)
    cv2.polylines(img, [pts], False, (25, 15, 70), 2, cv2.LINE_AA, 2)


def frame(cam, base, states, i, arm, black_on, recorded):
    st, jaw, gp, gR = states[i]
    solids = M.arm_solids(arm.frames[i], not recorded) + M.gripper_solids(gR, gp, jaw) + M.gripper_details(gR, gp, jaw)
    solids.append(start.cube_solid(*st[0], (6, 6, 150)))
    if black_on:
        solids.append(start.cube_solid(*st[1], (20, 20, 22), M.BLACK))
    img = shadows(base, cam, solids)
    cam.draw(img, np.full(img.shape[:2], np.inf), solids)
    cable(img, cam, arm.frames[i], gR, gp)
    return img


def writer(path):
    w = imageio_ffmpeg.write_frames(path, (M.W, M.H), fps=30, pix_fmt_in='bgr24', quality=7,
                                    output_params=['-threads', '1'])
    w.send(None)
    return w


def write(out, first, mask, bm, arm, states, black_on):
    cam = render.Camera()
    bg = background(first, mask, bm, arm, cam)
    view = look_at(np.array([-.44, -.86, .41]), np.array([-.02, -.31, .02]), 720.0)
    base2 = scenery(view, cam, bg)
    for name, c, base in (('camera', cam, bg), ('novel', view, base2)):
        w = writer(f'{out}/{name}.mp4')
        for i in range(len(states)):
            w.send(np.ascontiguousarray(frame(c, base, states, i, arm, black_on, name == 'camera')))
        w.close()
