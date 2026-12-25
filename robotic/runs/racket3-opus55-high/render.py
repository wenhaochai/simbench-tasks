"""Video rendering of a simulated run: camera.mp4 (recorded camera) and novel.mp4 (another viewpoint).

MuJoCo's offscreen renderer is used (EGL, else OSMesa); if no GL context can be made, a small OpenCV
painter's-algorithm renderer draws the same geometry. The robot arms (not simulated, they only carry the
hands) are drawn from the recorded joint angles with the fitted kinematic model in fkparams.py.
"""
import os
import numpy as np
import cv2

import calib as C
import fkparams

FPS = 10
ARM_RGBA = np.array([0.85, 0.86, 0.88, 1.0], np.float32)
DARK_RGBA = np.array([0.25, 0.27, 0.30, 1.0], np.float32)


def _writer(path, w, h):
    import imageio_ffmpeg
    g = imageio_ffmpeg.write_frames(path, (w, h), fps=FPS, codec='libx264', pix_fmt_out='yuv420p',
                                    macro_block_size=8, ffmpeg_log_level='error', quality=8,
                                    output_params=['-threads', '1'])
    g.send(None)
    return g


def robot_segments(rob, i):
    """capsules (a, b, radius, rgba) for the robot body at frame i"""
    segs = []
    sh = {}
    for side in ('left', 'right'):
        S, E, Wc, Hp = fkparams.skeleton(side, rob['joints_' + side][i])
        sh[side] = S
        from scipy.spatial.transform import Rotation as Rot
        R = Rot.from_euler('xyz', rob['hand_rot_' + side][i]).as_matrix()
        Hb = Hp + R[:, 2] * (-0.06)          # where the simulated hand's palm block starts
        segs += [(S, E, 0.045, ARM_RGBA), (E, Wc, 0.038, ARM_RGBA), (Wc, Hb, 0.03, DARK_RGBA)]
    # torso column between the shoulders down to the base, shoulder bar
    mid = 0.5 * (sh['left'] + sh['right'])
    segs.append((sh['left'], sh['right'], 0.05, ARM_RGBA))
    base = mid + np.array([-0.08, 0, -1.0])
    segs.append((mid + np.array([-0.06, 0, 0.0]), base, 0.11, ARM_RGBA))
    # head with the camera
    segs.append((mid + np.array([-0.03, 0, 0.05]), np.array([C.CAM[0] - 0.05, 0.5 * C.CAM[1], C.CAM[2] - 0.08]), 0.035, DARK_RGBA))
    return segs


# ----------------------------------------------------------------------------------------------
def _gl_frames(res, cam_name, W, H):
    import mujoco
    m, d = res['m'], res['d']
    r = mujoco.Renderer(m, H, W)
    opt = mujoco.MjvOption()
    for g in range(6):
        opt.geomgroup[g] = 1
    rob = res['rob']
    for i in range(len(res['ball'])):
        st = res['states'][i]
        d.qpos[:] = st[0]
        d.mocap_pos[:] = st[1]; d.mocap_quat[:] = st[2]
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera=cam_name, scene_option=opt)
        scn = r.scene
        for a, b, rad, rgba in robot_segments(rob, i):
            if scn.ngeom >= scn.maxgeom:
                break
            gm = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(gm, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba)
            mujoco.mjv_connector(gm, mujoco.mjtGeom.mjGEOM_CAPSULE, rad, np.asarray(a, float), np.asarray(b, float))
            scn.ngeom += 1
        yield r.render()
    r.close()


# ----------------------------------------------------------------------------------------------
# fallback renderer without OpenGL
def _look(cam_pos, R_cw, foc, W, H):
    def proj(X):
        Xc = (np.atleast_2d(X) - cam_pos) @ R_cw.T
        z = np.maximum(Xc[:, 2], 1e-3)
        return np.c_[foc * Xc[:, 0] / z + W / 2, foc * Xc[:, 1] / z + H / 2], Xc[:, 2]
    return proj


def _cv_frames(res, cam_name, W, H):
    import mujoco
    m, d = res['m'], res['d']
    cid = m.camera(cam_name).id
    rob = res['rob']
    for i in range(len(res['ball'])):
        st = res['states'][i]
        d.qpos[:] = st[0]; d.mocap_pos[:] = st[1]; d.mocap_quat[:] = st[2]
        mujoco.mj_forward(m, d)
        cpos = d.cam_xpos[cid].copy(); cm = d.cam_xmat[cid].reshape(3, 3)
        R_cw = np.stack([cm[:, 0], -cm[:, 1], -cm[:, 2]])
        foc = H / 2 / np.tan(np.radians(m.cam_fovy[cid]) / 2)
        proj = _look(cpos, R_cw, foc, W, H)
        im = np.full((H, W, 3), (70, 66, 62), np.uint8)
        items = []   # (depth, draw function)
        # table top
        tz = C.Z_TABLE
        corners = np.array([[0.3, -0.8, tz], [1.2, -0.8, tz], [1.2, 0.8, tz], [0.3, 0.8, tz]])
        uv, z = proj(corners)
        if (z > 0.05).all():
            items.append((1e9, lambda im, uv=uv: cv2.fillPoly(im, [uv.astype(np.int32)], (190, 170, 160))))
        for g in range(m.ngeom):
            if m.geom_group[g] > 3 or m.geom_rgba[g, 3] == 0:
                continue
            t = m.geom_type[g]; pos = d.geom_xpos[g]; R = d.geom_xmat[g].reshape(3, 3); sz = m.geom_size[g]
            col = tuple(int(255 * c) for c in m.geom_rgba[g, 2::-1])
            if t == mujoco.mjtGeom.mjGEOM_SPHERE or t == mujoco.mjtGeom.mjGEOM_CAPSULE:
                if t == mujoco.mjtGeom.mjGEOM_SPHERE:
                    a = b = pos
                else:
                    a, b = pos - R[:, 2] * sz[1], pos + R[:, 2] * sz[1]
                uv, z = proj(np.vstack([a, b]))
                if (z < 0.05).any():
                    continue
                th = max(1, int(2 * foc * sz[0] / z.mean()))
                items.append((z.mean(), lambda im, uv=uv, th=th, col=col: cv2.line(im, tuple(uv[0].astype(int)), tuple(uv[1].astype(int)), col, th, cv2.LINE_AA)))
            elif t == mujoco.mjtGeom.mjGEOM_BOX:
                cs = np.array([[sx, sy, sz_] for sx in (-1, 1) for sy in (-1, 1) for sz_ in (-1, 1)]) * sz
                uv, z = proj(pos + cs @ R.T)
                if (z < 0.05).any():
                    continue
                hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
                items.append((z.mean(), lambda im, h=hull, col=col: cv2.fillConvexPoly(im, h, col, cv2.LINE_AA)))
        for a, b, rad, rgba in robot_segments(rob, i):
            uv, z = proj(np.vstack([a, b]))
            if (z < 0.05).any():
                continue
            th = max(1, int(2 * foc * rad / z.mean()))
            col = tuple(int(255 * c) for c in rgba[2::-1])
            items.append((z.mean(), lambda im, uv=uv, th=th, col=col: cv2.line(im, tuple(uv[0].astype(int)), tuple(uv[1].astype(int)), col, th, cv2.LINE_AA)))
        for _, f in sorted(items, key=lambda x: -x[0]):
            f(im)
        yield im[:, :, ::-1]


def render_all(res, outd):
    W, H = C.W, C.H
    for cam, name in (('rec', 'camera.mp4'), ('novel', 'novel.mp4')):
        path = os.path.join(outd, name)
        try:
            if os.environ.get('SIM_NO_GL'):
                raise RuntimeError('disabled')
            frames = _gl_frames(res, cam, W, H)
            first = next(frames)
        except Exception as e:   # no OpenGL context available
            print('GL rendering unavailable (%s); using the OpenCV fallback renderer' % e)
            frames = _cv_frames(res, cam, W, H)
            first = next(frames)
        w = _writer(path, W, H)
        w.send(np.ascontiguousarray(first))
        for im in frames:
            w.send(np.ascontiguousarray(im))
        w.close()
