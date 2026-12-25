"""Renders camera.mp4 (recorded viewpoint, composited on the first frame) and novel.mp4 (another viewpoint)."""
import os
import numpy as np
import cv2
import imageio_ffmpeg
import raster
import scene as sc
import mugmodel as mm

COL = {  # BGR
    'mug': (70, 205, 125), 'arm': (200, 200, 196), 'cap': (235, 205, 160), 'body': (40, 40, 40),
    'finger': (30, 110, 235), 'mount': (235, 235, 235), 'tree': (130, 190, 225), 'table': (95, 95, 95),
    'table2': (105, 105, 105), 'shadow': (55, 55, 55),
}
LIGHT = np.array([0.3, -0.4, 0.85]); LIGHT /= np.linalg.norm(LIGHT)


def writer(path, W, H, fps=10):
    w = imageio_ffmpeg.write_frames(path, (W, H), fps=fps, codec='libx264', pix_fmt_out='yuv420p',
                                    macro_block_size=1, quality=8)
    w.send(None)
    return w


def tri_colors(V, F, labels, cam_center):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    # two-sided lighting
    cen = (a + b + c) / 3
    view = cam_center - cen
    flip = (n * view).sum(1) < 0
    n[flip] *= -1
    lam = np.clip((n * LIGHT).sum(1), 0, 1)
    base = np.array([COL[l] for l in labels], float)
    flat = np.array([l in ('shadow', 'table', 'table2') for l in labels])
    k = np.where(flat, 1.0, 0.45 + 0.6 * lam)
    return np.clip(base * k[:, None], 0, 255)


def frame_scene(P, i, mug_traj, q_traj, f_traj, Vt, Ft, Vm, Fm, with_table=False):
    from sim import robot_meshes, mug_world
    Vs, Fs, L, I = [], [], [], []
    off = 0

    def add(V, F, labs, ident):
        nonlocal off
        Vs.append(V); Fs.append(F + off); off += len(V)
        L.extend(labs if isinstance(labs, list) else [labs] * len(F)); I.extend([ident] * len(F))
    add(mug_world(mug_traj[i], Vm), Fm, 'mug', 1)
    Vr, Fr, Lr = robot_meshes(q_traj[i], f_traj[i])
    add(Vr, Fr, Lr, 2)
    add(Vt, Ft, 'tree', 3)
    if with_table:
        zt = P['zt']
        # cheap shadows: everything above the table projected along the light onto the table plane
        Vall = np.vstack(Vs); Fall = np.vstack(Fs)
        Ls = LIGHT / LIGHT[2]
        Vsh = Vall - (Vall[:, 2:3] - (zt + 0.0008)) * Ls[None, :]
        add(Vsh, Fall, 'shadow', 5)
        Vtab = np.array([[-1.2, -1.0, zt], [0.3, -1.0, zt], [0.3, 0.5, zt], [-1.2, 0.5, zt]])
        # subdivide table so the per-triangle painter is fine
        n = 16
        xs = np.linspace(-1.3, 0.3, n + 1); ys = np.linspace(-1.1, 0.5, n + 1)
        VV = np.array([[x, y, zt - 0.0005] for y in ys for x in xs])
        FF = []
        for r in range(n):
            for c in range(n):
                a = r * (n + 1) + c
                FF += [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
        labs = ['table' if ((i // 2) % n + (i // 2) // n) % 2 == 0 else 'table2' for i in range(len(FF))]
        add(VV, np.array(FF), labs, 4)
    return np.vstack(Vs), np.vstack(Fs), L, np.array(I)


def render_all(P, cam, img0, mask0, mug_traj, q_traj, f_traj, tree_pose, OUT):
    from sim import tree_mesh
    H, W = img0.shape[:2]
    Vm, Fm = mm.mesh(P['mug'], n=40)
    Vt, Ft = tree_mesh(tree_pose)
    # background: first frame with the mug removed
    hsv = cv2.cvtColor(img0, cv2.COLOR_BGR2HSV).astype(int)
    green = (hsv[..., 0] > 28) & (hsv[..., 0] < 75) & (hsv[..., 1] > 50)
    near = cv2.dilate(mask0.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    hole = cv2.dilate(((mask0 > 0) | (green & near)).astype(np.uint8) * 255, np.ones((13, 13), np.uint8))
    bg = cv2.inpaint(img0, hole, 9, cv2.INPAINT_TELEA)
    w = writer(os.path.join(OUT, 'camera.mp4'), W, H)
    for i in range(len(mug_traj)):
        V, F, L, I = frame_scene(P, i, mug_traj, q_traj, f_traj, Vt, Ft, Vm, Fm)
        u, v, z = cam.project(V)
        idb, tri = raster.zbuffer(u[F], v[F], z[F], I, H, W, return_tri=True)
        col = tri_colors(V, F, L, cam.center)
        out = bg.copy()
        sel = (idb == 1) | (idb == 2)
        out[sel] = col[tri[sel]].astype(np.uint8)
        w.send(np.ascontiguousarray(out[:, :, ::-1]))
    w.close()
    # novel viewpoint: from the side of the table, looking at the workspace
    tc = np.array([tree_pose[0], tree_pose[1], P['zt']])
    mc = np.array([mug_traj[0][0], mug_traj[0][1], P['zt']])
    tgt = 0.5 * (tc + mc) + np.array([0.0, 0.0, 0.16])
    nc = sc.Camera.look_at(eye=tgt + np.array([0.55, -0.85, 0.45]), target=tgt, f=430, W=W, H=H)
    w = writer(os.path.join(OUT, 'novel.mp4'), W, H)
    for i in range(len(mug_traj)):
        V, F, L, I = frame_scene(P, i, mug_traj, q_traj, f_traj, Vt, Ft, Vm, Fm, with_table=True)
        u, v, z = nc.project(V)
        idb, tri = raster.zbuffer(u[F], v[F], z[F], I, H, W, return_tri=True)
        col = tri_colors(V, F, L, nc.center)
        out = np.full((H, W, 3), 225, np.uint8)
        sel = tri >= 0
        out[sel] = col[tri[sel]].astype(np.uint8)
        cv2.putText(out, f't={i/10:.1f}s  novel view', (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1)
        w.send(np.ascontiguousarray(out[:, :, ::-1]))
    w.close()
