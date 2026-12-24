"""Towel simulator for the YAM two-arm towel-folding scene.

The towel is a MuJoCo flex cloth (2D elastic shell, contact + friction) laid out on the first-frame
silhouette. The table is a plane at z = 0. Each arm drives two kinematic bodies from the recorded hand
positions (base frame -> table frame with fitted base positions):
  * a press pad (sphere) under the hand while the gripper is open;
  * a pinch clamp (a top and a bottom plate) that closes on the cloth as the recorded gripper closes.
The cloth moves only through contact, friction and its own elasticity. Nothing is attached or moved by rule.

Usage: python sim.py IN OUT [--render]
  IN:  first.png, mask_towel.png, robot.npz      OUT: masks.npz (and camera.mp4, novel.mp4 with --render)
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import cv2
import mujoco

# ---- scene calibration (fitted on the dev videos; metres, image px / S) -------------------------
S = 370.0                 # image pixels per metre on the table
BX_LEFT, BX_RIGHT = 0.467, 1.287   # world X of the left / right arm base
BY = -0.226               # world Y of the arm bases' zero (hand x_base = Y - BY)

# ---- physics parameters -------------------------------------------------------------------------
CFG = dict(young=1e5, poisson=0.2, thick=0.005, damp=0.02, mass=0.2, mu=1.0, mu_grip=5.0,
           jaw_gap=0.003, plate_hs=0.03, plate_hy=0.15, pad_r=0.012, spacing=0.04, grip_dz=0.05,
           solref='0.002 1', integrator='discrete', dt=0.002, settle=0.6)


def base_to_world(arm, xyz):
    bx = BX_LEFT if arm == 'left' else BX_RIGHT
    return np.stack([bx - xyz[:, 1], BY + xyz[:, 0], xyz[:, 2]], 1)


def towel_quad(mask):
    """Corners (TL, TR, BR, BL) of the towel silhouette in metres."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.005, 0.1, 40):
        ap = cv2.approxPolyDP(hull, eps * peri, True).reshape(-1, 2).astype(float)
        if len(ap) == 4:
            quad = ap
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(c)).astype(float)
    idx = np.argsort(quad[:, 1])
    top = quad[idx[:2]][np.argsort(quad[idx[:2], 0])]
    bot = quad[idx[2:]][np.argsort(quad[idx[2:], 0])]
    TL, TR = top
    BL, BR = bot
    return np.array([TL, TR, BR, BL]) / S


def towel_mesh(quad, spacing):
    TL, TR, BR, BL = quad
    wtop = np.linalg.norm(TR - TL); wbot = np.linalg.norm(BR - BL)
    hl = np.linalg.norm(BL - TL); hr = np.linalg.norm(BR - TR)
    nx = max(2, int(round(0.5 * (wtop + wbot) / spacing)) + 1)
    ny = max(2, int(round(0.5 * (hl + hr) / spacing)) + 1)
    pts = []
    for j in range(ny):
        b = j / (ny - 1)
        for i in range(nx):
            a = i / (nx - 1)
            pts.append((1 - a) * (1 - b) * TL + a * (1 - b) * TR + a * b * BR + (1 - a) * b * BL)
    els = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = j * nx + i; v10 = v00 + 1; v01 = v00 + nx; v11 = v01 + 1
            els.append((v00, v10, v11)); els.append((v00, v11, v01))
    return np.array(pts), np.array(els, int)


def build_xml(pts2, els, p):
    pts3 = np.concatenate([pts2, np.full((len(pts2), 1), p['thick'])], 1)
    pt_s = ' '.join(f'{x:.5f} {y:.5f} {z:.5f}' for x, y, z in pts3)
    el_s = ' '.join(f'{a} {b} {c}' for a, b, c in els)
    xml = f"""
<mujoco>
  <option timestep="{p['dt']}" gravity="0 0 -9.81" integrator="{p['integrator']}" cone="elliptic" iterations="50"/>
  <worldbody>
    <geom name="table" type="plane" size="6 6 0.1" contype="1" conaffinity="1" friction="{p['mu']} 0.005 0.0001"/>
    <flexcomp type="direct" point="{pt_s}" element="{el_s}" dim="2" radius="{p['thick']:.5f}" name="towel" mass="{p['mass']}" rgba="1 0.5 0 1">
      <contact contype="1" conaffinity="3" condim="3" friction="{p['mu']} 0.005 0.0001" solref="{p['solref']}" selfcollide="none"/>
      <edge equality="false" damping="0.0"/>
      <elasticity young="{p['young']}" poisson="{p['poisson']}" thickness="{p['thick']}" damping="{p['damp']}" elastic2d="both"/>
    </flexcomp>
"""
    hs, hy = p['plate_hs'], p['plate_hy']
    for arm in ['L', 'R']:
        xml += f"""
    <body name="pad{arm}" mocap="true" pos="0 0 0.2">
      <geom type="sphere" size="{p['pad_r']}" pos="0 0 {p['pad_r']}" contype="2" conaffinity="0" friction="{p['mu_grip']} 0.005 0.0001" solref="{p['solref']}" rgba="0 0 0 0.3"/>
    </body>
    <body name="top{arm}" mocap="true" pos="0 0 0.3">
      <geom type="box" size="{hs} {hy} 0.002" contype="2" conaffinity="0" friction="{p['mu_grip']} 0.005 0.0001" solref="{p['solref']}" rgba="0 0 0 0.3"/>
    </body>
    <body name="bot{arm}" mocap="true" pos="0 0 -0.3">
      <geom type="box" size="{hs} {hy} 0.002" contype="2" conaffinity="0" friction="{p['mu_grip']} 0.005 0.0001" solref="{p['solref']}" rgba="0 0 0 0.3"/>
    </body>"""
    xml += """
  </worldbody>
</mujoco>
"""
    return xml


def simulate(pts2, els, robot, p):
    """Runs the cloth under the recorded arm motion. Returns (model, vertex positions at each robot frame)."""
    m = mujoco.MjModel.from_xml_string(build_xml(pts2, els, p))
    d = mujoco.MjData(m)
    t = np.asarray(robot['t'], float)
    H = {a: base_to_world(a, robot['hand_' + a]) for a in ['left', 'right']}
    G = {a: np.asarray(robot['gripper_' + a], float) for a in ['left', 'right']}
    names = {'left': 'L', 'right': 'R'}
    mid = {(a, nm): m.body(nm + s).mocapid[0] for a, s in names.items() for nm in ['pad', 'top', 'bot']}
    up = p['grip_dz']

    def set_targets(ts):
        for a in ['left', 'right']:
            h = np.array([np.interp(ts, t, H[a][:, k]) for k in range(3)])
            g = float(np.interp(ts, t, G[a]))
            s = min(1.0, g / 0.9)  # closed fraction of the recorded gripper command
            # press pad: under the hand while the gripper is open; steps aside once the jaws close
            hz = h[2] + (0.0 if s < 0.5 else 0.3)
            d.mocap_pos[mid[(a, 'pad')]] = [h[0], h[1], hz]
            # top jaw squeezes the cloth on the bottom jaw when closed, lifts away when open
            d.mocap_pos[mid[(a, 'top')]] = [h[0], h[1], s * (h[2] + p['jaw_gap'] + 0.002) + (1 - s) * (h[2] + up)]
            # bottom jaw sits under the cloth when closed; retracts below the table when open
            d.mocap_pos[mid[(a, 'bot')]] = [h[0], h[1], (1 - s) * (-0.02) + s * (h[2] - 0.002)]

    dt = p['dt']
    set_targets(t[0])
    for _ in range(int(round(p['settle'] / dt))):
        mujoco.mj_step(m, d)
    out = []
    for k in range(len(t)):
        out.append(d.flexvert_xpos.copy())
        if k == len(t) - 1:
            break
        n = max(1, int(round((t[k + 1] - t[k]) / dt)))
        for j in range(n):
            set_targets(t[k] + (t[k + 1] - t[k]) * j / n)
            mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)):   # numerical blow-up: hold the last finite state
            for _ in range(len(t) - 1 - k):
                out.append(out[-1].copy())
            break
    while len(out) < len(t):
        out.append(out[-1].copy())
    return m, np.array(out), H


def towel_faces(m):
    n = m.flex_dim[0] + 1
    adr = m.flex_elemdataadr[0]
    num = m.flex_elemnum[0]
    return m.flex_elem[adr: adr + num * n].reshape(num, n)


def project_mask(verts, faces, H=480, W=640):
    mask = np.zeros((H, W), np.uint8)
    polys = [np.round(verts[f][:, :2] * S).astype(np.int32) for f in faces]
    cv2.fillPoly(mask, polys, 1)
    return mask.astype(bool)


# ---- rendering (crude, for the two videos) ------------------------------------------------------
def render_camera(first, masks, V, H, faces, n):
    """Recorded-camera view: first frame, towel tinted by the simulated silhouette, arm markers."""
    frames = []
    for k in range(n):
        img = first.copy()
        mk = masks[k]
        img[mk] = (0.45 * img[mk] + 0.55 * np.array([0, 140, 255])).astype(np.uint8)
        for a in ['left', 'right']:
            X, Y, Z = H[a][k]
            u, v = int(round(X * S)), int(round(Y * S))
            if 0 <= u < 640 and 0 <= v < 480:
                col = (0, 0, 255) if Z < 0.02 else (255, 255, 255)
                cv2.circle(img, (u, v), 7, col, 2)
        frames.append(img)
    return frames


def look_at_project(P, C, target, fov_px=800.0, W=640, Hh=480):
    f = C - target; f = f / np.linalg.norm(f)
    up = np.array([0.0, 0.0, 1.0])
    r = np.cross(up, f); r = r / np.linalg.norm(r)
    u = np.cross(f, r)
    rel = P - C
    xc = rel @ r; yc = rel @ u; zc = -(rel @ f)
    zc = np.maximum(zc, 1e-3)
    uu = W / 2 + fov_px * xc / zc
    vv = Hh / 2 - fov_px * yc / zc
    return np.stack([uu, vv], 1)


def render_novel(V, faces, H, n):
    """Same motion seen from an oblique viewpoint: shaded cloth on a table grid."""
    target = np.array([0.8, 0.4, 0.0])
    C = target + np.array([-0.9, -1.1, 1.0])
    frames = []
    for k in range(n):
        img = np.full((480, 640, 3), 225, np.uint8)
        for gx in np.arange(0.0, 1.6, 0.2):
            a = look_at_project(np.array([[gx, -0.2, 0.0], [gx, 0.9, 0.0]]), C, target)
            cv2.line(img, tuple(np.round(a[0]).astype(int)), tuple(np.round(a[1]).astype(int)), (200, 200, 200), 1)
        for gy in np.arange(-0.2, 0.9, 0.2):
            a = look_at_project(np.array([[0.0, gy, 0.0], [1.6, gy, 0.0]]), C, target)
            cv2.line(img, tuple(np.round(a[0]).astype(int)), tuple(np.round(a[1]).astype(int)), (200, 200, 200), 1)
        P = V[k]
        pix = look_at_project(P, C, target)
        polys = []; cols = []
        for f in faces:
            z = P[f, 2].mean()
            polys.append(np.round(pix[f]).astype(np.int32))
            shade = np.clip(0.55 + 3.0 * z, 0.4, 1.0)
            cols.append((int(255 * 0.55 * shade), int(255 * 0.5 * shade), int(255 * 1.0 * shade)))
        for poly, col in zip(polys, cols):
            cv2.fillConvexPoly(img, poly, col)
        for a in ['left', 'right']:
            X, Y, Z = H[a][k]
            q = look_at_project(np.array([[X, Y, Z]]), C, target)[0]
            cv2.circle(img, tuple(np.round(q).astype(int)), 6, (40, 40, 40), -1)
        frames.append(img)
    return frames


def write_video(path, frames):
    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(path, (640, 480), fps=10, codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p')
    w.send(None)
    for f in frames:
        w.send(np.ascontiguousarray(f[:, :, ::-1]).tobytes())   # BGR -> RGB
    w.close()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv[1:]
    inp, out = args[0], args[1]
    os.makedirs(out, exist_ok=True)
    p = dict(CFG)
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mask0 = cv2.imread(os.path.join(inp, 'mask_towel.png'), cv2.IMREAD_GRAYSCALE) > 0
    r = np.load(os.path.join(inp, 'robot.npz'))
    robot = {k: r[k] for k in r.files}
    quad = towel_quad(mask0)
    pts, els = towel_mesh(quad, p['spacing'])
    try:
        m, V, H = simulate(pts, els, robot, p)
        faces = towel_faces(m)
    except Exception as e:  # physics failed: keep the towel where the first frame shows it
        print('simulation failed, holding the first-frame towel:', e, file=sys.stderr)
        T = len(robot['t'])
        pts3 = np.concatenate([pts, np.full((len(pts), 1), p['thick'])], 1)
        V = np.repeat(pts3[None], T, 0)
        faces = els
        H = {a: base_to_world(a, robot['hand_' + a]) for a in ['left', 'right']}
    masks = np.stack([project_mask(V[k], faces) for k in range(len(V))])
    np.savez_compressed(os.path.join(out, 'masks.npz'), towel=masks)
    if render:
        n = len(V)
        write_video(os.path.join(out, 'camera.mp4'), render_camera(first, masks, V, H, faces, n))
        write_video(os.path.join(out, 'novel.mp4'), render_novel(V, faces, H, n))


if __name__ == '__main__':
    main()
