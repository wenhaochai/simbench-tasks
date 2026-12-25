"""Peas-in-scoop simulator.

Physics: the peas are rigid spheres in MuJoCo (gravity, contacts, friction).
The arm moves only the scoop, a kinematic body that follows the recorded hand
pose (from the joints through a fitted kinematic chain). The box and the tray
are static containers, the table is a plane. Nothing is attached to the scoop
and no pea path is prescribed; a pea moves only through the contact forces the
engine computes.

Outputs (OUT/): masks.npz (visible peas inside region.png per frame),
scale.npz (mass in the tray, grams) and, with --render, camera.mp4 and novel.mp4.
"""
import argparse
import os

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

# ---- fitted kinematic chain: joints (6) -> hand position and orientation ----
FK_P = np.array([0.001422285699, 0.103998212, 1.288013261e-05, -1.571212035, 1.415005832, -131.1853576,
                 0.01997072299, 3.13960438, 0.07558708971, 13.11415545, -0.04096863565, 0.001748103273,
                 -4.944498811, -144.2992788, -0.002212586485, 1.570853001, -0.01763735111, -0.2327722426,
                 0.0740637843, -0.01390401633, -0.3832005357, 0.08766982532, 0.1699293148, 1.746409601,
                 -4.292422379e-06, 0.142721195, -0.02532580493])

# ---- camera: pitched pinhole, fitted to the bracket of the scoop ----
CAM_P = np.array([284.109, 1.081, 0.709, 0.302, 0.315])

# ---- tunable scene constants ----
P = dict(
    pea_r=0.010,           # radius of a simulated pea cluster (m); ~11 real peas per cluster
    pea_vis_r=0.010,       # radius of the drawn disk per cluster (m): coverage of a cluster of real peas
    pea_m=0.0022,          # cluster mass (kg), density ~530 kg/m3
    pea_pitch=0.0205,      # grid spacing used to place the initial pile
    pile_layers=4,
    friction=0.35,
    torsional=0.01,
    rolling=0.001,
    box_wall_h=0.12,       # box wall height above the table (m)
    tray_wall_h=0.06,
    tray_floor=0.012,
    box_floor=0.0,
    scoop_off=(0.051703, 0.019856, 0.013595),
    scoop_M=((0.773164, 0.631782, -0.055401), (-0.08057, 0.011202, -0.996686), (-0.629067, 0.775066, 0.059564)),
    scoop_half=(0.08, 0.06, 0.012),
    scoop_wall=0.09,
    scoop_lip=0.02,
    scoop_dz=-0.089944,
    dt=0.002,
    settle=0.6,
)
TRAY_RECT = (0.265, 0.545, 0.215, 0.365)   # x0,x1,y0,y1 of tray floor interior (m)
BOX_RECT = (0.235, 0.525, -0.12, 0.05)     # x0,x1,y0,y1 of box floor interior (m)


def fk_all(q):
    """Hand position and rotation (N,3), (N,3,3) from joints (N,6)."""
    p = FK_P
    N = q.shape[0]
    R = np.tile(np.eye(3), (N, 1, 1))
    Pp = np.zeros((N, 3))
    k = 0
    for i in range(6):
        th = q[:, i] + p[k]
        d, a, al = p[k + 1], p[k + 2], p[k + 3]
        k += 4
        c, s = np.cos(th), np.sin(th)
        ca, sa = np.cos(al), np.sin(al)
        Rz = np.zeros((N, 3, 3))
        Rz[:, 0, 0] = c; Rz[:, 0, 1] = -s; Rz[:, 1, 0] = s; Rz[:, 1, 1] = c; Rz[:, 2, 2] = 1
        Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
        Pp = Pp + np.einsum('nij,j->ni', R, np.array([a, 0, d]))
        R = R @ (Rz @ Rx)
    Pp = Pp + np.einsum('nij,j->ni', R, FK_P[k:k + 3])
    return Pp, R


def cam_matrix(p=CAM_P):
    fpix, pitch, Cx, Cy, Cz = p
    th = pitch
    fwd = np.array([-np.cos(th), 0, -np.sin(th)])
    right = np.array([0, 1.0, 0])
    down = np.cross(fwd, right)
    Rc = np.stack([right, down, fwd])
    C = np.array([Cx, Cy, Cz])
    K = np.array([[fpix, 0, 320], [0, fpix, 240], [0, 0, 1.0]])
    return K @ np.c_[Rc, -Rc @ C]


def project(Pm, Y):
    q = np.c_[Y, np.ones(len(Y))] @ Pm.T
    return q[:, :2] / q[:, 2:3], q[:, 2]


def back_table(Pm, u, v, z):
    a = np.array([u * Pm[2, 0] - Pm[0, 0], u * Pm[2, 1] - Pm[0, 1]])
    c = Pm[0, 3] + Pm[0, 2] * z - u * (Pm[2, 3] + Pm[2, 2] * z)
    b = np.array([v * Pm[2, 0] - Pm[1, 0], v * Pm[2, 1] - Pm[1, 1]])
    d = Pm[1, 3] + Pm[1, 2] * z - v * (Pm[2, 3] + Pm[2, 2] * z)
    return np.linalg.solve(np.array([a, b]), np.array([c, d]))


def wall_boxes(name, x0, x1, y0, y1, z0, h, t=0.004):
    """Four walls around a rectangle, from z0 to z0+h (MuJoCo box geoms)."""
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hx, hy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
    zc = z0 + 0.5 * h
    hz = 0.5 * h
    out = []
    out.append(f'<geom type="box" pos="{x1 + t:.4f} {cy:.4f} {zc:.4f}" size="{t:.4f} {hy + t:.4f} {hz:.4f}"/>')
    out.append(f'<geom type="box" pos="{x0 - t:.4f} {cy:.4f} {zc:.4f}" size="{t:.4f} {hy + t:.4f} {hz:.4f}"/>')
    out.append(f'<geom type="box" pos="{cx:.4f} {y1 + t:.4f} {zc:.4f}" size="{hx + t:.4f} {t:.4f} {hz:.4f}"/>')
    out.append(f'<geom type="box" pos="{cx:.4f} {y0 - t:.4f} {zc:.4f}" size="{hx + t:.4f} {t:.4f} {hz:.4f}"/>')
    out.append(f'<geom type="box" pos="{cx:.4f} {cy:.4f} {z0 - t:.4f}" size="{hx:.4f} {hy:.4f} {t:.4f}"/>')
    return "".join(out)


def scoop_geoms(M, half, wall, lip):
    """Scoop = open-top pan in scoop-local frame: floor, back wall (-x), two side walls,
    and a lower front lip (+x) that the peas pour over."""
    hx, hy, hz = half
    t = 0.003
    g = []
    g.append(f'<geom type="box" pos="0 0 0" size="{hx} {hy} {t}"/>')
    g.append(f'<geom type="box" pos="{-hx} 0 {wall / 2}" size="{t} {hy} {wall / 2}"/>')
    g.append(f'<geom type="box" pos="0 {hy} {wall / 2}" size="{hx} {t} {wall / 2}"/>')
    g.append(f'<geom type="box" pos="0 {-hy} {wall / 2}" size="{hx} {t} {wall / 2}"/>')
    g.append(f'<geom type="box" pos="{hx} 0 {lip / 2}" size="{t} {hy} {lip / 2}"/>')
    return "".join(g)


def build_model(pile_xyz, prm):
    r = prm['pea_r']
    xml = [f'<mujoco><option timestep="{prm["dt"]}" gravity="0 0 -9.81" integrator="Euler" '
           'solver="CG" iterations="10"/>',
           '<default><geom solref="0.006 1" solimp="0.9 0.95 0.001" condim="6" '
           f'friction="{prm["friction"]} {prm["torsional"]} {prm["rolling"]}"/></default>',
           '<worldbody>',
           '<geom type="plane" size="2 2 0.1" friction="0.5 0.005 0.0005"/>']
    xml.append(wall_boxes('box', *BOX_RECT, prm['box_floor'], prm['box_wall_h']))
    xml.append(wall_boxes('tray', *TRAY_RECT, prm['tray_floor'], prm['tray_wall_h']))
    xml.append('<body name="scoop" mocap="true" pos="0 0 0.3">' + scoop_geoms(prm['scoop_M'],
               prm['scoop_half'], prm['scoop_wall'], prm['scoop_lip']) + '</body>')
    for i, (x, y, z) in enumerate(pile_xyz):
        xml.append(f'<body name="p{i}" pos="{x:.5f} {y:.5f} {z:.5f}"><freejoint/>'
                   f'<geom type="sphere" size="{r}" mass="{prm["pea_m"]}"/></body>')
    xml.append('</worldbody></mujoco>')
    return ''.join(xml)


def initial_pile(mask_peas, prm, Pm):
    """Peas on a grid over the visible pile footprint, stacked in layers."""
    pts = []
    ys, xs = np.nonzero(mask_peas)
    x0, x1 = BOX_RECT[0] + 0.012, BOX_RECT[1] - 0.012
    y0, y1 = BOX_RECT[2] + 0.012, BOX_RECT[3] - 0.012
    d = prm['pea_pitch']
    rng = np.random.default_rng(0)
    for gx in np.arange(x0, x1, d):
        for gy in np.arange(y0, y1, d):
            uv, _ = project(Pm, np.array([[gx, gy, 0.02]]))
            ui, vi = int(round(uv[0, 0])), int(round(uv[0, 1]))
            if 0 <= ui < 640 and 0 <= vi < 480 and mask_peas[vi, ui]:
                for k in range(prm['pile_layers']):
                    z = prm['box_floor'] + 0.006 + k * 2.0 * prm['pea_r'] * 1.05
                    pts.append((gx + rng.normal(0, 0.001), gy + rng.normal(0, 0.001), z))
    return pts


def simulate(pile_xyz, t, joints, prm, Pm):
    """Run the physics; return pea positions (n_frames, N, 3) at the frame times."""
    hand, Rhand = fk_all(joints)
    rot = Rot.from_matrix(Rhand)
    slerp = Slerp(t, rot)
    model = mujoco.MjModel.from_xml_string(build_model(pile_xyz, prm))
    data = mujoco.MjData(model)
    mocap = model.body('scoop').mocapid[0]
    off = np.array(prm['scoop_off'])
    M = np.array(prm['scoop_M'], float)

    def set_scoop(tau):
        tau = min(max(tau, t[0]), t[-1])
        h = np.array([np.interp(tau, t, hand[:, k]) for k in range(3)])
        R = slerp([tau]).as_matrix()[0]
        # scoop body: origin at the tool offset, axes rotated by M (column convention)
        Rs = R @ M
        pos = h + R @ off + np.array([0.0, 0.0, prm['scoop_dz']])
        data.mocap_pos[mocap] = pos
        q = Rot.from_matrix(Rs).as_quat()  # x,y,z,w
        data.mocap_quat[mocap] = [q[3], q[0], q[1], q[2]]

    n_pea = len(pile_xyz)
    body_ids = [model.body(f'p{i}').id for i in range(n_pea)]
    settle_steps = int(prm['settle'] / prm['dt'])
    set_scoop(t[0])
    for _ in range(settle_steps):
        mujoco.mj_step(model, data)
    out = np.zeros((len(t), n_pea, 3))
    steps_per_frame = int(round((t[1] - t[0]) / prm['dt']))
    tau = t[0]
    for k in range(len(t)):
        if k > 0:
            for _ in range(steps_per_frame):
                tau += prm['dt']
                set_scoop(tau)
                mujoco.mj_step(model, data)
        out[k] = data.xpos[body_ids]
    return out


def render_masks(pos, Pm, region, prm):
    """Visible-pea masks: disks of the drawn pea size in the image, restricted to region."""
    masks = np.zeros((len(pos), 480, 640), bool)
    for k in range(len(pos)):
        uv, dep = project(Pm, pos[k])
        ok = (dep > 0.05) & (uv[:, 0] > -20) & (uv[:, 0] < 660) & (uv[:, 1] > -20) & (uv[:, 1] < 500)
        rad = np.maximum(1.0, CAM_P[0] * prm['pea_vis_r'] / np.maximum(dep[ok], 0.05))
        m = np.zeros((480, 640), np.uint8)
        for (u, v), rr in zip(uv[ok], rad):
            cv2.circle(m, (int(round(u)), int(round(v))), int(round(rr)), 1, -1)
        masks[k] = (m > 0) & region
    return masks


PEA_BGR = np.array([120, 175, 205], float)   # dried peas, tan (BGR)
TABLE_BGR = (150, 165, 175)


def scoop_corners(k, hand, Rhand, prm):
    """World positions of the scoop's floor corners and wall tops at frame k (same pose as set_scoop)."""
    hx, hy, _ = prm['scoop_half']
    loc = np.array([[sx * hx, sy * hy, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, prm['scoop_wall'])])
    Rs = Rhand[k] @ np.array(prm['scoop_M'], float)
    origin = hand[k] + Rhand[k] @ np.array(prm['scoop_off']) + np.array([0.0, 0.0, prm['scoop_dz']])
    return origin + loc @ Rs.T


def draw_scoop(canvas, k, hand, Rhand, Pm, prm):
    uv, dep = project(Pm, scoop_corners(k, hand, Rhand, prm))
    if np.any(dep < 0.05):
        return
    hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
    cv2.fillConvexPoly(canvas, hull, (60, 64, 62), lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [hull], True, (25, 28, 26), 2, lineType=cv2.LINE_AA)


def draw_containers(canvas, Pm, prm):
    """Box and tray as open prisms (outer walls and floor), for the novel view."""
    spec = [(BOX_RECT, 0.0, prm['box_wall_h'], (225, 225, 225)),
            (TRAY_RECT, prm['tray_floor'], prm['tray_wall_h'], (50, 50, 190))]
    for rect, z0, h, col in spec:
        x0, x1, y0, y1 = rect
        base = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
        floor = np.c_[base, np.full(4, z0)]
        top = np.c_[base, np.full(4, z0 + h)]
        uv, _ = project(Pm, floor)
        cv2.fillConvexPoly(canvas, uv.astype(np.int32), tuple(int(c * 0.8) for c in col), lineType=cv2.LINE_AA)
        walls = []
        for i in range(4):
            j = (i + 1) % 4
            quad = np.array([floor[i], floor[j], top[j], top[i]])
            walls.append((project(Pm, quad)[1].mean(), quad))
        for _, quad in sorted(walls, key=lambda w: -w[0]):
            uv, _ = project(Pm, quad)
            cv2.fillConvexPoly(canvas, uv.astype(np.int32), col, lineType=cv2.LINE_AA)


def make_background(first, mask_peas):
    """First frame with the start peas inpainted (containers and robot stay), used as the camera background."""
    m = cv2.dilate(mask_peas.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    return cv2.inpaint(first, m, 5, cv2.INPAINT_TELEA)


def render_video(path, pos, hand, Rhand, Pm, f, bg, prm, containers):
    """Draw each frame: background, containers (novel view only), scoop, then the peas as small pea disks."""
    H, W = bg.shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (W, H))
    n = pos.shape[1]
    rng = np.random.default_rng(0)
    subs = rng.uniform(-0.6, 0.6, size=(n, 3, 2))
    shade = rng.uniform(0.85, 1.12, size=n)
    for k in range(len(pos)):
        canvas = bg.copy()
        if containers:
            draw_containers(canvas, Pm, prm)
        draw_scoop(canvas, k, hand, Rhand, Pm, prm)
        uv, dep = project(Pm, pos[k])
        r_img = f * prm['pea_vis_r'] / np.maximum(dep, 0.05)
        for c in np.argsort(-dep):
            if dep[c] < 0.05:
                continue
            u0, v0 = uv[c]
            r = max(1.0, r_img[c])
            if not (-r < u0 < W + r and -r < v0 < H + r):
                continue
            col = tuple(int(x) for x in np.clip(PEA_BGR * shade[c], 0, 255))
            for s in range(3):
                cu = int(round(u0 + subs[c, s, 0] * r * 1.5))
                cv_ = int(round(v0 + subs[c, s, 1] * r * 1.5))
                cv2.circle(canvas, (cu, cv_), max(1, int(round(0.6 * r))), col, -1, lineType=cv2.LINE_AA)
                cv2.circle(canvas, (cu, cv_), max(1, int(round(0.6 * r))), (40, 70, 90), 1, lineType=cv2.LINE_AA)
        vw.write(canvas)
    vw.release()


def novel_camera():
    """A viewpoint about 40 degrees from the recorded one, higher up and to the side."""
    T = np.array([0.40, 0.12, 0.05])
    az, el, d = np.radians(-35.0), np.radians(48.0), 1.05
    C = T + d * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return look_at_matrix(C, T, 330.0)


def look_at_matrix(C, T, f, cx=320.0, cy=240.0):
    z = T - C
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    Rc = np.stack([x, y, z])
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    return K @ np.c_[Rc, -Rc @ C]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('IN')
    ap.add_argument('OUT')
    ap.add_argument('--render', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.OUT, exist_ok=True)
    R = np.load(os.path.join(a.IN, 'robot.npz'))
    t = R['t'].astype(float)
    joints = R['joints'].astype(float)
    region = cv2.imread(os.path.join(a.IN, 'region.png'), 0) > 0
    mask_peas = cv2.imread(os.path.join(a.IN, 'mask_peas.png'), 0) > 0
    Pm = cam_matrix()
    prm = dict(P)
    pile = initial_pile(mask_peas, prm, Pm)
    pos = simulate(pile, t, joints, prm, Pm)
    masks = render_masks(pos, Pm, region, prm)
    np.savez_compressed(os.path.join(a.OUT, 'masks.npz'), peas=masks)
    tray_floor = prm['tray_floor']
    x0, x1, y0, y1 = TRAY_RECT
    inside = (pos[:, :, 0] > x0) & (pos[:, :, 0] < x1) & (pos[:, :, 1] > y0) & (pos[:, :, 1] < y1) \
        & (pos[:, :, 2] > tray_floor)
    grams = inside.sum(1) * prm['pea_m'] * 1000.0
    np.savez(os.path.join(a.OUT, 'scale.npz'), grams=grams)
    if a.render:
        hand, Rhand = fk_all(joints)
        first = cv2.imread(os.path.join(a.IN, 'first.png'), cv2.IMREAD_COLOR)
        bg = make_background(first, mask_peas)
        render_video(os.path.join(a.OUT, 'camera.mp4'), pos, hand, Rhand, Pm, CAM_P[0], bg, prm, False)
        novel_bg = np.full(first.shape, TABLE_BGR, np.uint8)
        Pn = novel_camera()
        render_video(os.path.join(a.OUT, 'novel.mp4'), pos, hand, Rhand, Pn, 330.0, novel_bg, prm, True)


if __name__ == '__main__':
    main()
