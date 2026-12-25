"""Rope simulator for the SO-100 pick-and-place scene.

python sim.py IN OUT [--render]

IN : first.png, mask_rope.png, robot.npz (t, joints, gripper, hand)
OUT: masks.npz (rope, bool [len(t),480,640]); with --render also camera.mp4 and novel.mp4

Physics: the rope is a chain of capsules (MuJoCo, ball joints) lying on the table plane
z=0 of the arm base frame. The rope is placed by back-projecting its first-frame mask onto
the table with a fixed camera. The gripper is a dynamic hand (x, y, z, yaw joints driven by
position servos toward the recorded hand path) carrying two jaw plates on slide joints driven
by position servos toward the recorded gripper opening. The rope moves only by contact and
friction with the table, the jaws and itself.
"""
import argparse
import os
import sys

import numpy as np
import cv2
import mujoco
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation as R

# ---- calibration (fitted once on the dev videos; fixed camera, fixed robot base) ----
CAM_RV = [1.8289654093682575, -1.0826862887430826, 0.7575036343819791]
CAM_T = [-0.22663275454967227, -0.06848285380037285, 0.4496481257033499]
CAM_F = 661.2994969453077
CAM_CX = 320.0
CAM_CY = 240.0
HAND_AFFINE = [[0.7679666560590577, -0.027648427276717496, -0.030428602215955596],
               [-0.08870463890324333, 0.9027946633330235, -0.03654133121803227]]

# ---- physical parameters ----
RADIUS = 0.003          # rope radius, m
SEG_LEN = 0.008         # rope segment length, m
ROPE_RHO = 0.012        # rope mass per length, kg/m
MU_ROPE = 0.6
MU_TABLE = 0.6
MU_JAW = 1.5
JAW_LEN = 0.015         # half length of a jaw plate, m
JAW_HH = 0.0135         # half height of a jaw plate (tips at table), m
JAW_G0 = 0.0015         # plate half thickness, m
JAW_G1 = 0.000375       # plate centre distance per gripper unit, m
SQUEEZE = 8.0           # gripper units the servo commands beyond the recorded opening
JAW_KP = 3000.0
JAW_FORCE = 5.0
HAND_KP = 2000.0
HAND_DAMP = 20.0
HAND_MASS = 0.05
YAW_KP = 200.0
HAND_ZMIN = 0.0135
DT = 0.001
SETTLE = 0.5


def centre_path(mask):
    """Centreline of the largest connected blob of the rope mask, as image pixels (N,2)."""
    m = mask.astype(bool)
    n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    sizes = [(lab == k).sum() for k in range(1, n)]
    comp = lab == (1 + int(np.argmax(sizes)))
    dt = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.nonzero(comp)
    N = len(ys)
    idx = -np.ones(comp.shape, int)
    idx[ys, xs] = np.arange(N)
    rows, cols, w = [], [], []
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        y2 = ys + dy
        x2 = xs + dx
        ok = (y2 >= 0) & (y2 < comp.shape[0]) & (x2 >= 0) & (x2 < comp.shape[1])
        j = np.full(N, -1)
        j[ok] = idx[y2[ok], x2[ok]]
        good = j >= 0
        a = np.nonzero(good)[0]
        b = j[good]
        wt = np.sqrt(dx * dx + dy * dy) * (1 + 4.0 / (1 + dt[ys[a], xs[a]]) + 4.0 / (1 + dt[ys[b], xs[b]]))
        rows += list(a)
        cols += list(b)
        w += list(wt)
    G = coo_matrix((w, (rows, cols)), shape=(N, N)).tocsr()
    G = G + G.T
    d0 = dijkstra(G, indices=0)
    a = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
    da, pred = dijkstra(G, indices=a, return_predecessors=True)
    b = int(np.argmax(np.where(np.isfinite(da), da, -1)))
    path = [b]
    while pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    return np.c_[xs[path], ys[path]].astype(float)


class Camera:
    def __init__(self, rv, t, f, cx=CAM_CX, cy=CAM_CY):
        self.Rm = R.from_rotvec(np.asarray(rv, float)).as_matrix()
        self.t = np.asarray(t, float)
        self.f = float(f)
        self.cx = cx
        self.cy = cy
        self.C = -self.Rm.T @ self.t

    def ray_plane(self, uv, z):
        d = np.c_[(uv[:, 0] - self.cx) / self.f, (uv[:, 1] - self.cy) / self.f, np.ones(len(uv))] @ self.Rm
        s = (z - self.C[2]) / d[:, 2]
        return self.C[None] + s[:, None] * d

    def project(self, X):
        Xc = X @ self.Rm.T + self.t
        return np.c_[self.f * Xc[:, 0] / Xc[:, 2] + self.cx, self.f * Xc[:, 1] / Xc[:, 2] + self.cy], Xc[:, 2]


def resample(P, n_seg):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.linspace(0, d[-1], n_seg + 1)
    return np.c_[np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1]), np.interp(s, d, P[:, 2])]


def rope_nodes(mask, cam):
    path = centre_path(mask)
    if len(path) > 11:
        k = 5
        pad = np.r_[np.repeat(path[:1], k, 0), path, np.repeat(path[-1:], k, 0)]
        ker = np.ones(2 * k + 1) / (2 * k + 1)
        path = np.c_[np.convolve(pad[:, 0], ker, 'valid'), np.convolve(pad[:, 1], ker, 'valid')]
    W = cam.ray_plane(path, RADIUS)
    L = float(np.sum(np.linalg.norm(np.diff(W, axis=0), axis=1)))
    n = max(4, int(round(L / SEG_LEN)))
    return resample(W, n), L


def build_model(nodes):
    n = len(nodes) - 1
    seg = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    parts = []
    for i in range(n):
        if i == 0:
            p0 = nodes[0]
            parts.append(f'<body name="r0" pos="{p0[0]:.6f} {p0[1]:.6f} {p0[2]:.6f}"><freejoint/>')
        else:
            d = nodes[i] - nodes[i - 1]
            parts.append(f'<body name="r{i}" pos="{d[0]:.6f} {d[1]:.6f} {d[2]:.6f}">'
                         f'<joint type="ball" damping="0.002" stiffness="0"/>')
        d = nodes[i + 1] - nodes[i]
        parts.append(f'<geom type="capsule" fromto="0 0 0 {d[0]:.6f} {d[1]:.6f} {d[2]:.6f}" size="{RADIUS}" '
                     f'mass="{ROPE_RHO * seg[i]:.8f}" friction="{MU_ROPE} 0.002 0.0005" condim="3" '
                     f'solref="0.004 1" solimp="0.9 0.95 0.001"/>')
    parts.append('</body>' * n)
    rope_xml = ''.join(parts)
    xml = f'''<mujoco>
<option timestep="{DT}" iterations="100" cone="elliptic" impratio="10" integrator="implicitfast"/>
<worldbody>
<geom name="table" type="plane" size="2 2 0.1" pos="0 0 0" friction="{MU_TABLE} 0.002 0.0005" condim="3" solref="0.004 1"/>
{rope_xml}
<body name="hand" pos="0 0 0">
  <joint name="hx" type="slide" axis="1 0 0" damping="{HAND_DAMP}"/>
  <joint name="hy" type="slide" axis="0 1 0" damping="{HAND_DAMP}"/>
  <joint name="hz" type="slide" axis="0 0 1" damping="{HAND_DAMP}"/>
  <joint name="hyaw" type="hinge" axis="0 0 1" damping="0.5"/>
  <geom type="sphere" size="0.003" mass="{HAND_MASS}" contype="0" conaffinity="0" rgba="0 0 0 0"/>
  <body name="jawL" pos="0 0.03 0">
    <joint name="jL" type="slide" axis="0 -1 0" range="0 0.06" damping="1"/>
    <geom type="box" size="{JAW_LEN} 0.0015 {JAW_HH}" friction="{MU_JAW} 0.002 0.0005" condim="3" solref="0.004 1" mass="0.005" rgba="0.2 0.8 0.2 1"/>
  </body>
  <body name="jawR" pos="0 -0.03 0">
    <joint name="jR" type="slide" axis="0 1 0" range="0 0.06" damping="1"/>
    <geom type="box" size="{JAW_LEN} 0.0015 {JAW_HH}" friction="{MU_JAW} 0.002 0.0005" condim="3" solref="0.004 1" mass="0.005" rgba="0.2 0.8 0.2 1"/>
  </body>
</body>
</worldbody>
<actuator>
  <position name="ax" joint="hx" kp="{HAND_KP}" forcerange="-30 30"/>
  <position name="ay" joint="hy" kp="{HAND_KP}" forcerange="-30 30"/>
  <position name="az" joint="hz" kp="{HAND_KP}" forcerange="-30 30"/>
  <position name="ayaw" joint="hyaw" kp="{YAW_KP}" forcerange="-3 3"/>
  <position name="aL" joint="jL" kp="{JAW_KP}" forcerange="-{JAW_FORCE} {JAW_FORCE}" ctrlrange="0 0.06"/>
  <position name="aR" joint="jR" kp="{JAW_KP}" forcerange="-{JAW_FORCE} {JAW_FORCE}" ctrlrange="0 0.06"/>
</actuator>
</mujoco>'''
    return xml, n


def jaw_centre(gv):
    """Distance of each jaw plate centre from the hand centre for recorded opening gv."""
    gv_cmd = max(gv - SQUEEZE, 0.0)
    return JAW_G0 + JAW_G1 * gv_cmd


def hand_path(robot):
    """Hand targets (world, m) and yaw angle of the closing axis, from the robot log."""
    hand = np.asarray(robot['hand'], float)
    A = np.asarray(HAND_AFFINE, float)
    H = hand.copy()
    H[:, :2] = hand[:, :2] @ A[:, :2].T + A[:, 2][None]
    H[:, 2] = np.maximum(H[:, 2], HAND_ZMIN)
    phi = np.unwrap(np.arctan2(H[:, 1], H[:, 0]))
    theta = phi - np.pi / 2
    return H, theta


def simulate(mask_first, robot, cam, want_render=False, record=None):
    """Run the simulation. Returns rope masks (T,480,640) bool and, optionally, per-frame geometry."""
    nodes, L = rope_nodes(mask_first, cam)
    xml, n = build_model(nodes)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    tt = np.asarray(robot['t'], float)
    grip = np.asarray(robot['gripper'], float)
    T = len(tt)
    H, theta = hand_path(robot)
    G = np.array([jaw_centre(g) for g in grip])
    q = {nm: model.joint(nm).qposadr[0] for nm in ['hx', 'hy', 'hz', 'hyaw', 'jL', 'jR']}

    def targets(t):
        h = np.array([np.interp(t, tt, H[:, k]) for k in range(3)])
        return h, np.interp(t, tt, theta), np.interp(t, tt, G)

    h0, th0, g0 = targets(0.0)
    data.qpos[q['hx']], data.qpos[q['hy']], data.qpos[q['hz']] = h0
    data.qpos[q['hyaw']] = th0
    data.qpos[q['jL']] = 0.03 - g0
    data.qpos[q['jR']] = 0.03 - g0
    mujoco.mj_forward(model, data)

    def set_ctrl(t):
        h, th, g = targets(t)
        data.ctrl[0:3] = h
        data.ctrl[3] = th
        data.ctrl[4] = 0.03 - g
        data.ctrl[5] = 0.03 - g

    rope_geoms = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE]

    def rope_segments():
        segs = []
        for g in rope_geoms:
            c = data.geom_xpos[g]
            ax = data.geom_xmat[g].reshape(3, 3)[:, 2]
            half = model.geom_size[g][1]
            segs.append((c - half * ax, c + half * ax))
        return segs

    def jaw_boxes():
        out = []
        for name in ['jawL', 'jawR']:
            b = model.body(name).id
            out.append((data.xpos[b].copy(), data.xmat[b].reshape(3, 3).copy()))
        return out

    def render_mask(segs):
        m = np.zeros((480, 640), np.uint8)
        if not segs:
            return m.astype(bool)
        A = np.array([s[0] for s in segs])
        B = np.array([s[1] for s in segs])
        pa, za = cam.project(A)
        pb, zb = cam.project(B)
        zm = (za + zb) / 2
        th_ = np.maximum(1, np.round(2 * RADIUS * cam.f / zm)).astype(int)
        for k in range(len(segs)):
            cv2.line(m, tuple(int(v) for v in np.round(pa[k])), tuple(int(v) for v in np.round(pb[k])), 1, int(th_[k]))
        return m.astype(bool)

    masks = np.zeros((T, 480, 640), bool)
    masks[0] = render_mask(rope_segments())
    set_ctrl(0.0)
    for _ in range(int(SETTLE / DT)):
        mujoco.mj_step(model, data)
    steps = int(round(0.1 / DT))
    frames_geom = [None] * T
    frames_geom[0] = (rope_segments(), jaw_boxes())
    for k in range(1, T):
        t0 = tt[k - 1]
        for s in range(steps):
            set_ctrl(t0 + s * DT)
            mujoco.mj_step(model, data)
        masks[k] = render_mask(rope_segments())
        if want_render:
            frames_geom[k] = (rope_segments(), jaw_boxes())
    return masks, frames_geom, dict(L=L, n=n)


# ---------------- rendering ----------------

def draw_scene(img, cam, segs, jaws, rope_color, jaw_color, base_thick=True):
    """Draw rope capsules and jaw plates onto img (BGR)."""
    if segs:
        A = np.array([s[0] for s in segs])
        B = np.array([s[1] for s in segs])
        pa, za = cam.project(A)
        pb, zb = cam.project(B)
        zm = (za + zb) / 2
        th_ = np.maximum(1, np.round(2 * RADIUS * cam.f / zm)).astype(int)
        for k in range(len(segs)):
            p1 = tuple(int(v) for v in np.round(pa[k]))
            p2 = tuple(int(v) for v in np.round(pb[k]))
            cv2.line(img, p1, p2, rope_color, int(th_[k]), lineType=cv2.LINE_AA)
    for c, Rm in jaws:
        hx, hy, hz = JAW_LEN, 0.0015, JAW_HH
        corners = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    corners.append(c + Rm @ np.array([sx * hx, sy * hy, sz * hz]))
        pts, zz = cam.project(np.array(corners))
        if np.all(zz > 0.05):
            hull = cv2.convexHull(pts.astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(img, hull, jaw_color)
    return img


def draw_arm(img, cam, mid, color):
    """Schematic arm for the picture only: base -> elbow -> gripper, drawn as a thick line."""
    base = np.array([0.0, 0.0, 0.03])
    elbow = np.array([0.5 * mid[0], 0.5 * mid[1], 0.13])
    pts, z = cam.project(np.array([base, elbow, mid]))
    if np.all(z > 0.05):
        p = [tuple(int(v) for v in q) for q in np.round(pts)]
        cv2.line(img, p[0], p[1], color, 14, lineType=cv2.LINE_AA)
        cv2.line(img, p[1], p[2], color, 12, lineType=cv2.LINE_AA)


def render_videos(out_dir, first_bgr, mask_first, frames_geom, cam):
    fps = 10
    h, w = 480, 640
    # camera.mp4: the recorded view; background is the first frame with the rope removed
    grow = cv2.dilate(mask_first.astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
    bg = cv2.inpaint(first_bgr, grow, 5, cv2.INPAINT_TELEA)
    vw = cv2.VideoWriter(os.path.join(out_dir, 'camera.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for fg in frames_geom:
        img = bg.copy()
        segs, jaws = fg
        draw_scene(img, cam, segs, jaws, rope_color=(150, 225, 240), jaw_color=(225, 225, 225))
        vw.write(img)
    vw.release()
    # novel.mp4: same motion seen from a different viewpoint above and to the side
    ncam = novel_camera()
    vw = cv2.VideoWriter(os.path.join(out_dir, 'novel.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for fg in frames_geom:
        img = np.full((h, w, 3), 205, np.uint8)
        draw_grid(img, ncam)
        segs, jaws = fg
        mid = (jaws[0][0] + jaws[1][0]) / 2
        draw_arm(img, ncam, mid, (150, 150, 150))
        draw_scene(img, ncam, segs, jaws, rope_color=(60, 170, 200), jaw_color=(60, 60, 60))
        vw.write(img)
    vw.release()


def novel_camera():
    """A camera above the table looking down obliquely from the other side."""
    target = np.array([0.0, -0.2, 0.0])
    eye = np.array([-0.22, -0.42, 0.42])
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    Rm = np.array([right, down, fwd])          # rows: camera x (right), y (down), z (forward)
    rv = R.from_matrix(Rm).as_rotvec()
    t = -Rm @ eye
    return Camera(rv, t, 560.0)


def draw_grid(img, cam):
    for x in np.arange(-0.4, 0.41, 0.1):
        p = cam.project(np.array([[x, -0.6, 0.0], [x, 0.2, 0.0]]))[0]
        cv2.line(img, tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1]), (185, 185, 185), 1)
    for y in np.arange(-0.6, 0.21, 0.1):
        p = cam.project(np.array([[-0.4, y, 0.0], [0.4, y, 0.0]]))[0]
        cv2.line(img, tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1]), (185, 185, 185), 1)


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--render', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    first_bgr = cv2.imread(os.path.join(a.inp, 'first.png'))
    mask_first = cv2.imread(os.path.join(a.inp, 'mask_rope.png'), 0) > 0
    robot = dict(np.load(os.path.join(a.inp, 'robot.npz')))
    T = len(robot['t'])
    cam = Camera(CAM_RV, CAM_T, CAM_F)
    try:
        masks, frames_geom, info = simulate(mask_first, robot, cam, want_render=a.render)
    except Exception as ex:  # fall back to a rope that stays where it is
        sys.stderr.write(f'simulation failed: {ex}\n')
        masks = np.repeat(mask_first[None], T, 0)
        frames_geom = None
    np.savez_compressed(os.path.join(a.out, 'masks.npz'), rope=masks.astype(bool))
    if a.render and frames_geom is not None:
        render_videos(a.out, first_bgr, mask_first, frames_geom, cam)


if __name__ == '__main__':
    main()
