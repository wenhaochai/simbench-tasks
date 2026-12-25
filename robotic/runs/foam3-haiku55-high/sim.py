"""Foam-box simulator.

A rigid foam body (a base slab plus a wall along one edge) lies on a table. Two mocap fingers
follow the recorded hand paths of the two arms; the box moves only through contact, friction and
gravity, simulated with MuJoCo. The start pose is fitted to the first-frame mask.

Usage: python sim.py IN OUT [--render]
IN has first.png, mask_foam.png, robot.npz. OUT gets masks.npz (+ camera.mp4, novel.mp4 with --render).
"""
import sys, os
import numpy as np
import cv2
import mujoco
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import minimize

# ---- scene constants, fitted on the dev videos (camera, arm bases, fingertip offsets) ----
CAL_F = 211.014943
CAM_RV = [2.443465, 0.061741, 0.038224]      # camera rotation (rotvec), world -> camera
CAM_T = [-0.042727, 0.09847, 0.814164]       # camera translation (principal point = image centre)
BASE_L = [-0.388249, -0.201582, 0.0, 0.006795]   # left arm base: x, y, z, yaw (world frame, z up)
BASE_R = [0.596307, -0.136454, 0.0, 3.24963]     # right arm base
TIP_L = [-0.017197, 0.015934, -0.011293]     # fingertip point in the hand frame (left)
TIP_R = [0.074092, -0.002179, 0.032795]      # fingertip point in the hand frame (right)

# ---- foam and contact (fitted) ----
LX, LY, LZ = 0.332799, 0.312728, 0.126755    # base slab, m
WY, WZ = 0.099861, 0.027337                  # wall along +y: thickness and height above the slab
MU = 0.806984                                # friction (foam on table and on fingers)
MASS = 0.05                                  # foam mass, kg (fitted, at the lower bound)
FINGER_R = 0.005963                          # finger contact radius, m
BZ_L, BZ_R = -0.029644, -0.018376            # height offsets of the arm bases, m
DT = 0.002
STEPS = 50                                   # substeps per 0.1 s frame

W, H = 640, 480


class Camera:
    def __init__(self, f, cx, cy, rv, t):
        self.f, self.cx, self.cy = f, cx, cy
        self.R = Rot.from_rotvec(rv).as_matrix()
        self.t = np.asarray(t, float)

    def project(self, P):
        Xc = P @ self.R.T + self.t
        z = Xc[..., 2]
        return np.stack([self.f * Xc[..., 0] / z + self.cx, self.f * Xc[..., 1] / z + self.cy], -1), z


def base_world(b, h):
    c, s = np.cos(b[3]), np.sin(b[3])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return h @ R.T + np.asarray(b[:3])


def pieces():
    """Box pieces in the body frame (origin at the slab centre): (offset, half-size)."""
    return [((0, 0, 0), (LX / 2, LY / 2, LZ / 2)),
            ((0, LY / 2 - WY / 2, LZ / 2 + WZ / 2), (LX / 2, WY / 2, WZ / 2))]


def box_corners(size, off):
    sx, sy, sz = size
    C = np.array([[a * sx, b * sy, c * sz] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    return C + np.asarray(off)


def hull_mask(polys):
    m = np.zeros((H, W), np.uint8)
    for p in polys:
        h = cv2.convexHull(p.astype(np.float32)).reshape(-1, 2)
        cv2.fillConvexPoly(m, np.round(h * 16).astype(np.int32), 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def body_polys(cam, pose, tf=None):
    """Projected convex outline of each piece for one body pose; None if behind the camera."""
    R = Rot.from_quat([pose[4], pose[5], pose[6], pose[3]]).as_matrix()
    polys = []
    for off, sz in pieces():
        C = box_corners(sz, off) @ R.T + pose[:3]
        if tf is not None:
            C = tf(C)
        q, z = cam.project(C)
        if np.any(z <= 0.05):
            return None
        polys.append(q)
    return polys


def build_xml():
    vols = [8 * s[0] * s[1] * s[2] for _, s in pieces()]
    V = sum(vols)
    geoms = ''
    for i, ((off, sz), v) in enumerate(zip(pieces(), vols)):
        geoms += (f'<geom name="foam{i}" type="box" size="{sz[0]:.6f} {sz[1]:.6f} {sz[2]:.6f}" '
                  f'pos="{off[0]:.6f} {off[1]:.6f} {off[2]:.6f}" mass="{MASS * v / V:.6f}" '
                  f'friction="{MU} 0.02 0.002" condim="3"/>\n')
    return f'''<mujoco>
<option timestep="{DT}" gravity="0 0 -9.81" cone="elliptic" impratio="1" iterations="50"/>
<default><geom solref="0.02 1" solimp="0.9 0.95 0.001"/></default>
<worldbody>
<geom name="table" type="plane" size="3 3 0.1" friction="{MU} 0.02 0.002" condim="3"/>
<body name="f0" mocap="true" pos="0 0 -1"><geom type="sphere" size="{FINGER_R:.6f}" friction="{MU} 0.02 0.002" contype="1" conaffinity="1"/></body>
<body name="f1" mocap="true" pos="0 0 -1"><geom type="sphere" size="{FINGER_R:.6f}" friction="{MU} 0.02 0.002" contype="1" conaffinity="1"/></body>
<body name="foam" pos="0 0 {LZ / 2:.6f}">
<freejoint name="foamjoint"/>
{geoms}</body>
</worldbody>
</mujoco>'''


def run_sim(fingers, init_pose):
    """fingers: (N,2,3) world positions of the two fingertips at each frame; init_pose (7,)."""
    model = mujoco.MjModel.from_xml_string(build_xml())
    data = mujoco.MjData(model)
    mids = [model.body('f0').mocapid[0], model.body('f1').mocapid[0]]
    data.qpos[:7] = init_pose
    mujoco.mj_forward(model, data)
    N = len(fingers)
    poses = np.zeros((N, 7))
    for k in range(N):
        for j in range(2):
            data.mocap_pos[mids[j]] = fingers[k, j]
        poses[k] = data.qpos[:7]
        if k == N - 1:
            break
        d = (fingers[k + 1] - fingers[k]) / STEPS
        for s in range(STEPS):
            for j in range(2):
                data.mocap_pos[mids[j]] = fingers[k, j] + d[j] * (s + 1)
            mujoco.mj_step(model, data)
    return poses


def fingertips(robot):
    hL = robot['hand_left'] + np.einsum('nij,j->ni', robot['hand_rot_left'], np.array(TIP_L))
    hR = robot['hand_right'] + np.einsum('nij,j->ni', robot['hand_rot_right'], np.array(TIP_R))
    bl = np.array(BASE_L, float); bl[2] = BZ_L
    br = np.array(BASE_R, float); br[2] = BZ_R
    return np.stack([base_world(bl, hL), base_world(br, hR)], 1)


def pose_of(xy, yaw, h):
    q = Rot.from_euler('z', yaw).as_quat()
    return np.array([xy[0], xy[1], h, q[3], q[0], q[1], q[2]])


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def camera():
    return Camera(CAL_F, W / 2, H / 2, CAM_RV, CAM_T)


def fit_first_frame(cam, mask):
    """Start pose (x, y, yaw) that best matches the first-frame foam mask."""
    h = LZ / 2
    if mask.any():
        ys, xs = np.nonzero(mask)
        u, v = xs.mean(), ys.mean()
    else:  # no foam visible: start at the centre of the table
        u, v = cam.cx, cam.cy
    C = -cam.R.T @ cam.t
    d = cam.R.T @ np.array([(u - cam.cx) / cam.f, (v - cam.cy) / cam.f, 1.0])
    s = (h - C[2]) / d[2]
    q0 = C + s * d

    def mask_of(p):
        polys = body_polys(cam, pose_of(p[:2], p[2], h))
        return hull_mask(polys) if polys is not None else np.zeros((H, W), bool)

    best = (-1, None)
    for yaw in np.deg2rad(np.arange(0, 360, 10)):
        sc = iou(mask_of(np.array([q0[0], q0[1], yaw])), mask)
        if sc > best[0]:
            best = (sc, np.array([q0[0], q0[1], yaw]))
    r = minimize(lambda p: -iou(mask_of(p), mask), best[1], method='Nelder-Mead',
                 options=dict(maxfev=200, xatol=1e-4, fatol=1e-5))
    return r.x


def simulate(first_mask, robot):
    cam = camera()
    init_xy = fit_first_frame(cam, first_mask)
    init = pose_of(init_xy[:2], init_xy[2], LZ / 2)
    fingers = fingertips(robot)
    poses = run_sim(fingers, init)
    if not np.all(np.isfinite(poses)):
        raise RuntimeError('simulation diverged')
    return cam, poses, fingers


def masks_from_poses(cam, poses):
    out = np.zeros((len(poses), H, W), bool)
    for k, p in enumerate(poses):
        polys = body_polys(cam, p)
        if polys is not None:
            out[k] = hull_mask(polys)
    return out


def render_videos(first_bgr, first_mask, cam, poses, fingers, out_dir):
    fps = 10
    m8 = cv2.dilate(first_mask.astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
    bg = cv2.inpaint(first_bgr, m8, 5, cv2.INPAINT_TELEA)

    def frames_for(cam_, tf, background):
        out = []
        for k, p in enumerate(poses):
            im = background.copy()
            polys = body_polys(cam_, p, tf)
            if polys is not None:
                for poly in polys:
                    hpts = cv2.convexHull(poly.astype(np.float32)).reshape(-1, 2)
                    hpts = np.round(hpts).astype(np.int32)
                    cv2.fillConvexPoly(im, hpts, (235, 235, 235), lineType=cv2.LINE_AA)
                    cv2.polylines(im, [hpts], True, (150, 150, 150), 1, cv2.LINE_AA)
            for j in range(2):
                P = fingers[k, j][None]
                if tf is not None:
                    P = tf(P)
                q, _ = cam_.project(P)
                cv2.circle(im, (int(q[0, 0]), int(q[0, 1])), 6, (30, 30, 30), -1, cv2.LINE_AA)
            out.append(im)
        return out

    def write(name, frames):
        vw = cv2.VideoWriter(os.path.join(out_dir, name), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
        for f in frames:
            vw.write(f)
        vw.release()

    write('camera.mp4', frames_for(cam, None, bg))
    # novel viewpoint: the same scene turned 35 degrees about a vertical axis through the table centre
    Rz = Rot.from_euler('z', np.deg2rad(35)).as_matrix()
    tf = lambda P: P @ Rz.T
    plain = np.full((H, W, 3), 40, np.uint8)
    write('novel.mp4', frames_for(cam, tf, plain))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    inp, out = args[0], args[1]
    os.makedirs(out, exist_ok=True)
    first_bgr = cv2.imread(os.path.join(inp, 'first.png'))
    first_mask = cv2.imread(os.path.join(inp, 'mask_foam.png'), 0) > 0
    robot = dict(np.load(os.path.join(inp, 'robot.npz')))
    cam, poses, fingers = simulate(first_mask, robot)
    masks = masks_from_poses(cam, poses)
    np.savez_compressed(os.path.join(out, 'masks.npz'), foam=masks)
    if render:
        render_videos(first_bgr, first_mask, cam, poses, fingers, out)


if __name__ == '__main__':
    main()
