"""Physics simulator of the green-mug scene (UR5 takes the mug and hangs it on a tree).

Usage: python sim.py IN OUT [--render]
IN has first.png, mask_mug.png, robot.npz. OUT gets masks.npz, and with --render camera.mp4, novel.mp4.

Model (see NOTES.md)
- Camera: fixed 3x4 projection camera.npy (fitted on the dev videos from the carried mug).
- World = arm base frame, table at z = 0. Hand flange pose from robot.npz.
- Gripper: two pads, each a dynamic box welded to a mocap target. The targets sit at the grasp
  point hand + K_GRASP * tool_z, separated along the tool y axis. The gap follows the recorded
  gripper value. Pads only touch the mug; the mug moves only through contact, friction, gravity.
- Mug: rigid body (cylinder + C-shaped handle) on a table. Start x, y at the grasp point (the
  robot closes on the mug there), start yaw fitted to the first mask.
- Tree: one fixed peg (the branch the handle hangs on), at a position fitted on dev videos 1 and 3.
- The silhouette is the projected convex hull of the mug's keypoints (cylinder rims, handle corners).
"""
import sys, os
import numpy as np, cv2
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
P = np.load(os.path.join(HERE, 'camera.npy'))
K_GRASP = 0.175                       # grasp point distance along tool z from the flange (fitted)
R_MUG, H_MUG = 0.05, 0.11             # mug radius and height (metres)
MASS = 0.25
MU = 0.9
DT = 0.002
SUB = 50                              # physics steps per video frame (10 fps)
PAD_HALF = (0.010, 0.05, 0.07)       # pad half sizes: lateral (y), along x, along z
PAD_MASS = 0.05
PAD_FRIC = 1.2
CLOSE_PEN = 0.008                      # pinch depth of the closed pads into the mug (m)
WELD_SOLREF = "0.005 1"
NSEG = 24
PEG_RADIUS = 0.006
PEG_HALF_LEN = 0.03
# branches of the tree, as (hook point, mug yaw when hung); fitted on dev
PEGS = [(np.array([-0.48, -0.14, 0.20]), 0.0)]
ZC_START = H_MUG / 2 + 0.002


def proj(X, Pm=None):
    Pm = P if Pm is None else Pm
    X = np.atleast_2d(X)
    h = np.c_[X, np.ones(len(X))] @ Pm.T
    return h[:, :2] / h[:, 2:]


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def handle_boxes():
    """C-shaped handle on the +x side: top bar, bottom bar, outer bar. Hole centre at x = R + 0.02."""
    hz = H_MUG * 0.33
    return [((R_MUG + 0.02, 0.0, hz), (0.02, 0.006, 0.006)),
            ((R_MUG + 0.02, 0.0, -hz), (0.02, 0.006, 0.006)),
            ((R_MUG + 0.04, 0.0, 0.0), (0.006, 0.006, hz))]


def box_corners(c, h):
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                out.append(np.array(c) + np.array([sx * h[0], sy * h[1], sz * h[2]]))
    return out


def keypoints_local():
    a = np.linspace(0, 2 * np.pi, NSEG, endpoint=False)
    pts = []
    for z in (-H_MUG / 2, H_MUG / 2):
        pts += [[R_MUG * np.cos(t), R_MUG * np.sin(t), z] for t in a]
    for c, h in handle_boxes():
        pts += box_corners(c, h)
    return np.array(pts)


KP = keypoints_local()


def hull_mask(pos, Rm, Pm=None, shape=(360, 640)):
    W = pos[None] + KP @ Rm.T
    uv = np.round(proj(W, Pm)).astype(np.int32)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [cv2.convexHull(uv)], 1)
    return m > 0


def build_xml(mug_xy, yaw):
    pad = f"{PAD_HALF[1]} {PAD_HALF[0]} {PAD_HALF[2]}"
    hb = ''
    for i, (c, h) in enumerate(handle_boxes()):
        hb += (f'      <geom name="mug_handle{i}" type="box" size="{h[0]} {h[1]} {h[2]}" '
               f'pos="{c[0]} {c[1]} {c[2]}" mass="0.01" rgba="0.3 0.8 0.3 1" contype="2" '
               f'conaffinity="3" friction="{MU} 0.01 0.001"/>\n')
    pegs = ''
    for k, (pc, pyaw) in enumerate(PEGS):
        d = rot_z(pyaw) @ np.array([0.0, 1.0, 0.0])   # peg axis = handle-plane normal
        a = pc - PEG_HALF_LEN * d
        b = pc + PEG_HALF_LEN * d
        pegs += (f'    <geom name="peg{k}" type="capsule" fromto="{a[0]} {a[1]} {a[2]} {b[0]} {b[1]} {b[2]}" '
                 f'size="{PEG_RADIUS}" contype="1" conaffinity="2" friction="{MU} 0.01 0.001"/>\n')
    return f"""
<mujoco model="mug_scene">
  <option timestep="{DT}" gravity="0 0 -9.81" integrator="Euler" cone="pyramidal" impratio="1"/>
  <default>
    <geom condim="3" friction="{MU} 0.01 0.001" solref="0.005 1" solimp="0.9 0.95 0.001"/>
  </default>
  <worldbody>
    <geom name="table" type="plane" size="3 3 0.1" pos="0 0 0" friction="{MU} 0.01 0.001" contype="1" conaffinity="1"/>
{pegs}    <body name="mA" mocap="true" pos="0 0 1"/>
    <body name="mB" mocap="true" pos="0 0 1"/>
    <body name="padA" pos="0 0 1">
      <freejoint/>
      <geom type="box" mass="{PAD_MASS}" size="{pad}" rgba="0.3 0.3 0.3 1" contype="2" conaffinity="2" friction="{PAD_FRIC} 0.01 0.001"/>
    </body>
    <body name="padB" pos="0 0 1">
      <freejoint/>
      <geom type="box" mass="{PAD_MASS}" size="{pad}" rgba="0.3 0.3 0.3 1" contype="2" conaffinity="2" friction="{PAD_FRIC} 0.01 0.001"/>
    </body>
    <body name="mug" pos="{mug_xy[0]} {mug_xy[1]} {ZC_START}" euler="0 0 {np.degrees(yaw)}">
      <freejoint name="mug_free"/>
      <geom name="mug_body" type="cylinder" size="{R_MUG} {H_MUG/2}" mass="{MASS}" rgba="0.3 0.8 0.3 1" contype="2" conaffinity="3" friction="{MU} 0.01 0.001"/>
{hb}    </body>
  </worldbody>
  <equality>
    <weld body1="mA" body2="padA" solref="{WELD_SOLREF}"/>
    <weld body1="mB" body2="padB" solref="{WELD_SOLREF}"/>
  </equality>
</mujoco>
"""


def gap_of(g):
    """Pad centre distance from the grasp point: closed pinches the mug, open is wide."""
    closed = R_MUG + CLOSE_PEN      # pad centre distance: inner faces this far into the mug
    opn = 0.075
    return closed + (opn - closed) * np.clip(g / 0.11, 0, 1)


def run(mug_xy, yaw, robot):
    """Simulate; returns per-frame mug pose, pad positions and silhouette masks."""
    model = mujoco.MjModel.from_xml_string(build_xml(mug_xy, yaw))
    data = mujoco.MjData(model)
    ia = model.body('mA').mocapid[0]
    ib = model.body('mB').mocapid[0]
    mb = model.body('mug').id
    ba = model.body('padA').id
    bb = model.body('padB').id
    n = len(robot['t'])
    masks = np.zeros((n, 360, 640), bool)
    poses = np.zeros((n, 3)); rots = np.zeros((n, 3, 3)); pads = np.zeros((n, 2, 3))
    mujoco.mj_forward(model, data)
    for f in range(n):
        Z = robot['hand_rot'][f][:, 2]
        Y = robot['hand_rot'][f][:, 1]
        c = robot['hand'][f] + K_GRASP * Z
        d = gap_of(robot['gripper'][f])
        data.mocap_pos[ia] = c + Y * d
        data.mocap_pos[ib] = c - Y * d
        data.mocap_quat[ia] = [1, 0, 0, 0]
        data.mocap_quat[ib] = [1, 0, 0, 0]
        for _ in range(SUB):
            mujoco.mj_step(model, data)
        poses[f] = data.xpos[mb]
        rots[f] = data.xmat[mb].reshape(3, 3)
        pads[f] = [data.xpos[ba], data.xpos[bb]]
        masks[f] = hull_mask(poses[f], rots[f])
    return masks, poses, rots, pads


def backproject_xy(uv, z):
    """World x, y of the table point at height z that projects to uv (least squares)."""
    from scipy.optimize import least_squares
    f = lambda q: proj(np.array([[q[0], q[1], z]]))[0] - uv
    return least_squares(f, [-0.5, -0.45]).x


def fit_start(first_mask, xy):
    """Yaw of the mug at the start: best silhouette IoU with the first mask."""
    best = (-1.0, 0.0)
    for yaw in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        m = hull_mask(np.array([xy[0], xy[1], ZC_START]), rot_z(yaw))
        iou = (m & first_mask).sum() / max((m | first_mask).sum(), 1)
        if iou > best[0]:
            best = (iou, yaw)
    return best[1]


def novel_camera(theta=np.radians(55)):
    """Same scene from another azimuth: the world turned about a vertical axis at the scene centre."""
    c0 = np.array([-0.45, -0.35, 0.0])
    Rz = rot_z(theta)
    M = np.eye(4); M[:3, :3] = Rz; M[:3, 3] = c0 - Rz @ c0
    return P @ M


def draw(bg, masks, pads, Pm, color, pad_color=(70, 70, 70)):
    frames = []
    for f in range(len(masks)):
        im = bg.copy()
        m = masks[f]
        im[m] = (0.35 * im[m] + 0.65 * np.array(color)).astype(np.uint8)
        for p in pads[f]:
            uv = np.round(proj(p, Pm)[0]).astype(int)
            cv2.circle(im, (int(uv[0]), int(uv[1])), 6, pad_color, -1)
        frames.append(im)
    return frames


def write_video(frames, path, fps=10):
    import imageio_ffmpeg
    h, w = frames[0].shape[:2]
    wr = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec='libx264',
                                     pix_fmt_in='bgr24', pix_fmt_out='yuv420p', macro_block_size=1)
    wr.send(None)
    for fr in frames:
        wr.send(np.ascontiguousarray(fr).tobytes())
    wr.close()


def main():
    IN, OUT = sys.argv[1], sys.argv[2]
    render = '--render' in sys.argv
    os.makedirs(OUT, exist_ok=True)
    robot = dict(np.load(os.path.join(IN, 'robot.npz')))
    first_mask = cv2.imread(os.path.join(IN, 'mask_mug.png'), 0) > 127
    # the robot closes on the mug at the grasp point: the mug starts there
    closed = np.nonzero(robot['gripper'] < 0.005)[0]
    if len(closed):
        fc = int(closed[0])
        grasp_xy = (robot['hand'][fc] + K_GRASP * robot['hand_rot'][fc][:, 2])[:2]
    else:   # the gripper never closes: fall back to the first mask on the table plane
        ys, xs = np.nonzero(first_mask)
        grasp_xy = backproject_xy(np.array([xs.mean(), ys.mean()]), ZC_START)
    yaw = fit_start(first_mask, grasp_xy)
    masks, poses, rots, pads = run(grasp_xy, yaw, robot)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), mug=masks)
    if render:
        first = cv2.imread(os.path.join(IN, 'first.png'))
        # remove the real mug from the background (the simulated one is drawn on top)
        hole = cv2.dilate(first_mask.astype(np.uint8), np.ones((7, 7), np.uint8))
        first = cv2.inpaint(first, hole, 5, cv2.INPAINT_TELEA)
        color = (80, 200, 100)
        write_video(draw(first, masks, pads, P, color), os.path.join(OUT, 'camera.mp4'))
        Pn = novel_camera()
        masks_n = np.array([hull_mask(p, R, Pn) for p, R in zip(poses, rots)])
        bg = np.full((360, 640, 3), 120, np.uint8)
        write_video(draw(bg, masks_n, pads, Pn, color), os.path.join(OUT, 'novel.mp4'))


if __name__ == '__main__':
    main()
