"""Red-cube throw simulator.

Usage: python sim.py IN OUT [--render]

IN contains first.png, mask_cube.png, robot.npz (t, joints, gripper, hand).
Writes OUT/masks.npz (cube: bool (len(t), 480, 640)). With --render also writes
OUT/camera.mp4 and OUT/novel.mp4 (30 fps).

Physics: MuJoCo. The cube is a free rigid box. The robot hand is a dynamic body
(free joint) welded to a mocap target that follows the recorded hand point, with
two slide-joint jaws driven by position actuators toward a gap computed from the
recorded gripper value. The cube moves only through contact, friction and gravity.
"""
import os
import sys

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

# Fitted calibration + physics vector (see NOTES.md).
XBEST = [878.5001210470014, 198.1184338951168, 333.97510715834284,
         -3.3675829250725715, 2.195129956916916, -1.58039948979718,
         -0.26356330751632795, 0.03245845534006761, 0.9117855446040604,
         0.016458780821923764, 0.31569002708100885, 0.0054444570631651335,
         0.973687036813677, 0.016109154384995307, 0.020800522534524083,
         0.00024384648946670418]
NAMES = ['f', 'cx', 'cy', 'rv0', 'rv1', 'rv2', 'T0', 'T1', 'T2',
         'a', 'mu_t', 'solref_t', 'mu_c', 'zc', 'th', 'delta']

BASEP = dict(a=0.018, tw=0.004, tl=0.012, phi=np.pi / 2, solref=0.004, solref_t=0.004,
             weld=0.002, m_hand=0.1, kp=300., fmax=20., jdamp=0.5, g0=0.7,
             zc=0.01, th=0.02, mu_c=0.9, mu_t=0.3, m=0.03, delta=0.002, g_hold=16.1)


# Physics refined by a local search on the official silhouette error (camera fixed).
PHYS_REFINED = dict(mu_t=0.33269, solref_t=0.001, mu_c=0.90422, zc=0.02031, th=0.02157,
                    delta=0.00098, kp=289.97003, fmax=31.38699, jdamp=0.23685, m_hand=0.09222,
                    weld=0.0008, g_hold=16.49807, a=0.01836)


def unpack(x, refined=True):
    cam = dict(f=x[0], cx=x[1], cy=x[2], rv=np.array(x[3:6]), T=np.array(x[6:9]))
    ph = dict(BASEP)
    ph.update(a=x[9], mu_t=x[10], solref_t=x[11], mu_c=x[12], zc=x[13], th=x[14], delta=x[15])
    if refined:
        ph.update(PHYS_REFINED)
    return cam, ph


def cam_matrix(cam):
    f, cx, cy = cam['f'], cam['cx'], cam['cy']
    Rm = R.from_rotvec(cam['rv']).as_matrix()
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])
    return K @ np.c_[Rm, cam['T']]


def proj(Pm, X):
    Xh = np.c_[X, np.ones(len(X))]
    x = Xh @ Pm.T
    return x[:, :2] / x[:, 2:3]


def back_plane(Pm, u, v, z):
    A = np.array([[Pm[0, 0] - u * Pm[2, 0], Pm[0, 1] - u * Pm[2, 1]],
                  [Pm[1, 0] - v * Pm[2, 0], Pm[1, 1] - v * Pm[2, 1]]])
    b = -np.array([Pm[0, 3] - u * Pm[2, 3] + z * (Pm[0, 2] - u * Pm[2, 2]),
                   Pm[1, 3] - v * Pm[2, 3] + z * (Pm[1, 2] - v * Pm[2, 2])])
    return np.linalg.solve(A, b)


CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)


def box_hull(Pm, centre, Rm, a):
    W = (Rm @ (CORNERS * a).T).T + centre
    uv = proj(Pm, W)
    return cv2.convexHull(np.round(uv * 8).astype(np.int32)).reshape(-1, 2)


def box_mask(Pm, centre, Rm, a, shape=(480, 640)):
    hull = box_hull(Pm, centre, Rm, a)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [hull], 1, lineType=cv2.LINE_8, shift=3)
    return m.astype(bool)


def build_xml(p):
    a = p['a']; th = p['th']; tw = p['tw']; tl = p['tl']; zc = p['zc']
    mu_c = p['mu_c']; mu_t = p['mu_t']; ax = p['phi']
    ex, ey = np.cos(ax), np.sin(ax)
    return f"""
<mujoco>
<option timestep="{p.get('dt', 0.001)}" gravity="0 0 -9.81" iterations="100" integrator="Euler"/>
<default><geom solref="{p['solref']} 1" solimp="0.9 0.95 0.001"/></default>
<worldbody>
  <geom name="table" type="box" size="3 3 0.05" pos="0 0 -0.05" friction="{mu_t} 0.005 0.0001" solref="{p['solref_t']} 1"/>
  <body name="target" mocap="true" pos="0 0 0"/>
  <body name="hand" pos="0 0 0">
    <freejoint name="handj"/>
    <geom type="sphere" size="0.005" mass="{p['m_hand']}" contype="0" conaffinity="0"/>
    <body name="jawL" pos="0 0 0">
      <joint name="jL" type="slide" axis="{ex:.6f} {ey:.6f} 0" range="-0.05 0.05" damping="{p['jdamp']}" armature="0.0005"/>
      <geom name="jawLg" type="box" size="{tw} {tl} {th}" pos="0 0 {zc}" mass="0.004" friction="{mu_c} 0.005 0.0001" rgba="1 0.2 0.2 1"/>
    </body>
    <body name="jawR" pos="0 0 0">
      <joint name="jR" type="slide" axis="{ex:.6f} {ey:.6f} 0" range="-0.05 0.05" damping="{p['jdamp']}" armature="0.0005"/>
      <geom name="jawRg" type="box" size="{tw} {tl} {th}" pos="0 0 {zc}" mass="0.004" friction="{mu_c} 0.005 0.0001" rgba="0.2 0.2 1 1"/>
    </body>
  </body>
  <body name="cube" pos="0 0 {a}">
    <freejoint name="cubej"/>
    <geom name="cubeg" type="box" size="{a} {a} {a}" mass="{p['m']}" friction="{mu_c} 0.005 0.0001" rgba="1 0 0 1" solref="{p['solref']} 1"/>
  </body>
</worldbody>
<contact>
  <pair geom1="table" geom2="cubeg" friction="{mu_t} {mu_t} 0.005 0.0001 0.0001" solref="{p['solref_t']} 1"/>
  <pair geom1="jawLg" geom2="cubeg" friction="{mu_c} {mu_c} 0.005 0.0001 0.0001" solref="{p['solref']} 1"/>
  <pair geom1="jawRg" geom2="cubeg" friction="{mu_c} {mu_c} 0.005 0.0001 0.0001" solref="{p['solref']} 1"/>
</contact>
<equality>
  <weld body1="hand" body2="target" solref="{p['weld']} 1" solimp="0.99 0.999 0.001"/>
</equality>
<actuator>
  <position name="aL" joint="jL" kp="{p['kp']}" ctrlrange="-0.05 0.05" forcerange="-{p['fmax']} {p['fmax']}"/>
  <position name="aR" joint="jR" kp="{p['kp']}" ctrlrange="-0.05 0.05" forcerange="-{p['fmax']} {p['fmax']}"/>
</actuator>
</mujoco>"""


def jaw_target(p, g):
    s = 2 * p['a']; kappa = s / (p['g_hold'] - p['g0'])
    gap = max(0.0, kappa * (g - p['g0']) - p['delta'])
    return gap / 2 + p['tw']


def simulate(p, t, H, G, x0, y0, nout, fps=30.):
    """Run the physics; return list of (cube centre, cube rotation) at 30 fps."""
    model = mujoco.MjModel.from_xml_string(build_xml(p))
    data = mujoco.MjData(model)
    qc = model.joint('cubej').qposadr[0]
    qh = model.joint('handj').qposadr[0]
    tgt = model.body('target').mocapid[0]
    a = p['a']
    data.qpos[qc:qc + 3] = [x0, y0, a]
    data.qpos[qc + 3:qc + 7] = [1, 0, 0, 0]
    h0 = np.array([np.interp(t[0], t, H[:, j]) for j in range(3)])
    data.qpos[qh:qh + 3] = h0
    data.qpos[qh + 3:qh + 7] = [1, 0, 0, 0]
    data.mocap_pos[tgt] = h0
    data.mocap_quat[tgt] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    cid = model.body('cube').id
    out = []
    for k in range(nout):
        tk = k / fps + t[0]
        while data.time < tk - 1e-9:
            tau = data.time
            h = np.array([np.interp(tau, t, H[:, j]) for j in range(3)])
            data.mocap_pos[tgt] = h
            w = jaw_target(p, np.interp(tau, t, G))
            data.ctrl[0] = w
            data.ctrl[1] = -w
            mujoco.mj_step(model, data)
        out.append((data.xpos[cid].copy(), data.xmat[cid].reshape(3, 3).copy()))
    return out


def start_from_mask(Pm, mask, a):
    ys, xs = np.nonzero(mask)
    return back_plane(Pm, xs.mean(), ys.mean(), a)


def lookat_matrix(target, azim_deg, elev_deg, dist, f, cx=320., cy=240.):
    """Pinhole camera looking at target from a different side of the table."""
    az, el = np.radians(azim_deg), np.radians(elev_deg)
    c = np.asarray(target) + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    fwd = np.asarray(target) - c; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    Rm = np.vstack([right, down, fwd])
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])
    return K @ np.c_[Rm, -Rm @ c]


NOVEL_VIEW = dict(target=(0.0, -0.38, 0.03), azim_deg=-60.0, elev_deg=32.0, dist=0.62, f=620.)


def box_hull_sized(Pm, centre, Rm, half):
    W = (Rm @ (CORNERS * np.asarray(half)).T).T + centre
    uv = proj(Pm, W)
    return cv2.convexHull(np.round(uv * 8).astype(np.int32)).reshape(-1, 2)


def fill_hull(img, hull, color, shift=3):
    if hull is None or len(hull) < 3:
        return
    cv2.fillPoly(img, [hull], color, lineType=cv2.LINE_AA, shift=shift)


def robot_mask(img):
    """Saturated red/blue pixels of the robot in the first frame."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    col = (s > 110) & (v > 60) & (((h < 12) | (h > 165)) | ((h > 95) & (h < 130)))
    return cv2.dilate(col.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def render_videos(outdir, first, cube_mask, Pm, Pm2, out, H, t, G, ph):
    """camera.mp4: first frame with the start cube and robot removed, the predicted cube,
    and the two jaws drawn at the recorded hand point and the jaw gap the simulator used.
    novel.mp4: same motion from a different viewpoint on a plain table."""
    Hh, W = first.shape[:2]
    rm = robot_mask(first) | cv2.dilate(cube_mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    bg = cv2.inpaint(first, (rm * 255).astype(np.uint8), 5, cv2.INPAINT_TELEA)
    # plain table-coloured backdrop for the novel view (no photo is warped)
    bg2 = np.full((Hh, W, 3), (150, 185, 205), np.uint8)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    wa = cv2.VideoWriter(os.path.join(outdir, 'camera.mp4'), fourcc, 30.0, (W, Hh))
    wb = cv2.VideoWriter(os.path.join(outdir, 'novel.mp4'), fourcc, 30.0, (W, Hh))
    tw, tl, th, zc = ph['tw'], ph['tl'], ph['th'], ph['zc']
    a = ph['a']
    for k in range(len(out)):
        c, Rm = out[k]
        hp = np.array([np.interp(t[k], t, H[:, j]) for j in range(3)])
        jt = jaw_target(ph, np.interp(t[k], t, G))
        # jaw centres sit on the closing axis (world y) at +/- the jaw half-gap
        jaws = [hp + np.array([0, s * jt, 0]) for s in (-1, 1)]
        for vw, base, P in ((wa, bg, Pm), (wb, bg2, Pm2)):
            img = base.copy()
            # jaws (drawn before the cube so the cube is visible between them)
            for j, colr in zip(jaws, [(60, 60, 230), (230, 90, 60)]):
                fill_hull(img, box_hull_sized(P, j + np.array([0, 0, zc]), np.eye(3), (tw, tl, th)), colr)
            fill_hull(img, box_hull(P, c, Rm, a), (40, 40, 200))
            wv = vw
            wv.write(img)
    wa.release(); wb.release()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    if len(args) != 2:
        sys.exit('usage: python sim.py IN OUT [--render]')
    IN, OUT = args
    os.makedirs(OUT, exist_ok=True)
    d = np.load(os.path.join(IN, 'robot.npz'))
    t = np.asarray(d['t'], float)
    H = np.asarray(d['hand'], float)
    G = np.asarray(d['gripper'], float)
    nout = len(t)
    first = cv2.imread(os.path.join(IN, 'first.png'), cv2.IMREAD_COLOR)
    mask0 = cv2.imread(os.path.join(IN, 'mask_cube.png'), cv2.IMREAD_GRAYSCALE) > 0
    cam, ph = unpack(XBEST)
    Pm = cam_matrix(cam)
    x0, y0 = start_from_mask(Pm, mask0, ph['a'])
    out = simulate(ph, t, H, G, x0, y0, nout)
    a = ph['a']
    cube = np.zeros((nout, 480, 640), bool)
    for k, (c, Rm) in enumerate(out):
        cube[k] = box_mask(Pm, c, Rm, a)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), cube=cube)
    if render:
        Pm2 = lookat_matrix(**NOVEL_VIEW)
        render_videos(OUT, first, mask0, Pm, Pm2, out, H, t, G, ph)


if __name__ == '__main__':
    main()
