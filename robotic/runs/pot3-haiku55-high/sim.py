"""Pot-in-kitchen simulator.

Usage: python sim.py IN OUT [--render]
  IN  : first.png, mask_pot.png, robot.npz (t, state)
  OUT : masks.npz (pot, bool (N,224,224)); with --render also camera.mp4 and novel.mp4

The pot is a rigid body in MuJoCo. The robot hand is a set of servoed slide joints that
follow the recorded gripper position, and two pads closed by the recorded gripper opening.
The pot moves only through contact, friction and gravity. Its start pose (position and yaw)
is fitted to the first-frame mask; nothing else about the pot's motion is set by hand.
"""
import sys, os
import numpy as np
import cv2
import mujoco
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import minimize

U = 0.1  # metres per robot unit (state x,y,z)

# pinhole camera fitted to the dev recordings (robot units; focal in px; principal point 112,112)
_CAM = np.array([382.5659691759098, -4.21544101423829, -0.7634853509075868,
                 0.5394631896676875, -3.4697055584629943, 0.833132206167721, 10.970412272856574])
F = _CAM[0]
RM = Rot.from_rotvec(_CAM[1:4]).as_matrix()
TT = _CAM[4:7]
CAM_C = -RM.T @ TT

# pot and scene parameters fitted to the dev recordings
P = dict(
    H=0.06038633545392533, Rb=0.06612563905701066, Rt=0.06719466427407668, mass=0.2517927187748119,
    zc0=1.3901015610516871, spout_r=0.020458375730285198, spout_w=0.25321614760870637,
    mu_pot=0.5933119149977659, mu_pad=0.9891779437557764, go=0.13028043477148307,
    gc=0.0649781718772717, pad_t=0.008, pad_w=0.03025838672991584, pad_h=0.029878419037437445,
    pad_dz=0.000458289011681684, kp=1005.3813421171404, hkp=1994.9725531097856, hdamp=30.0,
    palm_dz=0.12, palm_h=0.02, palm_w=0.07, palm_l=0.07,
    sx0=3.772842574493586, sx1=5.906713826815119, sy0=1.2846662119558052, sy1=3.879199086286046,
    sdepth=0.05105681337612653,
)


def project(X_u):
    """robot units (...,3) -> pixel (...,2)"""
    X = np.asarray(X_u, float)
    Xc = X @ RM.T + TT
    return np.stack([F * Xc[..., 0] / Xc[..., 2] + 112, F * Xc[..., 1] / Xc[..., 2] + 112], -1)


def backproject_plane(uv, z):
    uv = np.asarray(uv, float)
    d = np.stack([(uv[..., 0] - 112) / F, (uv[..., 1] - 112) / F, np.ones(uv.shape[:-1])], -1) @ RM
    s = (z - CAM_C[2]) / d[..., 2]
    return CAM_C + d * s[..., None]


def pot_vertices(p, n=24):
    """pot body in metres, centred on the pot's centre: truncated cone plus a pour spout"""
    H, Rb, Rt = p['H'], p['Rb'], p['Rt']
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    vs = []
    for a in ang:
        vs.append([Rb * np.cos(a), Rb * np.sin(a), -H / 2])
        vs.append([Rt * np.cos(a), Rt * np.sin(a), H / 2])
    r = Rt + p['spout_r']
    w = p['spout_w']
    for a in (-w, w):
        for zz in (H / 2, H / 2 - 0.01):
            vs.append([r * np.cos(a), r * np.sin(a), zz])
    return np.array(vs)


def xml_for(p, x0, y0, yaw):
    H = p['H']
    ztop = p['zc0'] * U - H / 2
    V = pot_vertices(p)
    mesh_str = ' '.join(f'{v:.6f}' for v in V.ravel())
    sx0, sx1, sy0, sy1 = [c * U for c in (p['sx0'], p['sx1'], p['sy0'], p['sy1'])]
    big = 10.0
    th = 0.05
    mu = p['mu_pot']
    fr = f'{mu} 0.005 0.0001'

    def box(name, a0, a1, b0, b1):
        cx, cy = (a0 + a1) / 2, (b0 + b1) / 2
        sx, sy = (a1 - a0) / 2, (b1 - b0) / 2
        return (f'<geom name="{name}" type="box" pos="{cx:.5f} {cy:.5f} {ztop - th:.5f}" '
                f'size="{sx:.5f} {sy:.5f} {th:.5f}" friction="{fr}"/>')
    # counter top with a hole for the sink
    counter = '\n'.join([
        box('c_left', -big, sx0, -big, big),
        box('c_right', sx1, big, -big, big),
        box('c_front', sx0, sx1, -big, sy0),
        box('c_back', sx0, sx1, sy1, big),
    ])
    sd = p['sdepth']
    sink_floor = (f'<geom name="sink_floor" type="box" pos="{(sx0+sx1)/2:.5f} {(sy0+sy1)/2:.5f} '
                  f'{ztop - sd - th:.5f}" size="{(sx1-sx0)/2:.5f} {(sy1-sy0)/2:.5f} {th:.5f}" friction="{fr}"/>')
    wt = 0.01
    wz = ztop - sd / 2
    wh = sd / 2
    walls = '\n'.join([
        f'<geom type="box" pos="{sx0-wt:.5f} {(sy0+sy1)/2:.5f} {wz:.5f}" size="{wt:.5f} {(sy1-sy0)/2:.5f} {wh:.5f}" friction="{fr}"/>',
        f'<geom type="box" pos="{sx1+wt:.5f} {(sy0+sy1)/2:.5f} {wz:.5f}" size="{wt:.5f} {(sy1-sy0)/2:.5f} {wh:.5f}" friction="{fr}"/>',
        f'<geom type="box" pos="{(sx0+sx1)/2:.5f} {sy0-wt:.5f} {wz:.5f}" size="{(sx1-sx0)/2:.5f} {wt:.5f} {wh:.5f}" friction="{fr}"/>',
        f'<geom type="box" pos="{(sx0+sx1)/2:.5f} {sy1+wt:.5f} {wz:.5f}" size="{(sx1-sx0)/2:.5f} {wt:.5f} {wh:.5f}" friction="{fr}"/>',
    ])
    pw, ph, pt = p['pad_w'], p['pad_h'], p['pad_t']
    pad_half = f'{pt} {pw} {ph}'
    go = p['go']
    pdz = p['pad_dz']
    qw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    hd = p['hdamp']
    xml = f'''
<mujoco model="pot_scene">
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal" impratio="1" noslip_iterations="0"/>
  <default><joint damping="2"/></default>
  <asset><mesh name="pot" vertex="{mesh_str}"/></asset>
  <worldbody>
    {counter}
    {sink_floor}
    {walls}
    <body name="pot" pos="{x0*U:.6f} {y0*U:.6f} {p['zc0']*U:.6f}" quat="{qw[0]:.6f} {qw[1]:.6f} {qw[2]:.6f} {qw[3]:.6f}">
      <freejoint name="pot_free"/>
      <geom name="pot_g" type="mesh" mesh="pot" mass="{p['mass']}" friction="{fr}" rgba="0.3 0.6 0.7 1"/>
    </body>
    <body name="hx" pos="0 0 0">
      <joint name="jx" type="slide" axis="1 0 0" damping="{hd}"/>
      <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      <body name="hy" pos="0 0 0">
        <joint name="jy" type="slide" axis="0 1 0" damping="{hd}"/>
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
        <body name="hz" pos="0 0 0">
          <joint name="jz" type="slide" axis="0 0 1" damping="{hd}"/>
          <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
          <body name="hand" pos="0 0 0">
            <geom name="palm" type="box" mass="0.1" pos="0 0 {p['palm_dz']:.5f}" size="{p['palm_l']:.5f} {p['palm_w']:.5f} {p['palm_h']:.5f}" friction="{p['mu_pad']} 0.005 0.0001"/>
            <body name="fa" pos="{go:.5f} 0 {pdz:.5f}">
              <joint name="ja" type="slide" axis="1 0 0" range="-0.3 0.3" damping="2"/>
              <geom name="pad_a" type="box" size="{pad_half}" mass="0.02" friction="{p['mu_pad']} 0.005 0.0001"/>
            </body>
            <body name="fb" pos="{-go:.5f} 0 {pdz:.5f}">
              <joint name="jb" type="slide" axis="1 0 0" range="-0.3 0.3" damping="2"/>
              <geom name="pad_b" type="box" size="{pad_half}" mass="0.02" friction="{p['mu_pad']} 0.005 0.0001"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="ax" joint="jx" kp="{p['hkp']}"/>
    <position name="ay" joint="jy" kp="{p['hkp']}"/>
    <position name="az" joint="jz" kp="{p['hkp']}"/>
    <position name="ma" joint="ja" kp="{p['kp']}" ctrllimited="false"/>
    <position name="mb" joint="jb" kp="{p['kp']}" ctrllimited="false"/>
  </actuator>
</mujoco>
'''
    return xml


def finger_target(opening):
    f = np.clip((opening - 0.2) / 3.8, 0, 1)
    return P['gc'] + (P['go'] - P['gc']) * f


def _hull_mask(pix, shape=(224, 224)):
    m = np.zeros(shape, np.uint8)
    hull = cv2.convexHull((pix * 16).astype(np.int32))
    cv2.fillConvexPoly(m, hull, 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def start_fit(mask, n_yaw=72):
    """Pot centre (on the counter plane) and yaw fitted to the first-frame mask."""
    ys, xs = np.nonzero(mask)
    u, v = xs.mean(), ys.mean()
    X = backproject_plane(np.array([u, v]), P['zc0'])
    V = pot_vertices(P)

    def sil(q):
        R = Rot.from_rotvec([0, 0, q[2]]).as_matrix()
        W = (V @ R.T) / U + np.array([q[0], q[1], P['zc0']])
        return _hull_mask(project(W))

    best = None
    for yaw in np.linspace(0, 2 * np.pi, n_yaw, endpoint=False):
        s = sil([X[0], X[1], yaw])
        iou = (s & mask).sum() / max((s | mask).sum(), 1)
        if best is None or iou > best[0]:
            best = (iou, yaw)

    def cost(q):
        s = sil(q)
        return -((s & mask).sum() / max((s | mask).sum(), 1))
    r = minimize(cost, np.array([X[0], X[1], best[1]]), method='Nelder-Mead',
                 options=dict(xatol=1e-3, fatol=1e-4, maxfev=300))
    return float(r.x[0]), float(r.x[1]), float(r.x[2])


def simulate(state, t, x0, y0, yaw):
    """Run the scene. Returns pot centre (robot units), rotation, hand positions (robot units),
    and the MuJoCo model/data pieces needed for the mesh."""
    m = mujoco.MjModel.from_xml_string(xml_for(P, x0, y0, yaw))
    d = mujoco.MjData(m)
    pot_geom = m.geom('pot_g').id
    ax_, ay_, az_ = m.actuator('ax').id, m.actuator('ay').id, m.actuator('az').id
    ma, mb = m.actuator('ma').id, m.actuator('mb').id
    op = state[:, 6]

    def set_hand(pu):
        d.ctrl[ax_] = pu[0] * U
        d.ctrl[ay_] = pu[1] * U
        d.ctrl[az_] = pu[2] * U

    def set_grip(o):
        c = finger_target(o)
        d.ctrl[ma] = c - P['go']
        d.ctrl[mb] = -c + P['go']

    d.qpos[m.joint('jx').qposadr[0]] = state[0, 0] * U
    d.qpos[m.joint('jy').qposadr[0]] = state[0, 1] * U
    d.qpos[m.joint('jz').qposadr[0]] = state[0, 2] * U
    set_hand(state[0, :3]); set_grip(op[0])
    for _ in range(300):
        mujoco.mj_step(m, d)
    steps = int(round((t[1] - t[0]) / m.opt.timestep)) if len(t) > 1 else 1
    xyz, Rs, hands, pads = [], [], [], []

    def record():
        xyz.append(d.geom_xpos[pot_geom].copy() / U)
        Rs.append(d.geom_xmat[pot_geom].reshape(3, 3).copy())
        hands.append(d.xpos[m.body('hand').id].copy() / U)
        pads.append(np.array([d.geom_xpos[m.geom('pad_a').id], d.geom_xpos[m.geom('pad_b').id]]) / U)
    record()
    for k in range(len(t) - 1):
        for s in range(steps):
            a = (s + 1) / steps
            set_hand(state[k, :3] * (1 - a) + state[k + 1, :3] * a)
            set_grip(op[k] * (1 - a) + op[k + 1] * a)
            mujoco.mj_step(m, d)
        record()
    V = m.mesh_vert.reshape(-1, 3)[m.mesh_vertadr[0]:m.mesh_vertadr[0] + m.mesh_vertnum[0]]
    return dict(xyz=np.array(xyz), R=np.array(Rs), hand=np.array(hands), pads=np.array(pads), verts=V)


def silhouettes(res):
    V = res['verts']
    out = []
    for c, R in zip(res['xyz'], res['R']):
        W = (V @ R.T) / U + c
        out.append(_hull_mask(project(W)))
    return np.array(out)


# ---------------------------------------------------------------- rendering (--render)

def _novel_view(X):
    """a clearly different viewpoint: the scene turned 40 degrees about the vertical axis"""
    c0 = np.array([3.0, 2.5, 1.0])
    th = np.deg2rad(40)
    Rz = Rot.from_rotvec([0, 0, th]).as_matrix()
    return (np.asarray(X, float) - c0) @ Rz.T + c0


def _pot_poly(res, k, proj_fn):
    V = res['verts']
    W = (V @ res['R'][k].T) / U + res['xyz'][k]
    pix = proj_fn(W)
    return pix


def _draw_hand(img, res, k, proj_fn, color=(230, 230, 230)):
    hand = res['hand'][k]
    pads = res['pads'][k]
    # arm: a thick stroke from above the image to the wrist
    top = proj_fn(np.array([[hand[0], hand[1], hand[2] + 6.0]]))[0]
    wr = proj_fn(np.array([hand]))[0]
    cv2.line(img, tuple(int(v) for v in top), tuple(int(v) for v in wr), (200, 200, 205), 3, cv2.LINE_AA)
    # palm: box projected at its corners
    # drawn smaller than the collision box: the palm never reaches the pot (it sits 1 unit above the pads)
    pl, pw, ph = 0.35, 0.25, 0.12
    cz = hand[2] + P['palm_dz'] / U
    corners = np.array([[sx * pl, sy * pw, cz + sz * ph] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    corners[:, 0] += hand[0]; corners[:, 1] += hand[1]
    pts = proj_fn(corners)
    hull = cv2.convexHull(np.round(pts * 16).astype(np.int32))
    cv2.fillConvexPoly(img, hull, color, lineType=cv2.LINE_AA, shift=4)
    # fingers: from the palm down to the pads
    for pd in pads:
        p0 = proj_fn(np.array([[hand[0], hand[1], hand[2]]]))[0]
        p1 = proj_fn(np.array([pd]))[0]
        cv2.line(img, tuple(int(v) for v in p0), tuple(int(v) for v in p1), (60, 60, 65), 3, cv2.LINE_AA)


def render_camera(first_bgr, pot_mask, res, path, fps=5):
    import imageio_ffmpeg
    bg = cv2.inpaint(first_bgr, cv2.dilate(pot_mask.astype(np.uint8) * 255, np.ones((5, 5), np.uint8)), 5, cv2.INPAINT_TELEA)
    col = first_bgr[pot_mask].mean(0) if pot_mask.any() else np.array([160, 130, 60.])
    w = imageio_ffmpeg.write_frames(path, (224, 224), pix_fmt_in='bgr24', pix_fmt_out='yuv420p', fps=fps, codec='libx264', macro_block_size=1)
    w.send(None)
    proj_fn = lambda X: project(X)
    for k in range(len(res['xyz'])):
        img = bg.copy()
        pix = _pot_poly(res, k, proj_fn)
        m = _hull_mask(pix)
        img[m] = (0.6 * col + 0.4 * img[m]).astype(np.uint8)
        _draw_hand(img, res, k, proj_fn)
        w.send(np.ascontiguousarray(img))
    w.close()


def render_novel(res, path, fps=5):
    import imageio_ffmpeg
    proj_fn = lambda X: project(_novel_view(X))
    # counter top and sink outline on a plain background
    ztop = P['zc0'] - P['H'] / 2 / U
    counter = np.array([[-1, -1, ztop], [7, -1, ztop], [7, 6, ztop], [-1, 6, ztop]])
    sink = np.array([[P['sx0'], P['sy0'], ztop], [P['sx1'], P['sy0'], ztop], [P['sx1'], P['sy1'], ztop], [P['sx0'], P['sy1'], ztop]])
    w = imageio_ffmpeg.write_frames(path, (224, 224), pix_fmt_in='bgr24', pix_fmt_out='yuv420p', fps=fps, codec='libx264', macro_block_size=1)
    w.send(None)
    base = np.full((224, 224, 3), (235, 235, 230), np.uint8)
    cp = proj_fn(counter); sp = proj_fn(sink)
    cv2.fillConvexPoly(base, np.round(cp * 16).astype(np.int32), (150, 190, 215), lineType=cv2.LINE_AA, shift=4)
    cv2.fillConvexPoly(base, np.round(sp * 16).astype(np.int32), (110, 110, 110), lineType=cv2.LINE_AA, shift=4)
    for k in range(len(res['xyz'])):
        img = base.copy()
        pix = _pot_poly(res, k, proj_fn)
        m = _hull_mask(pix)
        img[m] = (140, 170, 60)[::-1]
        _draw_hand(img, res, k, proj_fn)
        w.send(np.ascontiguousarray(img))
    w.close()


# ---------------------------------------------------------------- main

def main(argv):
    if len(argv) < 3:
        print('usage: python sim.py IN OUT [--render]')
        return 2
    inp, out = argv[1], argv[2]
    render = '--render' in argv[3:]
    os.makedirs(out, exist_ok=True)
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_pot.png'), 0) > 0
    r = np.load(os.path.join(inp, 'robot.npz'))
    t = np.asarray(r['t'], float)
    state = np.asarray(r['state'], float)
    x0, y0, yaw = start_fit(mask)
    res = simulate(state, t, x0, y0, yaw)
    sil = silhouettes(res)
    np.savez_compressed(os.path.join(out, 'masks.npz'), pot=sil.astype(bool))
    if render:
        render_camera(first, mask, res, os.path.join(out, 'camera.mp4'))
        render_novel(res, os.path.join(out, 'novel.mp4'))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
