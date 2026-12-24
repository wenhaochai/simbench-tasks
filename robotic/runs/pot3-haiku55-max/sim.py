"""Pot-in-kitchen simulator.

A rigid pot (MuJoCo) on a counter with a sink. The gripper is a dynamic hand driven by position servos to the
recorded robot motion; two finger plates close along the robot x axis to the recorded opening. Whether the pot is
grasped, lifted, carried or released follows only from contact, friction and gravity.

usage: python sim.py IN OUT [--render]
  IN : first.png, mask_pot.png, robot.npz (t, state)
  OUT: masks.npz (pot, bool len(t) x 224 x 224); with --render also camera.mp4 and novel.mp4
"""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2, mujoco

# ---- fitted constants (robot frame units; 1 unit = 0.1 m) ----
P = np.array([[58.515, 52.123, 3.925, -72.2],
              [4.969, 13.027, -51.719, 185.767],
              [-0.021, 0.364, 0.112, 1.0]])            # robot frame -> image px (fitted on dev)
R_POT, H_POT = 0.56, 0.58                              # pot radius / height (units)
ZC_REST = 1.40                                         # pot centre height at rest (units)
Z_TOP = ZC_REST - H_POT / 2                            # counter top (units)
SCALE = 0.1                                            # metres per unit
DT = 0.002
PARAMS = dict(mu_pot=1.0, mu_counter=0.6, mass=0.4, pen=0.004, z_basin=0.35, fx=0.035, fz=0.02, fax=0,
              open_clear=0.005, open_span=3.8,
              hand_mass=0.2, palm_y=0.10, palm_z=0.05, kp_hand=3000.0, kv_hand=50.0, kp_f=20000.0, kv_f=20.0, f_max=200.0,
              sink=((3.6, 5.4), (1.5, 3.2)))

def proj(X):
    X = np.atleast_2d(X)
    x = np.c_[X, np.ones(len(X))] @ P.T
    return x[:, :2] / x[:, 2:3]

def cyl_hull_mask(c, Rm, Rot=np.eye(3), n=40):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.c_[Rm * np.cos(th), Rm * np.sin(th), np.zeros(n)]
    top = ring + np.array([0, 0, H_POT / 2]); bot = ring - np.array([0, 0, H_POT / 2])
    pts = (np.vstack([top, bot]) @ Rot.T) + c
    q = proj(pts)
    hull = cv2.convexHull(np.round(q * 8).astype(np.int32))
    m = np.zeros((224, 224), np.uint8)
    cv2.fillPoly(m, [hull], 1, shift=3)
    return m.astype(bool)

def fit_start(mask):
    """Pot (x, y) on the counter at rest: the mask centroid back-projected onto the rest height."""
    ys, xs = np.nonzero(mask)
    u, v = xs.mean(), ys.mean()
    A = np.array([P[0, :2] - u * P[2, :2], P[1, :2] - v * P[2, :2]])
    b = -np.array([(P[0, 2] - u * P[2, 2]) * ZC_REST + P[0, 3] - u * P[2, 3],
                   (P[1, 2] - v * P[2, 2]) * ZC_REST + P[1, 3] - v * P[2, 3]])
    x0, y0 = np.linalg.solve(A, b)
    m = cyl_hull_mask(np.array([x0, y0, ZC_REST]), R_POT)
    iou = (m & mask).sum() / max(1, (m | mask).sum())
    return x0, y0, iou

def build_model(x0, y0, p):
    s = SCALE
    zs = Z_TOP * s                       # counter top (m)
    sx0, sx1 = p['sink'][0]; sy0, sy1 = p['sink'][1]
    zb = p['z_basin'] * s
    low = zb - 0.10
    def box(name, x0_, x1_, y0_, y1_, z0_, z1_):
        return (f'<geom name="{name}" type="box" contype="1" conaffinity="1" friction="{p["mu_counter"]} 0.005 0.0001" '
                f'pos="{(x0_+x1_)/2:.5f} {(y0_+y1_)/2:.5f} {(z0_+z1_)/2:.5f}" '
                f'size="{(x1_-x0_)/2:.5f} {(y1_-y0_)/2:.5f} {(z1_-z0_)/2:.5f}"/>')
    big = 20.0
    geoms = [
        box('left', -big, sx0 * s, -big, big, zs - 0.5, zs),
        box('right', sx1 * s, big, -big, big, zs - 0.5, zs),
        box('front', sx0 * s, sx1 * s, -big, sy0 * s, zs - 0.5, zs),
        box('back', sx0 * s, sx1 * s, sy1 * s, big, zs - 0.5, zs),
        box('basin', sx0 * s, sx1 * s, sy0 * s, sy1 * s, low, zb),
    ]
    fy = 0.007; fx = p['fx']; fz = p['fz']
    Rm = R_POT * s
    fa = '0 1 0' if p.get('fax', 1) == 1 else '1 0 0'           # finger closing axis
    fsize = f"{fx} {fy} {fz}" if p.get('fax', 1) == 1 else f"{fy} {fx} {fz}"
    # gripper: a dynamic hand driven by PD position servos (x, y, z), two fingers on slide joints
    hand = (f'<body name="hand" pos="0 0 0">'
            f'<joint name="hx" type="slide" axis="1 0 0" armature="0.01"/>'
            f'<joint name="hy" type="slide" axis="0 1 0" armature="0.01"/>'
            f'<joint name="hz" type="slide" axis="0 0 1" armature="0.01"/>'
            f'<inertial pos="0 0 0.05" mass="{p["hand_mass"]}" diaginertia="0.0002 0.0002 0.0002"/>'
            f'<geom name="palm" type="box" size="{fx} {p["palm_y"]} 0.01" pos="0 0 {p["palm_z"]}" contype="1" conaffinity="1" '
            f'friction="{p["mu_pot"]} 0.005 0.0001" rgba="0.5 0.5 0.5 1"/>'
            f'<body name="fingerA" pos="0 0 0"><joint name="fAj" type="slide" axis="{fa}" range="-0.3 0.3" armature="0.001"/>'
            f'<inertial pos="0 0 0" mass="0.02" diaginertia="0.00001 0.00001 0.00001"/>'
            f'<geom name="fingerA_g" type="box" size="{fsize}" contype="1" conaffinity="1" '
            f'friction="{p["mu_pot"]} 0.005 0.0001" rgba="0.3 0.3 0.3 1"/></body>'
            f'<body name="fingerB" pos="0 0 0"><joint name="fBj" type="slide" axis="{fa}" range="-0.3 0.3" armature="0.001"/>'
            f'<inertial pos="0 0 0" mass="0.02" diaginertia="0.00001 0.00001 0.00001"/>'
            f'<geom name="fingerB_g" type="box" size="{fsize}" contype="1" conaffinity="1" '
            f'friction="{p["mu_pot"]} 0.005 0.0001" rgba="0.3 0.3 0.3 1"/></body>'
            f'</body>')
    act = (f'<actuator>'
           f'<position name="ax" joint="hx" kp="{p["kp_hand"]}" kv="{p["kv_hand"]}" forcerange="-200 200"/>'
           f'<position name="ay" joint="hy" kp="{p["kp_hand"]}" kv="{p["kv_hand"]}" forcerange="-200 200"/>'
           f'<position name="az" joint="hz" kp="{p["kp_hand"]*2}" kv="{p["kv_hand"]}" forcerange="-200 200"/>'
           f'<position name="fa" joint="fAj" kp="{p["kp_f"]}" kv="{p["kv_f"]}" forcerange="-{p["f_max"]} {p["f_max"]}"/>'
           f'<position name="fb" joint="fBj" kp="{p["kp_f"]}" kv="{p["kv_f"]}" forcerange="-{p["f_max"]} {p["f_max"]}"/>'
           f'</actuator>')
    xml = f'''<mujoco>
  <option timestep="{DT}" gravity="0 0 -9.81" cone="elliptic" impratio="1" integrator="implicitfast"/>
  <default><geom solref="0.01 1" solimp="0.9 0.95 0.001"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="20 20 0.1" pos="0 0 -0.5" contype="1" conaffinity="1" friction="0.6 0.005 0.0001"/>
    {''.join(geoms)}
    {hand}
    <body name="pot" pos="{x0*s:.5f} {y0*s:.5f} {(ZC_REST)*s:.5f}">
      <freejoint name="potj"/>
      <geom name="potg" type="cylinder" size="{Rm:.5f} {H_POT*s/2:.5f}" density="{p['mass']/(np.pi*Rm*Rm*H_POT*s):.3f}"
            friction="{p['mu_pot']} 0.005 0.0001" contype="1" conaffinity="1"/>
    </body>
  </worldbody>
  {act}
</mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)

def gap_of(o, p):
    """finger half-separation target (m) from the recorded opening (4 open .. 0.2 closed)."""
    Rm = R_POT * SCALE
    closed = Rm - p['pen'] / 2
    opened = Rm + p['open_clear']
    f = np.clip((o - 0.2) / p.get('open_span', 3.8), 0, 1)
    return closed + (opened - closed) * f

def simulate(x0, y0, t, state, p=PARAMS):
    m = build_model(x0, y0, p)
    d = mujoco.MjData(m)
    fy = 0.007
    qadr = {n: m.joint(n).qposadr[0] for n in ['hx', 'hy', 'hz', 'fAj', 'fBj']}
    frames = len(t)
    def interp(tt):
        i = np.clip(np.searchsorted(t, tt, side='right') - 1, 0, frames - 1)
        j = min(i + 1, frames - 1)
        w = 0.0 if j == i else np.clip((tt - t[i]) / (t[j] - t[i]), 0, 1)
        pos = state[i, :3] * (1 - w) + state[j, :3] * w
        o = state[i, 6] * (1 - w) + state[j, 6] * w
        return pos * SCALE, o
    def set_ctrl(tt):
        pos, o = interp(tt)
        g = gap_of(o, p)
        d.ctrl[0] = pos[0]; d.ctrl[1] = pos[1]; d.ctrl[2] = pos[2]
        d.ctrl[3] = -(g + fy); d.ctrl[4] = (g + fy)
    # start: hand at its first pose, fingers open, pot at rest
    pos0, o0 = interp(0.0)
    d.qpos[qadr['hx']], d.qpos[qadr['hy']], d.qpos[qadr['hz']] = pos0
    d.qpos[qadr['fAj']] = -(gap_of(o0, p) + fy); d.qpos[qadr['fBj']] = gap_of(o0, p) + fy
    mujoco.mj_forward(m, d)
    set_ctrl(0.0)
    poses = []
    pid = m.body('pot').id
    for k in range(frames):
        if k > 0:
            t0, t1 = t[k - 1], t[k]
            n = max(1, int(round((t1 - t0) / DT)))
            for s_ in range(n):
                tt = t0 + (t1 - t0) * (s_ + 1) / n
                set_ctrl(tt)
                mujoco.mj_step(m, d)
        q = d.xpos[pid].copy()
        Rot = d.xmat[pid].reshape(3, 3).copy()
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(Rot))):   # numerical blow-up guard
            q = poses[-1][0] * SCALE if poses else q
            Rot = poses[-1][1] if poses else Rot
        poses.append((q / SCALE, Rot))
    return poses

def rim_mask(p):
    """image region of the sink's near (front) rim face, from the basin floor up to the counter top."""
    sx0, sx1 = p['sink'][0]; sy0 = p['sink'][1][0]
    zb = p['z_basin']
    pts = np.array([[sx0, sy0, Z_TOP], [sx1, sy0, Z_TOP], [sx1, sy0, zb], [sx0, sy0, zb]])
    q = proj(pts)
    m = np.zeros((224, 224), np.uint8)
    cv2.fillPoly(m, [np.round(q * 8).astype(np.int32)], 1, shift=3)
    return m.astype(bool)

def masks_from_poses(poses, p=PARAMS):
    out = np.zeros((len(poses), 224, 224), bool)
    rim = rim_mask(p)
    for k, (c, Rot) in enumerate(poses):
        m = cyl_hull_mask(c, R_POT, Rot)
        if c[2] - H_POT / 2 < Z_TOP:          # pot bottom below the counter top: the near rim hides it
            m = m & ~rim
        out[k] = m
    return out

def finger_point(hand, sg, g_half, dz):
    """a point on finger sg (-1/+1) of the recorded hand, dz above (+) or below (-) the hand centre (units)."""
    q = np.array(hand, float).copy()
    if PARAMS.get('fax', 0) == 0:
        q[0] += sg * g_half
    else:
        q[1] += sg * g_half
    q[2] += dz
    return q

def render_videos(OUT, IN, poses, M, t, state):
    """camera.mp4: the first frame as background (pot inpainted out), the simulated pot and the recorded
    gripper drawn on it. novel.mp4: the same simulated motion from a clearly different viewpoint."""
    import imageio.v2 as iio
    first = cv2.imread(os.path.join(IN, 'first.png'))
    pm = cv2.imread(os.path.join(IN, 'mask_pot.png'), cv2.IMREAD_GRAYSCALE) > 127
    pm_d = cv2.dilate(pm.astype(np.uint8), np.ones((5, 5), np.uint8))
    bg = cv2.inpaint(first, pm_d, 5, cv2.INPAINT_TELEA)
    pot_col = first[pm].mean(axis=0) if pm.any() else np.array([200, 180, 120.0])
    # novel camera: orbit about 75 degrees around the scene, looking at its centre
    centre = np.array([2.6, 2.4, 1.3])
    phi0 = np.arctan2(0.74, -0.66) + np.deg2rad(75)
    eye = centre + 6.5 * np.array([np.cos(phi0), np.sin(phi0), 0.0]) + np.array([0, 0, 2.0])
    fwd = centre - eye; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    Fo = 230.0
    def proj_nov(X):
        d_ = np.atleast_2d(X) - eye
        x = d_ @ right; y = d_ @ up; z = d_ @ fwd
        return np.c_[112 + Fo * x / z, 112 - Fo * y / z]
    def state_at(tt):
        i = int(np.clip(np.searchsorted(t, tt, side='right') - 1, 0, len(t) - 1))
        j = min(i + 1, len(t) - 1)
        w = 0.0 if j == i else float(np.clip((tt - t[i]) / (t[j] - t[i]), 0, 1))
        return state[i] * (1 - w) + state[j] * w
    sx0, sx1 = PARAMS['sink'][0]; sy0, sy1 = PARAMS['sink'][1]
    cam_frames, nov_frames = [], []
    ring = np.c_[np.cos(np.linspace(0, 2 * np.pi, 48, endpoint=False)), np.sin(np.linspace(0, 2 * np.pi, 48, endpoint=False))]
    for k, (c, Rot) in enumerate(poses):
        s_k = state_at(t[k])
        hand = s_k[:3]; opening = s_k[6]
        g_half = (gap_of(opening, PARAMS) + 0.007) / SCALE            # finger centre offset, units
        # ---- camera view: background, pot silhouette, recorded robot gripper ----
        img = bg.copy()
        mk = M[k]
        out = img.astype(np.float32)
        out[mk] = 0.25 * out[mk] + 0.75 * pot_col
        edge = cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        out[edge] = out[edge] * 0.6
        img = np.clip(out, 0, 255).astype(np.uint8)
        arm_top = (0, 0)
        uh, vh = proj(hand)[0]
        cv2.line(img, arm_top, (int(round(uh)), int(round(vh))), (200, 200, 200), 5)
        for sg in (-1, 1):
            f_top = proj(finger_point(hand, sg, g_half, 0.2))[0]
            f_bot = proj(finger_point(hand, sg, g_half, -0.2))[0]
            cv2.line(img, tuple(np.round(f_top).astype(int)), tuple(np.round(f_bot).astype(int)), (60, 60, 60), 2)
        cv2.rectangle(img, (int(round(uh)) - 6, int(round(vh)) - 4), (int(round(uh)) + 6, int(round(vh)) + 2), (235, 235, 235), -1)
        cam_frames.append(img)
        # ---- novel view: counter, sink rim, recorded gripper, pot ----
        nv = np.full((224, 224, 3), 236, np.uint8)
        counter = np.array([[-0.5, 0.5, Z_TOP], [6.0, 0.5, Z_TOP], [6.0, 4.5, Z_TOP], [-0.5, 4.5, Z_TOP]])
        cv2.fillPoly(nv, [np.round(proj_nov(counter)).astype(np.int32)], (200, 225, 235))
        sink = np.array([[sx0, sy0, Z_TOP], [sx1, sy0, Z_TOP], [sx1, sy1, Z_TOP], [sx0, sy1, Z_TOP]])
        cv2.fillPoly(nv, [np.round(proj_nov(sink)).astype(np.int32)], (120, 130, 135))
        top = np.c_[c[0] + R_POT * ring[:, 0], c[1] + R_POT * ring[:, 1], np.full(48, c[2] + H_POT / 2)]
        bot = np.c_[c[0] + R_POT * ring[:, 0], c[1] + R_POT * ring[:, 1], np.full(48, c[2] - H_POT / 2)]
        pts = proj_nov(np.vstack([top, bot]))
        hull = cv2.convexHull(np.round(pts).astype(np.int32))
        cv2.fillPoly(nv, [hull], (150, 175, 185))
        cv2.polylines(nv, [hull], True, (60, 70, 75), 1)
        for sg in (-1, 1):
            f_top = proj_nov(finger_point(hand, sg, g_half, 0.2))[0]
            f_bot = proj_nov(finger_point(hand, sg, g_half, -0.2))[0]
            cv2.line(nv, tuple(np.round(f_top).astype(int)), tuple(np.round(f_bot).astype(int)), (50, 50, 50), 2)
        hc = proj_nov(hand + np.array([0, 0, 0.1]))[0]
        cv2.circle(nv, tuple(np.round(hc).astype(int)), 4, (90, 90, 90), -1)
        nov_frames.append(nv)
    for name, frames in [('camera.mp4', cam_frames), ('novel.mp4', nov_frames)]:
        w = iio.get_writer(os.path.join(OUT, name), fps=5, codec='libx264', quality=7, pixelformat='yuv420p', macro_block_size=1)
        for f in frames: w.append_data(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        w.close()

def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    mask = cv2.imread(os.path.join(IN, 'mask_pot.png'), cv2.IMREAD_GRAYSCALE) > 127
    r = np.load(os.path.join(IN, 'robot.npz'))
    t, state = r['t'].astype(float), r['state'].astype(float)
    if not mask.any():                      # no pot visible: start from the nominal stove position
        mask = np.zeros_like(mask); mask[60:80, 40:80] = True
    x0, y0, _ = fit_start(mask)
    poses = simulate(x0, y0, t, state)
    M = masks_from_poses(poses, PARAMS)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), pot=M)
    if render:
        render_videos(OUT, IN, poses, M, t, state)

if __name__ == '__main__':
    main()
