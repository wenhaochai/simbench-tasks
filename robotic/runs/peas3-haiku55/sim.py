"""Peas-in-scoop simulator (MuJoCo, rigid spheres + kinematic scoop).

Physics: peas are free spheres with gravity, contact and friction. Box and tray are
static walls built from region.png. The scoop is a kinematic open cup placed at the
recorded hand position; its roll is TILT_GAIN * joint6 + TILT_OFF. Peas move only by
contact with the cup, the walls, each other and gravity.
Image mapping (table plane -> pixels) is a hand-fitted affine map, see CAL below.
No video is replayed; the robot arm itself is not drawn in camera.mp4.
"""
import sys, os, argparse
import numpy as np, cv2, mujoco, imageio.v2 as imageio

# ---- calibration (robot frame metres -> pixels), fitted on dev -------------
CAL = dict(U0=129.0, KU=1010.0, V0=190.0, KV=1050.0, XV=0.30, YU=0.0)
PEA_R = 0.005           # pea radius, m (scaled up for speed: fewer, larger peas)
PEA_MASS = 2.0e-4       # kg
PEA_PACK = 60.0         # visible px per pea when sampling the initial pile
TILT_GAIN, TILT_OFF = -1.0, 0.0
CUP_OFF = np.array([0.0, 0.0, -0.0645])   # cup centre relative to hand, m
CUP_HALF = np.array([0.035, 0.03, 0.035])  # half sizes (x, y, z), m
CUP_T = 0.002
SUB = 50               # physics substeps per frame (dt 0.1 s / SUB)
SETTLE = 1.5           # s of settling before frame 0
G_TOTAL = 200.0        # grams of peas in the start pile + tray (from scale.npz on dev)
WALL_H = 0.2           # container walls, m (tall so the pile cannot spill over the rim)


def img2world(u, v):
    y = (u - CAL['U0']) / CAL['KU'] + CAL['YU']
    x = CAL['XV'] + (v - CAL['V0']) / CAL['KV']
    return x, y


def world2img(x, y, z):
    u = CAL['U0'] + CAL['KU'] * (y - CAL['YU'])
    v = CAL['V0'] + CAL['KV'] * (x - CAL['XV'])
    return u, v


def comps(region):
    n, lab, st, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 500:
            continue
        m = (lab == i).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        out.append((m.astype(bool), box))
    return out


def build_xml(walls, peas_xyz, wall_h):
    g = []
    # walls: rectangle footprints (world xy) -> four thin boxes each
    for k, (corners, h) in enumerate(zip(walls, wall_h)):
        pts = [img2world(u, v) for u, v in corners]
        for i in range(4):
            (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % 4]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            L = np.hypot(x1 - x0, y1 - y0)
            ang = np.degrees(np.arctan2(y1 - y0, x1 - x0))
            g.append(f'<geom type="box" size="{L/2:.5f} 0.004 {h/2:.5f}" pos="{cx:.5f} {cy:.5f} {h/2:.5f}" '
                     f'euler="0 0 {ang:.3f}" friction="0.6 0.005 0.0001" contype="1" conaffinity="1"/>')
    body = []
    for i, p in enumerate(peas_xyz):
        body.append(f'<body name="p{i}" pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}"><freejoint/>'
                    f'<geom type="sphere" size="{PEA_R}" mass="{PEA_MASS}" friction="0.6 0.005 0.0001" '
                    f'solref="0.004 1" condim="3"/></body>')
    cx, cy, cz = CUP_HALF
    cup = [f'<geom type="box" size="{cx} {cy} {CUP_T}" pos="0 0 {-cz}" friction="0.6 0.005 0.0001"/>']
    for sx, sy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        size = [cx, cy, cz]
        pos = [0, 0, 0]
        if sx:
            size = [CUP_T, cy, cz]; pos = [sx * cx, 0, 0]
        else:
            size = [cx, CUP_T, cz]; pos = [0, sy * cy, 0]
        cup.append(f'<geom type="box" size="{size[0]} {size[1]} {size[2]}" pos="{pos[0]} {pos[1]} {pos[2]}" '
                   f'friction="0.6 0.005 0.0001"/>')
    xml = f'''<mujoco><option timestep="0.002" gravity="0 0 -9.81" iterations="20"/>
<worldbody><geom type="plane" size="1 1 0.1" pos="0 0 0" friction="0.6 0.005 0.0001"/>
{''.join(g)}
<body name="cup" mocap="true" pos="0 0 0"><geom type="box" size="0.001 0.001 0.001" contype="0" conaffinity="0"/>
<body name="cupbody">{''.join(cup)}</body></body>
{''.join(body)}
</worldbody></mujoco>'''
    return xml


def quat_x(a):
    return np.array([np.cos(a / 2), np.sin(a / 2), 0.0, 0.0])


def run(inp, out, render):
    r = np.load(os.path.join(inp, 'robot.npz'))
    T = len(r['t'])
    hand = r['hand']; joints = r['joints']
    first = cv2.imread(os.path.join(inp, 'first.png'))
    pm = cv2.imread(os.path.join(inp, 'mask_peas.png'), 0) > 0
    region = cv2.imread(os.path.join(inp, 'region.png'), 0) > 0
    H, W = region.shape

    cs = comps(region)
    walls = [b for _, b in cs]
    wall_h = [WALL_H for _ in cs]
    # initial pea positions: sample the peas mask, drop them into the box
    rng = np.random.default_rng(0)
    vv, uu = np.nonzero(pm & region)
    n = max(10, int(len(uu) / PEA_PACK))
    idx = rng.choice(len(uu), n, replace=True)
    pts = np.stack([uu[idx] + rng.uniform(-2, 2, n), vv[idx] + rng.uniform(-2, 2, n)], 1)
    xy = np.array([img2world(u, v) for u, v in pts])
    z0 = 0.02 + rng.uniform(0, 0.12, n)
    peas0 = np.column_stack([xy, z0])

    xml = build_xml(walls, peas0, wall_h)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mocap = model.body('cup').mocapid[0]
    jp = [model.body(f'p{i}').jntadr[0] for i in range(n)]
    # helper to set cup pose
    def set_cup(h, phi):
        data.mocap_pos[mocap] = h + CUP_OFF
        data.mocap_quat[mocap] = quat_x(phi)
    data.mocap_pos[mocap] = np.array([0.0, 0.0, -1.0])   # scoop parked away while the pile settles
    mujoco.mj_forward(model, data)
    for _ in range(int(SETTLE / model.opt.timestep)):
        mujoco.mj_step(model, data)
    set_cup(hand[0], TILT_GAIN * joints[0, 5] + TILT_OFF)
    # the settled pile is the start state; the cup starts at hand[0]
    pos = np.zeros((T, n, 3), np.float32)
    h_prev = hand[0]; phi_prev = TILT_GAIN * joints[0, 5] + TILT_OFF
    for f in range(T):
        h1 = hand[f]; phi1 = TILT_GAIN * joints[f, 5] + TILT_OFF
        for s in range(SUB):
            a = (s + 1) / SUB
            set_cup(h_prev + a * (h1 - h_prev), phi_prev + a * (phi1 - phi_prev))
            mujoco.mj_step(model, data)
        h_prev, phi_prev = h1, phi1
        q = data.qpos
        pos[f] = np.stack([q[model.jnt_qposadr[j]:model.jnt_qposadr[j] + 3] for j in jp])

    # ---- render peas as discs in pixels, restricted to region ----
    rad = max(2, int(round(PEA_R * CAL['KU'])))
    masks = np.zeros((T, H, W), bool)
    # scale: grams in the tray = total mass * share of peas in the tray (tray = region part not holding the start pile)
    tray_m = np.zeros((H, W), bool)
    for m_c, _ in cs:
        if not (m_c & pm).any():
            tray_m |= m_c
    grams = np.zeros(T, np.float32)
    for f in range(T):
        m = np.zeros((H, W), np.uint8)
        for x, y, z in pos[f]:
            u, v = world2img(x, y, z)
            if 0 <= u < W and 0 <= v < H:
                cv2.circle(m, (int(round(u)), int(round(v))), rad, 1, -1)
        masks[f] = m.astype(bool) & region
        grams[f] = G_TOTAL * (masks[f] & tray_m).sum() / max(1, masks[f].sum())
    frames = None
    if render:
        frames = []
        for f in range(T):
            img = first.copy()
            img[masks[f]] = (0, 0, 255)
            frames.append(img)
    return masks, grams, frames, first


def novel_view(frames, H, W):
    # a clearly different viewpoint: the same overlays seen through a perspective warp of the image plane
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[0.12 * W, 0.06 * H], [0.9 * W, 0.0], [W, H], [0, 0.94 * H]])
    Hm = cv2.getPerspectiveTransform(src, dst)
    return [cv2.warpPerspective(f, Hm, (W, H)) for f in frames]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--render', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    masks, grams, frames, first = run(a.inp, a.out, a.render)
    np.savez_compressed(os.path.join(a.out, 'masks.npz'), peas=masks)
    np.savez_compressed(os.path.join(a.out, 'scale.npz'), grams=grams)
    if a.render:
        H, W = frames[0].shape[:2]
        for name, seq in [('camera.mp4', frames), ('novel.mp4', novel_view(frames, H, W))]:
            w = imageio.get_writer(os.path.join(a.out, name), fps=10, codec='libx264', macro_block_size=1)
            for f in seq:
                w.append_data(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            w.close()


if __name__ == '__main__':
    main()
