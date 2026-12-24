"""Pea-pouring simulator (see NOTES.md).

usage: python sim.py IN OUT [--render]

Physics: MuJoCo. Peas are spheres (free bodies) that move only by gravity, contact and
friction. The scoop is a kinematic cup (mocap body) placed at the recorded hand position
plus a fixed offset and tilted by the wrist joint. Box and tray are static walls built
from region.png through a fixed camera mapping (world -> image).
"""
import os
import sys
import math
import numpy as np
import cv2
import mujoco

# ---------------- parameters -------------------------------------------------
PEA_R = 0.006             # radius of a simulated pea ("super-pea", m); real peas are ~3.5 mm
PEA_MASS_G = 1.0          # grams per simulated pea (for the scale output)
LAYERS = 4                # layers of peas in the box at the start
SETTLE_S = 0.5            # settling time before t=0
LIFT0 = 0.15              # during settling the scoop starts 15 cm higher and is lowered into place
DT = 0.003                # physics step, s
ITERS = 30                # solver iterations (CG)
CONTACT_SOLREF = "0.01 1"

# camera mapping: world (base frame, metres) -> image (px)
#   u = U_T + SY*(y - Y_T);  v = V_T + SX*(x - X_T) - SZ*z
U_T, V_T = 312.0, 165.0
X_T, Y_T = 0.29, 0.18
SY, SX, SZ = 1160.0, 950.0, 300.0
PEA_IMG_R = 1.45 * PEA_R * SY   # drawn disc radius, px (footprint of a pea pile)

# scoop (cup) geometry in its own frame, mouth towards +z
CUP_HX, CUP_HY, CUP_H = 0.033, 0.026, 0.105   # cup: floor 10.5 cm below the hand, mouth at the hand (pivot)
CUP_WALL = 0.002
CUP_LIP = 0.012           # height of the low front lip (+x), where peas come in
CUP_SPOUT = 0.02         # height of the pouring side (+y): peas spill over it when the scoop tilts
CUP_OFF_Z = -0.105        # cup floor relative to the hand (floor reaches the box floor when scooping)
PHI0 = 0.2                # tilt offset, rad (spill starts over the tray, not during transport)
PHI_SIGN = 1.0            # tilt = PHI_SIGN * joint[5] + PHI0

BOX_WALL_H = 0.10
TRAY_WALL_H = 0.05
WALL_T = 0.002
TRAY_FILL_Z = 0.05        # peas below this height count as in the tray


def load_inputs(d):
    first = cv2.imread(os.path.join(d, "first.png"))
    peas0 = cv2.imread(os.path.join(d, "mask_peas.png"), cv2.IMREAD_GRAYSCALE) > 0
    region = cv2.imread(os.path.join(d, "region.png"), cv2.IMREAD_GRAYSCALE) > 0
    rob = np.load(os.path.join(d, "robot.npz"))
    return first, peas0, region, rob


def split_region(region, peas0):
    """Return (box_mask, tray_mask): the region component with the peas is the box."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(region.astype(np.uint8), connectivity=8)
    comps = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 200]
    if len(comps) == 1:
        return (lab == comps[0]), np.zeros_like(region)
    best = max(comps, key=lambda i: (peas0 & (lab == i)).sum())
    box = lab == best
    other = [i for i in comps if i != best]
    tray = np.isin(lab, other)
    return box, tray


def img_to_world_table(u, v):
    """Inverse of the table-plane (z=0) camera mapping."""
    y = Y_T + (u - U_T) / SY
    x = X_T + (v - V_T) / SX
    return x, y


def world_to_img(x, y, z):
    u = U_T + SY * (y - Y_T)
    v = V_T + SX * (x - X_T) - SZ * z
    return u, v


def polygon_walls(mask, h):
    """Convex polygon of a mask (table plane) -> list of (cx, cy, half_len, angle, h)."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return [], np.zeros((0, 2))
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    poly = cv2.approxPolyDP(hull, 1.5, True)[:, 0, :].astype(float)
    xs, ys = img_to_world_table(poly[:, 0], poly[:, 1])
    pts = np.stack([xs, ys], 1)
    walls = []
    k = len(pts)
    for i in range(k):
        p, q = pts[i], pts[(i + 1) % k]
        d = q - p
        L = np.hypot(*d)
        if L < 1e-4:
            continue
        ang = math.atan2(d[1], d[0])
        cx, cy = (p + q) / 2
        walls.append((cx, cy, L / 2 + WALL_T, ang, h))
    return walls, pts


def build_xml(walls_box, walls_tray, n_pea, pea_pos0, cup_pos, cup_quat):
    geo_walls = []
    for k, (cx, cy, hl, ang, h) in enumerate(walls_box + walls_tray):
        qw, qz = math.cos(ang / 2), math.sin(ang / 2)
        geo_walls.append(
            f'<geom name="w{k}" type="box" size="{hl:.5f} {WALL_T:.5f} {h/2:.5f}" '
            f'pos="{cx:.5f} {cy:.5f} {h/2:.5f}" quat="{qw:.6f} 0 0 {qz:.6f}" friction="0.4 0.005 0.002" solref="{CONTACT_SOLREF}"/>'
        )
    peas = []
    for i in range(n_pea):
        x, y, z = pea_pos0[i]
        peas.append(
            f'<body name="p{i}" pos="{x:.5f} {y:.5f} {z:.5f}"><freejoint/>'
            f'<geom type="sphere" size="{PEA_R}" mass="{PEA_MASS_G/1000:.6f}" friction="0.4 0.005 0.002" solref="{CONTACT_SOLREF}"/></body>'
        )
    cx, cy, cz = cup_pos
    qw, qx, qy, qz = cup_quat
    cup = (
        f'<body name="scoop" mocap="true" pos="{cx:.5f} {cy:.5f} {cz:.5f}" quat="{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}">'
        f'<geom type="box" size="{CUP_HX} {CUP_HY} {CUP_WALL}" pos="0 0 0" friction="0.4" solref="{CONTACT_SOLREF}"/>'
        f'<geom type="box" size="{CUP_WALL} {CUP_HY} {CUP_LIP/2}" pos="{CUP_HX} 0 {CUP_LIP/2}" friction="0.4" solref="{CONTACT_SOLREF}"/>'
        f'<geom type="box" size="{CUP_WALL} {CUP_HY} {CUP_H/2}" pos="{-CUP_HX} 0 {CUP_H/2}" friction="0.4" solref="{CONTACT_SOLREF}"/>'
        f'<geom type="box" size="{CUP_HX} {CUP_WALL} {CUP_SPOUT/2}" pos="0 {CUP_HY} {CUP_SPOUT/2}" friction="0.4" solref="{CONTACT_SOLREF}"/>'
        f'<geom type="box" size="{CUP_HX} {CUP_WALL} {CUP_H/2}" pos="0 {-CUP_HY} {CUP_H/2}" friction="0.4" solref="{CONTACT_SOLREF}"/>'
        '</body>'
    )
    xml = (
        '<mujoco><option timestep="%g" integrator="Euler" solver="CG" iterations="%d" gravity="0 0 -9.81"/>'
        '<worldbody><geom name="table" type="plane" size="2 2 0.1" friction="0.4" solref="%s"/>'
        + "".join(geo_walls) + cup + "".join(peas) + '</worldbody></mujoco>'
    ) % (DT, ITERS, CONTACT_SOLREF)
    return xml


def cup_pose(hand, j5):
    """Cup centre and orientation (quaternion w,x,y,z) from hand position and wrist joint."""
    phi = PHI_SIGN * j5 + PHI0
    # rotation about world x by phi
    qw, qx = math.cos(phi / 2), math.sin(phi / 2)
    R = np.array([[1, 0, 0],
                  [0, math.cos(phi), -math.sin(phi)],
                  [0, math.sin(phi), math.cos(phi)]])
    centre = np.asarray(hand) + R @ np.array([0.0, 0.0, CUP_OFF_Z])
    return centre, (qw, qx, 0.0, 0.0)


def simulate(rob, walls_box, walls_tray, pea_pos0, n_frames, render_cb=None):
    t_rob = np.asarray(rob["t"], float)
    hand = np.asarray(rob["hand"], float)
    j5 = np.asarray(rob["joints"], float)[:, 5]
    n_pea = len(pea_pos0)
    centre0, q0 = cup_pose(hand[0], j5[0])
    xml = build_xml(walls_box, walls_tray, n_pea, pea_pos0, centre0, q0)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mocap_id = model.body("scoop").mocapid[0]
    steps_per_frame = int(round(0.1 / DT))
    settle_steps = int(round(SETTLE_S / DT))
    frames_out = []

    def set_cup(tsim, dz=0.0):
        h = np.array([np.interp(tsim, t_rob, hand[:, k]) for k in range(3)])
        h[2] += dz
        jj = np.interp(tsim, t_rob, j5)
        c, q = cup_pose(h, jj)
        data.mocap_pos[mocap_id] = c
        data.mocap_quat[mocap_id] = q

    # settle with the cup at the start pose
    for st in range(settle_steps):
        set_cup(0.0, dz=LIFT0 * (1.0 - st / settle_steps))
        mujoco.mj_step(model, data)
    for k in range(n_frames):
        tk = k * 0.1
        if k > 0:
            for s in range(steps_per_frame):
                set_cup(tk - 0.1 + (s + 1) * DT)
                mujoco.mj_step(model, data)
        else:
            set_cup(0.0)
        frames_out.append(data.qpos.reshape(-1)[: 7 * n_pea].reshape(n_pea, 7)[:, :3].copy())
        if render_cb is not None:
            render_cb(k, frames_out[-1], data.mocap_pos[mocap_id].copy(), data.mocap_quat[mocap_id].copy())
    return np.stack(frames_out)


def make_masks(P, region_all, tray_mask):
    """P: (T, N, 3) pea centres in world. Returns masks (T,480,640) and grams (T,)."""
    T, N, _ = P.shape
    out = np.zeros((T, 480, 640), bool)
    grams = np.zeros(T)
    for k in range(T):
        u, v = world_to_img(P[k, :, 0], P[k, :, 1], P[k, :, 2])
        m = np.zeros((480, 640), np.uint8)
        ui = np.round(u).astype(int)
        vi = np.round(v).astype(int)
        ok = (ui >= -10) & (ui < 650) & (vi >= -10) & (vi < 490)
        for a, b in zip(ui[ok], vi[ok]):
            cv2.circle(m, (int(a), int(b)), max(1, int(round(PEA_IMG_R))), 1, -1)
        out[k] = (m > 0) & region_all
        inside = tray_mask[np.clip(vi, 0, 479), np.clip(ui, 0, 639)] & (P[k, :, 2] < TRAY_FILL_Z) & ok
        grams[k] = inside.sum() * PEA_MASS_G
    return out, grams


def initial_peas(box_m):
    """Hex-lattice layers of peas filling the box region (no overlaps at t=0)."""
    d = 2 * PEA_R * 1.03
    xs = np.arange(0.15, 0.40, d)
    ys = np.arange(-0.12, 0.08, d * math.sqrt(3) / 2)
    er = cv2.erode(box_m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    pts = []
    for j, yy in enumerate(ys):
        off = (d / 2) if j % 2 else 0.0
        for xx in xs + off:
            u, v = world_to_img(xx, yy, 0.0)
            ui, vi = int(round(u)), int(round(v))
            if 0 <= vi < 480 and 0 <= ui < 640 and er[vi, ui]:
                pts.append((xx, yy))
    pea0 = []
    for L in range(LAYERS):
        for (xx, yy) in pts:
            pea0.append((xx, yy, PEA_R + L * d + 0.0005))
    return np.array(pea0)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    render = "--render" in sys.argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    first, peas0, region, rob = load_inputs(IN)
    box_m, tray_m = split_region(region, peas0)
    walls_box, _ = polygon_walls(box_m, BOX_WALL_H)
    walls_tray, _ = polygon_walls(tray_m, TRAY_WALL_H)

    pea0 = initial_peas(box_m)
    n_frames = len(rob["t"])
    P = simulate(rob, walls_box, walls_tray, pea0, n_frames)
    masks, grams = make_masks(P, box_m | tray_m, tray_m)
    np.savez_compressed(os.path.join(OUT, "masks.npz"), peas=masks)
    np.savez_compressed(os.path.join(OUT, "scale.npz"), grams=grams)
    if render:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from render import render_videos
        render_videos(OUT, first, peas0, P, rob, box_m=box_m, tray_m=tray_m)


if __name__ == "__main__":
    main()
