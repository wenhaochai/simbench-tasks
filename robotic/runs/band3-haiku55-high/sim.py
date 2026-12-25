"""Rubber-band simulator.

The band is a closed chain of particles (position based dynamics, XPBD style):
stretch constraints between neighbours, hard contacts with the table, the pillars
and the two gripper jaws, and Coulomb friction. The robot only moves the jaws
(kinematic bodies) along the recorded hand path; the band moves only through
contact, friction, gravity and its own elasticity.

Usage: python sim.py IN OUT [--render]
  IN : first.png, mask_band.png, robot.npz
  OUT: masks.npz (band, bool (T,480,640)); with --render also camera.mp4, novel.mp4
"""
import sys, os
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot

W, H = 640, 480
DBG = None                        # optional debug log (list), None in normal runs

# ----------------------------------------------------------------------------
# Fitted scene constants (camera, table, pillars). See NOTES.md.
# ----------------------------------------------------------------------------
CAM = dict(f=555.569)             # focal length (px); principal point at image centre
# world (base frame, z up) -> camera: rotation vector and translation
CAM_POSE = dict(
    rv=[1.631408, 1.944685, -0.629188],
    t=[0.011463, -0.145213, 0.518481],
)
ZT = -0.067                       # table height in base frame (m)
PILLARS = [                       # x, y, radius, height (m) above the table
    (0.325, -0.032, 0.022, 0.139),
    (0.328, -0.001, 0.022, 0.139),
    (0.310, 0.085, 0.022, 0.139),
]

BAND = dict(
    n=100,                        # particles on the band
    radius=0.0022,                # particle / contact radius (m)
    mass=0.004,                   # total mass (kg)
    k_seg=600.0,                  # stretch stiffness per segment (N/m)
    damping=0.2,                  # velocity damping (1/s)
    width_px=10,                  # drawn width of the band in the image (px)
    mu_table=0.8,                 # band-table friction
    mu_jaw=1.0,                   # band-jaw friction
    mu_pillar=0.5,                # band-pillar friction
    dt=0.001,                     # substep (s)
    iters=4,                      # constraint iterations per substep
)

GRIP = dict(
    phi0=np.deg2rad(53.0),        # closing direction = hand pan + phi0 (rad)
    g_closed=1.31, g_open=25.0,   # gripper reading range
    u_fixed=-0.0090,              # fixed jaw inner face along the closing axis from the hand point (m)
    gap_open=0.030,               # jaw gap (face to face) when open (m)
    gap_closed=0.0030,            # jaw gap when closed (m)
    jaw_half_w=0.030,             # jaw half width (m)
    jaw_thick=0.004,              # jaw thickness (m)
    jaw_low=-0.080,               # jaw tip below the hand point (m)
    jaw_top=0.030,                # jaw top above the hand point (m)
    jaw_speed=0.6,                # max jaw speed (m/s)
    off=(0.0, 0.0, 0.0),          # extra offset of the hand point (m)
)


def camera_matrices(cam=None, pose=None):
    cam = cam or CAM
    pose = pose or CAM_POSE
    K = np.array([[cam['f'], 0, W / 2.0], [0, cam['f'], H / 2.0], [0, 0, 1.0]])
    R = Rot.from_rotvec(pose['rv']).as_matrix()
    t = np.asarray(pose['t'], float)
    return K, R, t


def project(X, cam=None, pose=None):
    K, R, t = camera_matrices(cam, pose)
    Xc = X @ R.T + t
    u = Xc @ K.T
    return u[:, :2] / u[:, 2:3]


def image_to_table(uv, z, cam=None, pose=None):
    """Back-project pixels onto the horizontal plane at height z (base frame)."""
    K, R, t = camera_matrices(cam, pose)
    uv = np.asarray(uv, float).reshape(-1, 2)
    rays = np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))]
    dirs = rays @ R                           # world-frame ray directions
    C = -R.T @ t                              # camera centre in world
    s = (z - C[2]) / dirs[:, 2]
    P = C[None] + dirs * s[:, None]
    return P[:, :2]


# ----------------------------------------------------------------------------
# Band initial state from the first frame
# ----------------------------------------------------------------------------
def band_centerline(mask, n=400):
    m = mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    order = sorted(range(len(cs)), key=lambda i: -cv2.contourArea(cs[i]))
    outer = cs[order[0]][:, 0, :].astype(float)
    inner = cs[order[1]][:, 0, :].astype(float) if len(order) > 1 else outer
    ctr = outer.mean(0)
    th = np.linspace(-np.pi, np.pi, n, endpoint=False)

    def radial(poly):
        ang = np.arctan2(poly[:, 1] - ctr[1], poly[:, 0] - ctr[0])
        r = np.hypot(poly[:, 1] - ctr[1], poly[:, 0] - ctr[0])
        o = np.argsort(ang)
        ang, r = ang[o], r[o]
        ang = np.r_[ang - 2 * np.pi, ang, ang + 2 * np.pi]
        r = np.r_[r, r, r]
        return np.interp(th, ang, r)

    ro, ri = radial(outer), radial(inner)
    rc = (ro + ri) / 2
    return np.c_[ctr[0] + np.cos(th) * rc, ctr[1] + np.sin(th) * rc]


def resample_closed(P, n):
    Q = np.r_[P, P[:1]]
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    u = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(u, s, Q[:, 0]), np.interp(u, s, Q[:, 1])]


def band_loop_world(mask, n_nodes, band=BAND):
    c = band_centerline(mask)
    xy = image_to_table(c, ZT + band['radius'])
    return resample_closed(xy, n_nodes)


# ----------------------------------------------------------------------------
# Robot motion (recorded hand path and gripper reading)
# ----------------------------------------------------------------------------
class Robot:
    def __init__(self, rob, grip=GRIP):
        self.t = np.asarray(rob['t'], float)
        self.hand = np.asarray(rob['hand'], float)
        self.g = np.asarray(rob['gripper'], float)
        self.pan = np.asarray(rob['joints'], float)[:, 0] * np.pi / 180.0
        self.grip = grip

    def at(self, t):
        hp = np.array([np.interp(t, self.t, self.hand[:, k]) for k in range(3)])
        hp = hp + np.asarray(self.grip['off'], float)
        g = np.interp(t, self.t, self.g)
        phi = np.interp(t, self.t, self.pan) + self.grip['phi0']
        frac = np.clip((g - self.grip['g_closed']) / (self.grip['g_open'] - self.grip['g_closed']), 0, 1)
        gap = self.grip['gap_closed'] + frac * (self.grip['gap_open'] - self.grip['gap_closed'])
        return hp, phi, gap


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
def jaw_boxes(hp, phi, gap_state, grip):
    """Two jaw boxes (centre, closing axis, width axis, half sizes) for the current pose."""
    d = np.array([np.cos(phi), np.sin(phi), 0.0])
    p = np.array([-np.sin(phi), np.cos(phi), 0.0])
    th = grip['jaw_thick']; uf = grip['u_fixed']
    z0 = hp[2] + grip['jaw_low']; z1 = hp[2] + grip['jaw_top']
    zc = 0.5 * (z0 + z1); zh = 0.5 * (z1 - z0)
    out = []
    for (u0, u1) in ((uf - th, uf), (uf + gap_state, uf + gap_state + th)):
        cu = 0.5 * (u0 + u1)
        c = np.array([hp[0] + d[0] * cu, hp[1] + d[1] * cu, zc])
        out.append(dict(c=c, d=d, p=p, hu=0.5 * (u1 - u0), hv=grip['jaw_half_w'], hw=zh))
    return out


def simulate(loop_xy, robot, frame_times, band=BAND, grip=GRIP):
    """Return band particle positions at the requested times: (T, N, 3)."""
    n = len(loop_xy)
    r = band['radius']
    m_node = band['mass'] / n
    w_inv = 1.0 / m_node
    x = np.c_[loop_xy, np.full(n, ZT + r)].astype(float)
    v = np.zeros_like(x)
    rest = np.linalg.norm(np.roll(x, -1, axis=0) - x, axis=1)
    alpha_s = 1.0 / band['k_seg']
    ev = np.arange(0, n, 2)
    od = np.arange(1, n, 2)
    pil = np.array(PILLARS, float)
    gvec = np.array([0.0, 0.0, -9.81])
    dt = band['dt']
    damp = np.exp(-band['damping'] * dt)
    mu_t, mu_j, mu_p = band['mu_table'], band['mu_jaw'], band['mu_pillar']
    out = np.zeros((len(frame_times), n, 3))

    t_now = float(frame_times[0])
    frame_times = np.asarray(frame_times, float)
    hp, phi, gap = robot.at(t_now)
    gap_state = gap
    jb_prev = jaw_boxes(hp, phi, gap_state, grip)
    for fi, tf in enumerate(frame_times):
        while t_now < tf - 0.5 * dt:
            h = dt
            hp, phi, gap_t = robot.at(t_now + h)
            step = np.clip(gap_t - gap_state, -grip['jaw_speed'] * h, grip['jaw_speed'] * h)
            gap_state += step
            jb = jaw_boxes(hp, phi, gap_state, grip)
            jdisp = [b['c'] - q['c'] for b, q in zip(jb, jb_prev)]
            jb_prev = jb
            phi_s = phi
            d_hat = np.array([np.cos(phi_s), np.sin(phi_s)])
            p_hat = np.array([-d_hat[1], d_hat[0]])
            uf = grip['u_fixed']; jhw = grip['jaw_half_w']
            jz0 = hp[2] + grip['jaw_low']; jz1 = hp[2] + grip['jaw_top']

            x_prev = x.copy()
            v += gvec * h
            v *= damp
            x = x + h * v
            pn_tab = np.zeros(n)
            pn_jaw = np.zeros(n)
            pn_pil = np.zeros(n)
            for it in range(band['iters']):
                # stretch: XPBD distance constraints, two colours
                for idx in (ev, od):
                    j = (idx + 1) % n
                    dvec = x[j] - x[idx]
                    dl = np.linalg.norm(dvec, axis=1) + 1e-12
                    C = dl - rest[idx]
                    nrm = dvec / dl[:, None]
                    wsum = 2 * w_inv
                    dlam = -C / (wsum + alpha_s / (h * h))
                    corr = dlam[:, None] * nrm
                    x[idx] -= w_inv * corr
                    x[j] += w_inv * corr
                # table
                dz = (ZT + r) - x[:, 2]
                msk = dz > 0
                if msk.any():
                    x[msk, 2] += dz[msk]
                    pn_tab[msk] += dz[msk]
                # pillars: vertical cylinders with a flat top
                for (px, py, pr, ph) in pil:
                    rr = pr + r
                    dxy = x[:, :2] - np.array([px, py])
                    dd = np.linalg.norm(dxy, axis=1) + 1e-12
                    inside = (dd < rr) & (x[:, 2] < ZT + ph + r)
                    if inside.any():
                        pen = rr - dd[inside]
                        x[inside, :2] += dxy[inside] / dd[inside][:, None] * pen[:, None]
                        pn_pil[inside] += pen
                # jaws: a 1-D model along the closing axis d. Particles in the jaw zone
                # are kept in the gap between the fixed face (uf) and the moving face
                # (uf + gap). A gap below the band diameter squeezes the particle; the
                # overlap then counts as normal load for the friction clamp.
                if True:
                    rel_xy = x[:, :2] - hp[:2]
                    a_ = rel_xy @ d_hat
                    b_ = rel_xy @ p_hat
                    zone = ((np.abs(b_) < jhw + r) & (x[:, 2] > jz0 - r) & (x[:, 2] < jz1 + r)
                            & (a_ > uf - r) & (a_ < uf + gap_state + r))
                    if zone.any():
                        lo = uf + r; hi = uf + gap_state - r
                        if hi >= lo:
                            tgt = np.clip(a_[zone], lo, hi)
                            pn_jaw[zone] += np.abs(tgt - a_[zone]) 
                        else:
                            tgt = np.full(int(zone.sum()), 0.5 * (lo + hi))
                            pn_jaw[zone] += np.abs(tgt - a_[zone]) + (lo - hi)
                        corr = (tgt - a_[zone])
                        x[zone, 0] += corr * d_hat[0]
                        x[zone, 1] += corr * d_hat[1]
            # --- friction: tangential slip clamped by mu * accumulated normal correction ---
            disp = x - x_prev
            g_term = 9.81 * h * h
            tab = pn_tab > 0
            if tab.any():
                lim = mu_t * (pn_tab[tab] + g_term)
                tg = disp[tab, :2]
                sl = np.linalg.norm(tg, axis=1)
                sc = np.minimum(1.0, lim / np.maximum(sl, 1e-12))
                x[tab, :2] = x_prev[tab, :2] + tg * sc[:, None]
            x[:, 2] = np.maximum(x[:, 2], ZT + r)
            v = (x - x_prev) / h
            # jaw friction, velocity level: damp the tangential velocity of pinched nodes
            # relative to the jaw, by at most mu * (normal correction) / h. Dissipative only.
            jm = pn_jaw > 0
            if jm.any():
                ids = np.where(jm)[0]
                nd = jb[0]['d']
                vj = jdisp[0] / h
                vr = v[ids] - vj[None]
                vt = vr - (vr @ nd)[:, None] * nd[None]
                sl = np.linalg.norm(vt, axis=1)
                cap = mu_j * pn_jaw[ids] / h
                sc = np.minimum(1.0, cap / np.maximum(sl, 1e-12))
                v[ids] -= vt * sc[:, None]
            if DBG is not None:
                DBG.append((round(t_now, 4), float(np.linalg.norm(v, axis=1).max()), float(np.linalg.norm(x - x_prev, axis=1).max()), int(pn_jaw.astype(bool).sum()), int(pn_tab.astype(bool).sum())))
            t_now += h
        out[fi] = x
    return out


def render_band(verts, width_px=BAND['width_px'], cam=None, pose=None):
    m = np.zeros((H, W), np.uint8)
    uv = project(verts, cam, pose)
    pts = np.round(uv).astype(np.int32)
    cv2.polylines(m, [pts], True, 1, int(width_px))
    return m.astype(bool)


def run(first_mask, rob, frame_times=None, band=BAND, grip=GRIP):
    robot = Robot(rob, grip)
    if frame_times is None:
        frame_times = robot.t
    loop = band_loop_world(first_mask, band['n'], band)
    return simulate(loop, robot, frame_times, band, grip)


def draw_camera_video(path, verts, bg, fps=10):
    """Band (red) and pillars (outlines) drawn over the first frame, seen from the fitted camera."""
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    pil_uv = []
    for (px, py, pr, ph) in PILLARS:
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = np.c_[px + pr * np.cos(ang), py + pr * np.sin(ang), np.full(24, ZT)]
        top = ring.copy(); top[:, 2] += ph
        pil_uv.append((project(ring), project(top)))
    for k, v in enumerate(verts):
        frame = bg.copy()
        ov = frame.copy()
        uv = np.round(project(v)).astype(np.int32)
        cv2.polylines(ov, [uv], True, (0, 0, 255), int(BAND['width_px']))
        frame = cv2.addWeighted(ov, 0.6, frame, 0.4, 0)
        for lo, hi in pil_uv:
            cv2.polylines(frame, [np.round(lo).astype(np.int32)], True, (255, 255, 0), 1)
            cv2.polylines(frame, [np.round(hi).astype(np.int32)], True, (255, 255, 0), 1)
        cv2.putText(frame, f't={k / fps:.1f}s', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        vw.write(frame)
    vw.release()


def draw_novel_video(path, verts, hands, fps=10):
    """Top-down view of the table: band, pillars, jaws and hand point."""
    S = 1500.0                          # px per metre
    ox, oy = -0.10, 0.30                # world (x, y) at image (0, 0) top-left
    def to_px(xy):
        return np.c_[(xy[:, 0] - ox) * S, (oy - xy[:, 1]) * S]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    for k, v in enumerate(verts):
        img = np.full((H, W, 3), 245, np.uint8)
        for (px, py, pr, ph) in PILLARS:
            cv2.circle(img, tuple(int(q) for q in to_px(np.array([[px, py]]))[0]), int(pr * S), (120, 120, 120), -1)
        p = np.round(to_px(v[:, :2])).astype(np.int32)
        cv2.polylines(img, [p], True, (0, 0, 220), 6)
        hp = hands[min(k, len(hands) - 1)]
        cv2.circle(img, tuple(int(q) for q in to_px(hp[None, :2])[0]), 6, (0, 160, 0), -1)
        cv2.putText(img, f't={k / fps:.1f}s', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        vw.write(img)
    vw.release()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    if len(args) != 2:
        print(__doc__)
        sys.exit(1)
    IN, OUT = args
    os.makedirs(OUT, exist_ok=True)
    mask0 = cv2.imread(os.path.join(IN, 'mask_band.png'), 0) > 0
    rob = dict(np.load(os.path.join(IN, 'robot.npz')))
    robot = Robot(rob)
    loop = band_loop_world(mask0, BAND['n'])
    verts = simulate(loop, robot, robot.t)
    masks = np.stack([render_band(v) for v in verts])
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), band=masks)
    if render:
        bg = cv2.imread(os.path.join(IN, 'first.png'), 1)
        if bg is None or bg.shape[:2] != (H, W):
            bg = np.full((H, W, 3), 128, np.uint8)
        draw_camera_video(os.path.join(OUT, 'camera.mp4'), verts, bg)
        hands = np.array([robot.at(t)[0] for t in robot.t])
        draw_novel_video(os.path.join(OUT, 'novel.mp4'), verts, hands)


if __name__ == '__main__':
    main()
