"""Particle-rope simulator of the rubber band.

The band is a closed chain of N particles with elastic springs along the chain, gravity,
contact with the table (z=0), the three pillars (vertical cylinders) and a gripper contact
sphere that follows the recorded hand point. Contacts are frictional. The camera is a fixed
3x4 projection fitted once from the gripper's image position in the dev videos. The band's
start shape comes from the first frame (mapped to the table plane). Nothing is attached to
the gripper and no path is imposed: the band moves only through contact, friction, gravity
and its own spring forces.
"""
import sys, os
import numpy as np, cv2

P = np.array([[-0.0642, 0.4896, -0.3241, 0.1356],
              [0.6428, 0.0046, -0.466, -0.0493],
              [0.0001, -0.0001, -0.0013, 0.0004]])
G = 9.81
N = 60            # particles in the band
M_BAND = 2e-3     # kg, whole band
T_BAND = 0.3      # N, tension at 50% strain (sets the spring stiffness)
STRAIN = 0.5
MU = 0.6          # Coulomb-like friction on table and pillars
JAW_DRAG = 0.5    # fraction of the sliding velocity kept at gripper contact (friction)
R_GRIP = 0.02     # m, gripper contact sphere
DT = 2.5e-4
DAMP = 0.2        # 1/s, velocity damping
R_BAND = 0.004    # m, band half thickness


# The three green pillars are fixed scene elements (same place in every dev video). Measured once
# from the first frame of dev 1 with find_pillars(): (x, y) of the base on the table, radius, height (m).
PILLARS = [(np.array([0.378, -0.052]), 0.026, 0.087),
           (np.array([0.401, 0.008]), 0.029, 0.107),
           (np.array([0.379, 0.159]), 0.026, 0.092)]
Z_TABLE = 0.0      # m, height of the table (board) in the base frame (fitted)


def table_h():
    return np.c_[P[:, 0], P[:, 1], P[:, 2] * Z_TABLE + P[:, 3]]


def px2xy(H, pts):
    Hi = np.linalg.inv(H)
    q = np.c_[pts, np.ones(len(pts))] @ Hi.T
    return q[:, :2] / q[:, 2:]


def xyz2px(X):
    q = np.c_[X, np.ones(len(X))] @ P.T
    return q[:, :2] / q[:, 2:]


def find_pillars(img):
    """Pillar base (x, y) on the table, radius and top height, from the green blobs of the first frame."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    g = ((hsv[..., 0] > 40) & (hsv[..., 0] < 90) & (hsv[..., 1] > 120) & (hsv[..., 2] > 60)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(g)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 200:
            continue
        xy = px2xy(table_h(), np.array([[x + w / 2.0, y + h]]))[0]
        xy_r = px2xy(table_h(), np.array([[x + w, y + h]]))[0]
        rad = float(np.linalg.norm(xy_r - xy))
        # height: blob height in px divided by the local px-per-metre scale of the table plane
        p0 = xyz2px(np.array([[xy[0], xy[1], 0.0]]))[0]
        p1 = xyz2px(np.array([[xy[0] + 0.01, xy[1], 0.0]]))[0]
        p2 = xyz2px(np.array([[xy[0], xy[1] + 0.01, 0.0]]))[0]
        px_per_m = 100.0 * 0.5 * (np.linalg.norm(p1 - p0) + np.linalg.norm(p2 - p0))
        height = float(np.clip(h / px_per_m, 0.02, 0.3))
        out.append((xy, rad, height))
    return out


def band_loop(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)[:, 0, :].astype(float)
    cc = np.vstack([c, c[:1]])
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cc, axis=0), axis=1))]
    s = np.linspace(0, seg[-1], N, endpoint=False)
    pts = np.c_[np.interp(s, seg, cc[:, 0]), np.interp(s, seg, cc[:, 1])]
    return pts, float(mask.sum()), float(seg[-1])


def simulate(xy0, pillars, hand_t, hand, frame_t):
    n = len(xy0)
    pos = np.c_[xy0, np.full(n, Z_TABLE + R_BAND)]
    vel = np.zeros_like(pos)
    m = M_BAND / n
    l0 = 0.97 * np.linalg.norm(pos - np.roll(pos, -1, axis=0), axis=1)
    k = T_BAND / (STRAIN * l0.mean())
    dt = min(DT, 0.2 * np.sqrt(m / k))      # stable step for the stiffest spring
    out = []
    fi = 0
    steps = int(round(frame_t[-1] / dt)) + 2
    for st in range(steps):
        t = st * dt
        while fi < len(frame_t) and frame_t[fi] <= t + 1e-9:
            out.append(pos.copy())
            fi += 1
        if fi >= len(frame_t):
            break
        h = np.array([np.interp(t, hand_t, hand[:, j]) for j in range(3)])
        hv = (np.array([np.interp(t + dt, hand_t, hand[:, j]) for j in range(3)]) - h) / dt
        # elastic springs along the closed chain
        dvec = np.roll(pos, -1, axis=0) - pos
        L = np.linalg.norm(dvec, axis=1) + 1e-12
        f = (k * (L - l0) / L)[:, None] * dvec
        acc = (f - np.roll(f, 1, axis=0)) / m
        acc[:, 2] -= G
        vel += acc * dt
        vel = np.clip(vel, -2.0, 2.0)
        vel *= (1 - DAMP * dt)
        pos += vel * dt
        # table: normal force and Coulomb-like friction
        low = pos[:, 2] < Z_TABLE + R_BAND
        pos[low, 2] = Z_TABLE + R_BAND
        vel[low, 2] = np.maximum(vel[low, 2], 0)
        vt = vel[low, :2]
        sp = np.linalg.norm(vt, axis=1) + 1e-12
        vel[low, :2] = vt - (vt / sp[:, None]) * np.minimum(sp, MU * G * dt)[:, None]
        # pillars: finite vertical cylinders (side and top contact)
        for c, rad, hp in pillars:
            rr = rad + R_BAND
            dxy = pos[:, :2] - c
            dist = np.linalg.norm(dxy, axis=1) + 1e-12
            inside = np.where((dist < rr) & (pos[:, 2] < Z_TABLE + hp + R_BAND))[0]
            if len(inside):
                above = pos[inside, 2] - (Z_TABLE + hp)
                ontop = above > 0
                # particles above the top face: push up if they are over the disk
                if ontop.any():
                    ii = inside[ontop]
                    pos[ii, 2] = Z_TABLE + hp + R_BAND
                    vel[ii, 2] = np.maximum(vel[ii, 2], 0)
                side = inside[~ontop]
                if len(side):
                    nrm = dxy[side] / dist[side, None]
                    pos[side, :2] = c + nrm * rr
                    vn = np.sum(vel[side, :2] * nrm, axis=1)
                    vel[side, :2] -= np.minimum(vn, 0)[:, None] * nrm
                    vt_ = vel[side, :2] - np.sum(vel[side, :2] * nrm, axis=1)[:, None] * nrm
                    vel[side, :2] -= vt_ * min(1.0, MU * 0.5)
        # gripper contact sphere at the hand point (the point between the finger tips):
        # it pushes the band out and drags the touching part of it along (friction)
        rel = pos - h
        dg = np.linalg.norm(rel, axis=1) + 1e-12
        hitg = np.where(dg < R_GRIP + R_BAND)[0]
        if len(hitg):
            nrm = rel[hitg] / dg[hitg, None]
            pos[hitg] = h + nrm * (R_GRIP + R_BAND)
            dv = vel[hitg] - hv
            vn = np.sum(dv * nrm, axis=1)
            dv = dv - np.minimum(vn, 0)[:, None] * nrm
            dv_t = dv - np.sum(dv * nrm, axis=1)[:, None] * nrm
            dv_t *= JAW_DRAG
            vel[hitg] = hv + dv_t + np.maximum(vn, 0)[:, None] * nrm
    while len(out) < len(frame_t):      # float rounding at the last frame
        out.append(pos.copy())
    return out


def draw(pos_list, width):
    masks = np.zeros((len(pos_list), 480, 640), bool)
    for i, p in enumerate(pos_list):
        m = np.zeros((480, 640), np.uint8)
        q = np.round(xyz2px(p)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(m, [q], True, 1, thickness=width)
        masks[i] = m > 0
    return masks


def render_videos(out, img, pos_list, hand, pillars, width, fps=10):
    """camera.mp4: the recorded view (first frame as background, band and the hand point drawn over it).
    novel.mp4: a top-down view of the table plane with the same simulated motion."""
    h_, w_ = img.shape[:2]
    cam = cv2.VideoWriter(os.path.join(out, 'camera.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w_, h_))
    nov = cv2.VideoWriter(os.path.join(out, 'novel.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (640, 480))
    # top-down view of the table plane: fixed scale, 1000 px per metre; rows follow -x, columns follow +y
    sc = 1000.0
    to_px = lambda xy: np.round(np.stack([(np.asarray(xy)[..., 1] + 0.12) * sc, (0.50 - np.asarray(xy)[..., 0]) * sc], axis=-1)).astype(np.int32)
    for i, p in enumerate(pos_list):
        m = np.zeros((h_, w_), np.uint8)
        q = np.round(xyz2px(p)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(m, [q], True, 1, thickness=width)
        frame = img.copy()
        frame[m > 0] = (0.4 * frame[m > 0] + 0.6 * np.array([255, 255, 255])).astype(np.uint8)
        hu, hv = np.round(xyz2px(hand[i:i + 1])[0]).astype(int)
        cv2.circle(frame, (int(hu), int(hv)), 5, (0, 255, 255), 2)
        cam.write(frame)
        top = np.full((480, 640, 3), 40, np.uint8)
        for c, rad, _ in pillars:
            cv2.circle(top, tuple(int(v) for v in to_px(c)), int(rad * sc), (0, 200, 0), -1)
        qq = to_px(p[:, :2]).reshape(-1, 1, 2)
        cv2.polylines(top, [qq], True, (255, 255, 255), thickness=max(2, width // 2))
        hx, hy = to_px(hand[i, :2])
        cv2.circle(top, (int(hx), int(hy)), 6, (0, 255, 255), 2)
        cv2.putText(top, 'novel view (top-down)', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        nov.write(top)
    cam.release()
    nov.release()


def main():
    inp, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    r = np.load(os.path.join(inp, 'robot.npz'))
    t = r['t'].astype(float)
    hand = r['hand'].astype(float)
    img = cv2.imread(os.path.join(inp, 'first.png'))
    m0 = cv2.imread(os.path.join(inp, 'mask_band.png'), 0) > 127
    pts, area, length = band_loop(m0)
    xy0 = px2xy(table_h(), pts)
    pillars = PILLARS
    width = max(2, int(round(area / max(length, 1.0) / 2)))
    pos_list = simulate(xy0, pillars, t, hand, t)
    band = draw(pos_list, width)
    np.savez_compressed(os.path.join(out, 'masks.npz'), band=band)
    if '--render' in sys.argv:
        render_videos(out, img, pos_list, hand, pillars, width)


if __name__ == '__main__':
    main()
