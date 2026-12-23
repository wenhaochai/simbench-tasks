"""Rope simulator: a particle rope (position-based dynamics) on the table plane,
pinched and dragged by two jaws that follow the recorded hand position and
gripper opening. Rope is drawn into the camera with a fitted table homography.
Usage: python sim.py IN OUT [--render]"""
import sys, os
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
H_TABLE = np.load(os.path.join(HERE, 'H.npy'))   # table (x,y) in m -> image px
G = 9.81
DT = 0.005            # physics step (s)
R_ROPE = 0.003        # rope radius (m)
R_JAW = 0.009         # jaw pad radius (m); fingers are wide compared with the rope
JAW_LEN = 0.03        # jaw length above the fingertip (m)
N_P = 48              # particles
MU_TABLE = 1.0        # table friction (fraction of tangential motion removed per contact)
ITERS = 20


def img_to_table(H_inv, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H_inv.T
    return p[:, :2] / p[:, 2:]


def table_to_img(xy):
    p = np.c_[xy, np.ones(len(xy))] @ H_TABLE.T
    return p[:, :2] / p[:, 2:]


def initial_rope(mask):
    """Centre-line of the rope in the first frame, as ordered image points."""
    pts = np.argwhere(mask > 0)[:, ::-1].astype(float)  # (u, v) pixels
    c = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    t = (pts - c) @ vt[0]
    # order the pixels along the principal axis and take the mean of each bin
    nb = 60
    edges = np.linspace(t.min(), t.max(), nb + 1)
    centre = []
    for k in range(nb):
        sel = (t >= edges[k]) & (t < edges[k + 1] + (k == nb - 1))
        if sel.any():
            centre.append(pts[sel].mean(0))
    return np.array(centre)


def resample(poly, n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    s = np.linspace(0, d[-1], n)
    return np.c_[np.interp(s, d, poly[:, 0]), np.interp(s, d, poly[:, 1])]


def seg_closest(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    q = a + t[..., None] * ab
    return q


def simulate(hand, grip, t_frames, x0_table, rope_len):
    """hand (T,3), grip (T,) per recorded frame, t_frames (T,). Returns particle
    positions (T,N,3) sampled at recorded frames."""
    N = N_P
    seg = rope_len / (N - 1)
    x = np.zeros((N, 3))
    x[:, :2] = x0_table
    x[:, 2] = R_ROPE
    v = np.zeros_like(x)
    T = len(t_frames)
    out = np.zeros((T, N, 3))
    out[0] = x
    # jaws open along world y; jaw half-separation (centre to mid-line) as a function of gripper value:
    # touching a rope at g ~ 16, closed (empty) at g ~ 3, open at g ~ 49
    def half_of(g):
        return max(0.0, R_JAW + R_ROPE + (g - 16.0) * 0.00067)
    gripped = np.zeros(N, bool)
    grip_off = np.zeros((N, 3))
    for f in range(T - 1):
        t0, t1 = t_frames[f], t_frames[f + 1]
        nsub = max(1, int(round((t1 - t0) / DT)))
        dt = (t1 - t0) / nsub
        for k in range(nsub):
            a = (k + 1) / nsub
            h = hand[f] * (1 - a) + hand[f + 1] * a
            g = grip[f] * (1 - a) + grip[f + 1] * a
            hc = h.copy()
            half = half_of(g)
            jaws = []
            for sgn in (-1, 1):
                base = np.array([hc[0], hc[1] + sgn * half, max(hc[2] - 0.01, R_JAW)])
                top = base + np.array([0, 0, JAW_LEN])
                jaws.append((base, top))
            # external (gravity) and integration
            v[:, 2] -= G * dt
            p = x + v * dt
            for _ in range(ITERS):
                # inextensible distance constraints
                # (even pairs, then odd pairs: each pass touches disjoint particles)
                for start in (0, 1):
                    i = np.arange(start, N - 1, 2)
                    d = p[i + 1] - p[i]
                    L = np.linalg.norm(d, axis=1) + 1e-12
                    corr = (0.5 * (L - seg) / L)[:, None] * d
                    p[i] += corr
                    p[i + 1] -= corr
                # table
                p[:, 2] = np.maximum(p[:, 2], R_ROPE)
                # jaws: push out of jaw capsules
                c_count = np.zeros(N, int)
                for (base, top), j in zip(jaws, range(2)):
                    q = seg_closest(p, base, top)
                    dv = p - q
                    dist = np.linalg.norm(dv, axis=1) + 1e-12
                    hit = dist < (R_JAW + R_ROPE)
                    if hit.any():
                        c_count[hit] += 1
                        nrm = dv[hit] / dist[hit, None]
                        p[hit] = q[hit] + nrm * (R_JAW + R_ROPE)
            contact = c_count >= 1
            # squeezed: the jaws are closed on the rope, so the normal force is
            # large enough for Coulomb friction to carry the rope with the jaws
            squeezed = half <= R_JAW + R_ROPE + 0.002
            centre = hc.copy()
            centre[2] = max(hc[2], R_ROPE)
            if squeezed:
                newly = contact & ~gripped
                if newly.any():
                    grip_off[newly] = p[newly] - centre
                    gripped = gripped | newly
            else:
                gripped = np.zeros(N, bool)   # jaws open: the rope is released
            # friction holds gripped rope with the jaws (rigid while squeezed)
            if gripped.any():
                p[gripped] = centre + grip_off[gripped]
                p[:, 2] = np.maximum(p[:, 2], R_ROPE)
            # table friction: rope lying on the table loses tangential motion
            on_table = (p[:, 2] <= R_ROPE + 1e-4) & ~contact
            if on_table.any():
                dxy = p[on_table, :2] - x[on_table, :2]
                p[on_table, :2] = x[on_table, :2] + dxy * (1 - MU_TABLE * dt * 10)
            v = (p - x) / dt
            v *= 0.999
            x = p
        out[f + 1] = x
    return out


def main():
    IN, OUT = sys.argv[1], sys.argv[2]
    render = '--render' in sys.argv
    os.makedirs(OUT, exist_ok=True)
    r = np.load(os.path.join(IN, 'robot.npz'))
    t = r['t'].astype(float); hand = r['hand'].astype(float); grip = r['gripper'].astype(float)
    T = len(t)
    img = cv2.imread(os.path.join(IN, 'first.png'))
    m0 = cv2.imread(os.path.join(IN, 'mask_rope.png'), 0) > 0
    H_inv = np.linalg.inv(H_TABLE)
    pts = initial_rope(m0.astype(np.uint8) * 255)
    tab = img_to_table(H_inv, pts)
    tab = resample(tab, N_P)
    rope_len = np.linalg.norm(np.diff(tab, axis=0), axis=1).sum()
    P = simulate(hand, grip, t, tab, rope_len)
    rope = np.zeros((T, 480, 640), bool)
    # width of the rope in pixels from the first frame
    area = m0.sum()
    seglen_px = np.linalg.norm(np.diff(table_to_img(tab), axis=0), axis=1).sum()
    width_px = max(3, int(round(area / max(seglen_px, 1))))
    for i in range(T):
        uv = table_to_img(P[i, :, :2]).round().astype(np.int32)
        m = np.zeros((480, 640), np.uint8)
        cv2.polylines(m, [uv], False, 255, thickness=width_px)
        rope[i] = m > 0
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), rope=rope)
    if render:
        # rope colour: median colour of the rope pixels in the first frame
        col = np.median(img[m0], axis=0).astype(np.uint8).tolist() if m0.any() else [200, 220, 230]
        w = cv2.VideoWriter(os.path.join(OUT, 'camera.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
        for i in range(T):
            f = img.copy(); f[rope[i]] = col; w.write(f)
        w.release()
        # novel view: a top-down view of the table plane, same rope motion
        w = cv2.VideoWriter(os.path.join(OUT, 'novel.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
        for i in range(T):
            f = np.full((480, 640, 3), (120, 125, 130), np.uint8)
            cv2.rectangle(f, (0, 0), (639, 479), (90, 95, 100), 6)
            xy = P[i, :, :2]
            uv = np.c_[100 + (xy[:, 1] + 0.4) * 1000, 470 - (xy[:, 0] + 0.25) * 800].round().astype(np.int32)
            cv2.polylines(f, [uv], False, tuple(int(c) for c in col), thickness=8)
            cv2.putText(f, 'top-down', (10, 30), 0, 0.8, (255, 255, 255), 2)
            w.write(f)
        w.release()


if __name__ == '__main__':
    main()
