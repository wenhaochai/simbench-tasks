"""Towel simulator: position-based cloth on a table.
Forces that move the cloth: gravity, cloth springs, table contact with friction,
the press/hand collision spheres of the arms, and jaw contact with Coulomb friction
(a squeezed patch of cloth is carried by the jaws only up to mu * N, see grip_step).
Usage: python sim.py IN OUT [--render]"""
import sys, os
import numpy as np, cv2, imageio_ffmpeg

S = 820.0                      # image px per metre (table plane, top-down)
NX, NY = 22, 14                # particle grid over the towel
MASS = 0.2                     # towel mass (kg), spread over particles
MU_TABLE = 0.5                 # cloth-table friction
MU_JAW = 0.9                   # jaw-cloth friction
JAW_N = 0.8                    # squeeze force per grasped particle (N)
G = 9.81
SUB = 8                        # substeps per 0.1 s frame
ITERS = 10
JAW_OPEN = 0.5                 # gripper value above which the jaws are closed

K_HAND = 350.0                 # image px per metre of hand motion along the arm's lateral axis
U0 = {'_right': 470.0, '_left': 200.0}   # image u (px) of lateral hand position y = 0
V0 = 120.0                     # image v (px) of the arms' working line

def arm_world(hand, arm):
    """Table-plane world position (m) of an arm's hand, mapped into the image frame
    (top-down camera; the arms reach in along the image's horizontal axis).
    Calibrated on dev: u = U0 - K_HAND * y_hand, v = V0."""
    u = U0[arm] - K_HAND * hand[1]
    return np.array([u / S, V0 / S, hand[2]])

def initial_grid(m):
    ys, xs = np.nonzero(m)
    pts = np.c_[xs, ys].astype(np.float32)
    box = cv2.boxPoints(cv2.minAreaRect(pts))
    c = box.mean(0)
    box = box[np.argsort(np.arctan2(box[:, 1] - c[1], box[:, 0] - c[0]))]
    box = np.roll(box, -np.argmin(box.sum(1)), 0)   # box[0] = top-left
    P = np.zeros((NX, NY, 2))
    for i, s in enumerate(np.linspace(0, 1, NX)):
        for j, t in enumerate(np.linspace(0, 1, NY)):
            top = box[0] * (1 - s) + box[1] * s
            bot = box[3] * (1 - s) + box[2] * s
            P[i, j] = top * (1 - t) + bot * t
    return P.reshape(-1, 2) / S

def springs():
    idx = lambda i, j: i * NY + j
    sp = []
    for i in range(NX):
        for j in range(NY):
            if i + 1 < NX: sp.append((idx(i, j), idx(i + 1, j)))
            if j + 1 < NY: sp.append((idx(i, j), idx(i, j + 1)))
            if i + 1 < NX and j + 1 < NY:
                sp.append((idx(i, j), idx(i + 1, j + 1)))
                sp.append((idx(i + 1, j), idx(i, j + 1)))
    return np.array(sp)

def tris():
    idx = lambda i, j: i * NY + j
    T = []
    for i in range(NX - 1):
        for j in range(NY - 1):
            T.append((idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)))
            T.append((idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)))
    return np.array(T)

def run(IN):
    img, m, rob = None, None, np.load(os.path.join(IN, 'robot.npz'))
    img = cv2.imread(os.path.join(IN, 'first.png'))[:, :, ::-1]
    m = cv2.imread(os.path.join(IN, 'mask_towel.png'), 0) > 127
    n = len(rob['t'])
    N = NX * NY
    x = np.zeros((N, 3)); x[:, :2] = initial_grid(m); x[:, 2] = 0.004
    xprev = x.copy()
    sp = springs()
    L0 = np.linalg.norm(x[sp[:, 0]] - x[sp[:, 1]], axis=1)
    mass = MASS / N
    cnt = np.bincount(sp.ravel(), minlength=N).astype(float)
    hands = {a: rob['hand' + a] for a in ['_left', '_right']}
    grip = {a: rob['gripper' + a] for a in ['_left', '_right']}
    held = {'_left': None, '_right': None}   # (particle ids, offsets from jaw)
    dt = 0.1 / SUB
    out = np.zeros((n, 480, 640), bool)
    pos = np.zeros((n, N, 2), np.float32)
    tri = tris()
    for k in range(n):
        for s in range(SUB):
            tips = {a: arm_world(hands[a][min(k, n - 1)], a) for a in hands}
            for a in hands:
                closed = grip[a][k] > JAW_OPEN
                if closed and held[a] is None:
                    d = x - tips[a]
                    sel = np.nonzero((np.abs(d[:, 0]) < 0.025) & (np.abs(d[:, 1]) < 0.025)
                                     & (np.abs(d[:, 2]) < 0.04))[0]
                    held[a] = (sel, x[sel] - tips[a]) if len(sel) else None
                elif not closed:
                    held[a] = None
            # free flight under gravity (velocity implicit in x - xprev)
            x_new = x + (x - xprev) * 0.995
            x_new[:, 2] -= G * dt * dt
            xprev = x
            x = x_new
            # arm collision spheres: hands and press tips push the cloth out
            for a in hands:
                dv = x - tips[a]
                dist = np.linalg.norm(dv, axis=1) + 1e-9
                push = dist < 0.02
                x[push] = tips[a] + dv[push] / dist[push, None] * 0.02
            for it in range(ITERS):
                pa, pb = x[sp[:, 0]], x[sp[:, 1]]
                dvec = pb - pa
                L = np.linalg.norm(dvec, axis=1) + 1e-9
                corr = ((L - L0) / L)[:, None] * dvec * 0.5
                acc = np.zeros_like(x)
                np.add.at(acc, sp[:, 0], corr)
                np.add.at(acc, sp[:, 1], -corr)
                x += acc / np.maximum(cnt, 1)[:, None]
                # jaw contact: squeezed particles follow the jaw only up to Coulomb friction
                for a in hands:
                    if held[a] is not None:
                        sel, off = held[a]
                        d = (tips[a] + off) - x[sel]
                        cap = MU_JAW * JAW_N * dt * dt / mass
                        nd = np.linalg.norm(d, axis=1) + 1e-9
                        x[sel] += d * np.minimum(1, cap / nd)[:, None]
                # table: no penetration, Coulomb-like friction on contact
                below = x[:, 2] < 0
                if below.any():
                    x[below, 2] = 0
                    x[below, :2] -= (x[below, :2] - xprev[below, :2]) * min(1, MU_TABLE)
            # (velocity is implicit in x - xprev)
        # rasterise the projected cloth for this frame
        pix = np.round(x[:, :2] * S).astype(np.int32)
        mk = np.zeros((480, 640), np.uint8)
        for t in tri:
            cv2.fillConvexPoly(mk, pix[t], 1)
        out[k] = mk.astype(bool)
        pos[k] = x[:, :2] * S
    rest = (initial_grid(m) * S).astype(np.float32)
    return img, m, out, pos, rest

def write_video(path, frames, fps=10):
    w = imageio_ffmpeg.write_frames(path, (frames.shape[2], frames.shape[1]), fps=fps,
                                    codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p',
                                    macro_block_size=1)
    w.send(None)
    for f in frames:
        w.send(np.ascontiguousarray(f, dtype=np.uint8))
    w.close()

def main():
    IN, OUT = sys.argv[1], sys.argv[2]
    render = '--render' in sys.argv
    os.makedirs(OUT, exist_ok=True)
    img, m, masks, pos, rest = run(IN)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), towel=masks)
    if render:
        cam = render_frames(img, m, pos, rest)
        write_video(os.path.join(OUT, 'camera.mp4'), cam)
        # novel viewpoint: the same simulated cloth seen from the opposite side of the table
        write_video(os.path.join(OUT, 'novel.mp4'), cam[:, ::-1, ::-1].copy())

def render_frames(img, m, pos, rest):
    """Texture the moving cloth with the first-frame towel pixels: each triangle maps its current
    corners back to its rest corners (affine), and one cv2.remap per frame samples the image."""
    H, W = img.shape[:2]
    bg = cv2.inpaint(img[:, :, ::-1].copy(), cv2.dilate(m.astype(np.uint8) * 255, np.ones((5, 5), np.uint8)), 5, cv2.INPAINT_TELEA)[:, :, ::-1]
    T = tris()
    sr = rest[T].astype(np.float64)                      # (ntri, 3, 2)
    frames = np.zeros((len(pos), H, W, 3), np.uint8)
    for k in range(len(pos)):
        d = pos[k][T].astype(np.float64)                  # (ntri, 3, 2) current corners
        Mh = np.concatenate([d, np.ones((len(T), 3, 1))], 2)
        Bt = np.linalg.pinv(Mh) @ sr                      # (ntri, 3, 2): current (x,y,1) -> rest
        idx = np.full((H, W), -1, np.int32)
        for t in range(len(T)):
            cv2.fillConvexPoly(idx, np.round(d[t]).astype(np.int32), int(t))
        ys, xs = np.nonzero(idx >= 0)
        tt = idx[ys, xs]
        mapx = np.zeros((H, W), np.float32); mapy = np.zeros((H, W), np.float32)
        sx = xs * Bt[tt, 0, 0] + ys * Bt[tt, 1, 0] + Bt[tt, 2, 0]
        sy = xs * Bt[tt, 0, 1] + ys * Bt[tt, 1, 1] + Bt[tt, 2, 1]
        mapx[ys, xs] = sx; mapy[ys, xs] = sy
        warp = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        cov = (idx >= 0)[..., None]
        frames[k] = np.where(cov, warp, bg)
    return frames

if __name__ == '__main__':
    main()
