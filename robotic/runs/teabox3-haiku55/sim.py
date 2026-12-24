"""Door simulator for the Moss tea-box scene.

Pipeline (all numbers in params.json were fitted offline on /task/dev, see NOTES.md):
 1. Robot -> gripper pixel: linear ridge regression on sin/cos of the joints (fitted on the orange gripper).
 2. Door geometry: the upper door is a rectangle hinged on a fixed axis in a pinhole camera.
    Its silhouette is the projected quad at hinge angle theta.
 3. Door dynamics: one hinge DOF with spring to the closed state, gravity, and a penalty contact
    with the gripper point (the only way the robot acts on the door). theta is integrated in time.
 4. Start state: the closed angle is fitted to the first-frame door mask.
"""
import sys, os, json, argparse
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(HERE, 'params.json')))
CX, CY = 320., 240.
ANG = np.deg2rad(np.arange(-180, 180, 1.0))


def unit(v):
    return v / np.linalg.norm(v)


def vec(x):
    x = np.asarray(x, float)
    return dict(H=x[0:3], a=x[3:6], v=x[6:9], L=x[9], z0=x[10], z1=x[11], f=float(np.exp(x[12])))


GEO = vec(P['geo'])
PRM = {k: float(v) for k, v in P['dyn'].items()}
W = np.asarray(P['W'], float)


def feats(J):
    x = np.deg2rad(J[:, :4])
    cols = [np.ones(len(J)), J[:, 0] / 30, J[:, 1] / 100, J[:, 2] / 100, J[:, 3] / 100, J[:, 4] / 50]
    cols += [np.sin(x[:, i]) for i in range(4)] + [np.cos(x[:, i]) for i in range(4)]
    return np.stack(cols, 1)


def frame_axes(p, th):
    a = unit(p['a'])
    e1 = unit(p['v'] - np.dot(p['v'], a) * a)
    n = np.cross(a, e1)
    return a, np.cos(th) * e1 + np.sin(th) * n


def project(X, f, s=1.0):
    Z = X[:, 2]
    return np.stack([f * X[:, 0] / Z * s + CX * s, f * X[:, 1] / Z * s + CY * s], 1)


def quad3(p, th):
    a, e = frame_axes(p, th)
    H, L, z0, z1 = p['H'], p['L'], p['z0'], p['z1']
    return np.array([H + z0 * a, H + L * e + z0 * a, H + L * e + z1 * a, H + z1 * a])


def quad_px(p, th, s=1.0):
    Q = quad3(p, th)
    if np.any(Q[:, 2] <= 1e-3):
        return None
    return project(Q, p['f'], s)


def fill(q, shape=(480, 640)):
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 1)
    return m > 0


def fit_closed_angle(mask):
    """Start state: hinge angle whose silhouette best matches the first-frame door mask."""
    best, bi = 0.0, -1.0
    for th in ANG:
        q = quad_px(GEO, th)
        if q is None:
            continue
        m = fill(q)
        io = (m & mask).sum() / max((m | mask).sum(), 1)
        if io > bi:
            bi, best = io, th
    # refine
    for th in np.linspace(best - np.deg2rad(2), best + np.deg2rad(2), 41):
        q = quad_px(GEO, th)
        if q is None:
            continue
        m = fill(q)
        io = (m & mask).sum() / max((m | mask).sum(), 1)
        if io > bi:
            bi, best = io, th
    return best


def run(th0, G, prm=PRM, nsub=20, dt=0.1):
    ks, c, I, kc, r, gg = prm['ks'], prm['c'], prm['I'], prm['kc'], prm['r'], prm['gg']
    p = GEO
    f = p['f']
    H = p['H']
    NS, NT = 10, 10
    th, w = th0, 0.0
    out = []
    h = dt / nsub
    for t in range(len(G)):
        g = G[t]
        for _ in range(nsub):
            a, e = frame_axes(p, th)
            s = np.linspace(0, p['L'], NS)
            tt = np.linspace(p['z0'], p['z1'], NT)
            S, T = np.meshgrid(s, tt, indexing='ij')
            Pf = (H[None, None, :] + S[..., None] * e[None, None, :] + T[..., None] * a[None, None, :]).reshape(-1, 3)
            tau = 0.0
            if np.all(np.isfinite(g)):
                U = project(Pf, f)
                d = U - g[None, :]
                dist = np.hypot(d[:, 0], d[:, 1])
                i = int(np.argmin(dist))
                if dist[i] < r:
                    pen = r - dist[i]
                    n = d[i] / max(dist[i], 1e-6)
                    Fimg = kc * pen * n
                    Z = Pf[i, 2]
                    F3 = np.array([Fimg[0] * Z / f, Fimg[1] * Z / f, 0.0])
                    tau += np.dot(a, np.cross(Pf[i] - H, F3))
            C = Pf.mean(0)
            tau += gg * np.dot(a, np.cross(C - H, np.array([0, 1.0, 0])))
            tau += -ks * (th - th0) - c * w
            w += tau / I * h
            th += w * h
        out.append(th)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--render', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    first = cv2.imread(os.path.join(a.inp, 'first.png'))
    mask0 = cv2.imread(os.path.join(a.inp, 'mask_door.png'), 0) > 127
    R = np.load(os.path.join(a.inp, 'robot.npz'))
    J = R['joints']
    G = feats(J) @ W
    th0 = fit_closed_angle(mask0)
    angs = run(th0, G)
    masks = np.stack([fill(quad_px(GEO, th)) if quad_px(GEO, th) is not None else np.zeros((480, 640), bool) for th in angs])
    np.savez_compressed(os.path.join(a.out, 'masks.npz'), door=masks)
    if a.render:
        render(a.out, first, mask0, th0, angs, G)


def render(out, first, mask0, th0, angs, G, fps=10):
    """Visual check only: the door is textured with the first frame and moved by the same
    homography as its silhouette; the robot is a simple orange marker at the gripper point."""
    H_, W_ = 480, 640
    bg = cv2.inpaint(first, (mask0.astype(np.uint8) * 255), 5, cv2.INPAINT_TELEA)
    gray = np.full_like(first, 128)
    src_main = quad_px(GEO, th0).astype(np.float32)

    def cam_main(th):
        q = quad_px(GEO, th)
        return q if q is not None else np.zeros((4, 2))

    def cam_novel(th):
        # same door, seen from a viewpoint turned 35 degrees about the vertical axis at the hinge
        Q = quad3(GEO, th)
        c = np.deg2rad(35)
        Rm = np.array([[np.cos(c), 0, np.sin(c)], [0, 1, 0], [-np.sin(c), 0, np.cos(c)]])
        Qr = (Q - GEO['H']) @ Rm.T + GEO['H']
        Qr[:, 2] += 300.0
        return project(Qr, GEO['f'])

    def write(path, pose, base, marker, shade=None):
        wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W_, H_))
        src = pose(th0).astype(np.float32)
        for k, th in enumerate(angs):
            q = pose(th)
            m = fill(q)
            img = base.copy()
            if shade is None:
                M = cv2.getPerspectiveTransform(src, q.astype(np.float32))
                warped = cv2.warpPerspective(first, M, (W_, H_))
                img[m] = warped[m]
            else:
                img[m] = shade
            if marker and np.all(np.isfinite(G[k])):
                cv2.circle(img, (int(G[k][0]), int(G[k][1])), 14, (40, 90, 230), -1)
            wr.write(img)
        wr.release()

    write(os.path.join(out, 'camera.mp4'), cam_main, bg, True)
    write(os.path.join(out, 'novel.mp4'), cam_novel, gray, False, shade=(90, 120, 150))


if __name__ == '__main__':
    main()
