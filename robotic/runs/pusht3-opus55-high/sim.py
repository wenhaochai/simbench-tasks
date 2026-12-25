"""Simulator of the push-T scene.   python sim.py IN OUT [--render]"""
import sys, os, json
import numpy as np, cv2
from scipy.optimize import least_squares, minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from camera import Camera, SHAPE, silhouette, silhouette_hulls  # noqa: E402
from physics import Sim  # noqa: E402


# ---------------------------------------------------------------- start state from the first frame
def _sd_convex(pts, poly):
    a = poly; b = np.roll(poly, -1, 0); d = b - a
    nrm = np.c_[d[:, 1], -d[:, 0]] / np.linalg.norm(d, axis=1, keepdims=True)
    cen = poly.mean(0); s = np.sign(((cen - a) * nrm).sum(1)); nrm = nrm * (-s[:, None])
    inside = ((pts[:, None, :] - a[None]) * nrm[None]).sum(2).max(1)
    v = pts[:, None, :] - a[None]; tt = np.clip((v * d[None]).sum(2) / (d * d).sum(1)[None], 0, 1)
    dist = np.linalg.norm(v - tt[..., None] * d[None], axis=2).min(1)
    return np.where(inside > 0, dist, inside)


def _boundary(mask):
    m = mask.astype(np.uint8)
    er = cv2.erode(m, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    ys, xs = np.nonzero(m & (1 - er))
    return np.c_[xs, ys].astype(float)


def _iou(a, b):
    i = (a * b).sum(); return i / (a.sum() + b.sum() - i + 1e-9)


def fit_start_pose(cam, mask, shape=SHAPE):
    """pose (x, y, yaw) of the block on the table that best explains the first-frame silhouette."""
    m = mask.astype(float)
    ys, xs = np.nonzero(mask)
    c3 = cam.ray_plane((xs.mean(), ys.mean()), shape[4] / 2)
    L, W, S, W2, h = shape[:5]
    a1, a2 = L * W, W2 * S
    bc = np.array([0, (a1 * W / 2 + a2 * (W + S / 2)) / (a1 + a2)])
    cands = []
    for th in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        p = np.r_[c3[:2] - Rm @ bc, th]
        cands.append((_iou(m, silhouette(cam, p, shape, ss=2)), p))
    cands.sort(key=lambda c: -c[0])
    best = None
    for _, p0 in cands[:4]:
        f = lambda p: 1 - _iou(m, silhouette(cam, p, shape, ss=4))
        r = minimize(f, p0, method='Nelder-Mead',
                     options=dict(initial_simplex=p0 + np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.08]]),
                                  xatol=1e-5, fatol=1e-6, maxiter=300))
        if best is None or r.fun < best[0]: best = (r.fun, r.x)
    pts = _boundary(mask)

    def res(p):
        hs = silhouette_hulls(cam, p, shape)
        return np.minimum(_sd_convex(pts, hs[0]), _sd_convex(pts, hs[1])) + 0.5
    r = least_squares(res, best[1], loss='soft_l1')
    p = r.x
    if _iou(m, silhouette(cam, p, shape, ss=4)) < 1 - best[0] - 0.01: p = best[1]
    return p


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    rob = np.load(os.path.join(IN, 'robot.npz'))
    t = np.asarray(rob['t'], float); tip = np.asarray(rob['tip'], float)
    mask0 = cv2.imread(os.path.join(IN, 'mask_T.png'), cv2.IMREAD_GRAYSCALE) > 127
    cam = Camera()
    pose0 = fit_start_pose(cam, mask0)
    sim = Sim(SHAPE)
    poses, states = sim.run(pose0, t, tip, full=True)
    T = np.zeros((len(t), cam.H, cam.W), bool)
    for i, p in enumerate(poses):
        T[i] = silhouette(cam, p)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), T=T)
    if render:
        import render as R
        first = cv2.cvtColor(cv2.imread(os.path.join(IN, 'first.png'), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        tips = np.array([sim_tip for _, sim_tip in states])
        R.render_videos(OUT, first, mask0, cam, poses, tips, t, sim.P)


if __name__ == '__main__':
    main()
