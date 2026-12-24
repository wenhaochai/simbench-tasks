"""python sim.py IN OUT [--render]     see NOTES.md"""
import os, sys, time
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
import numpy as np, cv2
from scipy.optimize import minimize
from scipy.ndimage import map_coordinates
import geom as G, physics as PH

LAG = G.SC['lag'] * .2      # the video runs this much (s) behind the robot recording


_pm = G.pot_mesh(40)


def front_handle(first, pos):
    """evidence for a handle that points at the camera, as a function of its yaw. Seen on the band of the pot: tan reaches
    further down where the handle is, and the right side of the handle is dark. About 2 for a clear handle, about 0 for none."""
    cam = -G.CAM_R.T @ G.CAM_T; view = np.arctan2(cam[1] - pos[1], cam[0] - pos[0]); ph = np.radians(np.arange(-80, 81, 2.)); f = first.astype(float)

    def strip(dz):
        P = np.stack([G.POT['rr'] * np.cos(view + ph), G.POT['rr'] * np.sin(view + ph), np.full(len(ph), G.POT['H'] - dz)], 1) + pos; uv, _ = G.project(P)
        return np.stack([map_coordinates(f[..., k], [uv[:, 1], uv[:, 0]], order=1, mode='nearest') for k in range(3)], 1)
    rb = np.mean([v[:, 2] - v[:, 0] for v in map(strip, (.0145, .0155, .0165))], 0); g = np.mean([v[:, 1] for v in map(strip, (.006, .008, .010))], 0)

    def score(yaw):
        b = (yaw - view + np.pi / 2) % np.pi - np.pi / 2
        if abs(b) > np.radians(45): return 0.
        q = np.degrees(ph - np.arcsin(np.clip((G.POT['rr'] + .8 * G.POT['hl']) / G.POT['rr'] * np.sin(b), -1, 1))); m = lambda v, lo, hi: v[(q >= lo) & (q <= hi)].mean() if ((q >= lo) & (q <= hi)).any() else 0.
        return np.clip((m(rb, -13, 13) - (m(rb, -40, -19) + m(rb, 19, 40)) / 2) / 20, -1, 1.2) + np.clip((m(g, -10, 9) - m(g, 15, 22) - 12) / 28, -1, 1.2)
    return score


def fit_start(mask, first=None, hidden=None):
    """pose of the pot on the counter (x, y, yaw) from the first frame: its silhouette has to match the mask; a handle that hides
    inside the silhouette because it points at the camera is found by its colour. hidden: pixels (4x) covered by the gripper"""
    seen = True if hidden is None else ~hidden
    Q = 4; M = (cv2.resize(mask.astype(np.uint8) * 255, None, fx=Q, fy=Q, interpolation=cv2.INTER_CUBIC) > 127).astype(np.uint8)
    ys, xs = np.nonzero(mask); u = np.array([(np.percentile(xs, 2) + np.percentile(xs, 98)) / 2, ys.max() - 6])
    cam = -G.CAM_R.T @ G.CAM_T; ray = G.CAM_R.T @ np.array([*(u - G.CAM_C) / G.CAM_F, 1.]); p0 = (cam - ray * cam[2] / ray[2])[:2]
    base = lambda v: np.array([v[0], v[1], G.STOVE_H if G.on_stove(v[0], v[1]) else 0.]); hand = [lambda yaw: 0.]
    cost = lambda v: ((G.silhouette(G.rotz(v[2] * 10), base(v), Q) & seen) != M).sum() / Q ** 2 - 8. * hand[0](v[2] * 10)
    opt = lambda f, v, e, n: minimize(f, v, method='Nelder-Mead', options=dict(initial_simplex=np.vstack([v, v + np.diag(e)]), maxiter=n, xatol=1e-4, fatol=.1))
    b = opt(lambda v: cost([*v, 0.]), p0, [.01, .01], 60).x
    if first is not None: hand[0] = front_handle(first, base(b))
    yaws = np.radians(np.arange(-90, 90, 5)); c = [cost([*b, y / 10]) for y in yaws]; best = None
    for k in np.argsort(c)[:5]:
        r = opt(cost, np.array([*b, yaws[k] / 10]), [.004, .004, .015], 120)
        if best is None or r.fun < best.fun - .5: best = r
    return base(best.x), best.x[2] * 10, best.fun


def load(d):
    z = np.load(os.path.join(d, 'robot.npz')); first = cv2.imread(os.path.join(d, 'first.png')); mask = cv2.imread(os.path.join(d, 'mask_pot.png'), 0) > 127
    return z['t'].astype(float), z['state'].astype(float), first, mask


def finger_meshes():
    out = []
    for sg in (1, -1):
        for lo, hi in G.FINGER:
            l, h = np.array(lo), np.array(hi); ly, hy = sorted((sg * l[1], sg * h[1])); out.append((sg, *G.box_mesh((l[0], ly, l[2]), (h[0], hy, h[2]))))
        l, h = G.FINGER[0]; out.append((sg, *G.box_mesh((l[0] + .002, min(sg * .001, sg * (h[1] - .001)), h[2]), (h[0] - .002, max(sg * .001, sg * (h[1] - .001)), G.TIP_Z))))
    return out


_fm = finger_meshes()


def draw_robot_occluders(b, pose):
    _, _, p, R, g = pose
    for sg, V, F in _fm: b.draw((V + [0, sg * g, 0]) @ R.T + p, F, 1)
    for V, F in _body: b.draw(V @ R.T + p, F, 1)


_body = [G.hull_mesh([(x, y, z) for x, z0 in ((-.026, -.068), (.026, -.075)) for y in (-.050, .050) for z in (z0, z0 - .09)])]


def visible_mask(pose, ss=2):
    """pixels where the pot is the nearest surface (robot, counter and sink edge can hide it)"""
    p, R = pose[0], pose[1]; b = G.ZBuf(224, ss)
    for V, F, m in _pm: b.draw(V @ R.T + p, F, 0)
    draw_robot_occluders(b, pose)
    v = (b.id == 0) & (b.z < G.counter_depth(224, ss) + 1e-4)
    return v.reshape(224, ss, 224, ss).mean((1, 3)) >= .5


def run(IN, par=None, trace=False):
    t, s, first, mask = load(IN)
    rob = PH.Robot(t, s); p, _, g = rob.path(t[0]); b = G.ZBuf(224, 4); draw_robot_occluders(b, (None, None, p, rob.R0, float(g)))
    pos, yaw, err = fit_start(mask, first, b.id >= 0)
    r = PH.simulate(rob, t - LAG, pos, yaw, par, trace=trace)
    return t, s, first, mask, (pos, yaw, err), r


def main():
    IN, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
    t, s, first, mask, start, poses = run(IN)
    M = np.array([visible_mask(p) for p in poses]); np.savez_compressed(os.path.join(OUT, 'masks.npz'), pot=M)
    if '--render' in sys.argv[3:]:
        import render; render.render(OUT, first, mask, start, poses)


if __name__ == '__main__': main()
