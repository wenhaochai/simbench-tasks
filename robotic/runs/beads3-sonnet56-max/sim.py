"""python sim.py IN OUT [--render]: simulate the beads from the first frame and the recorded robot motion."""
import os, sys, json, argparse
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import scene, engine

cv2.setNumThreads(1)


def load_params():
    return json.load(open(os.path.join(HERE, 'params.json')))


def unproject(cam, uv, z):
    """Image points -> points on the horizontal plane at height z."""
    d = (uv - cam.c) / cam.f
    u = d.copy()
    for _ in range(5):
        u = d / (1 + cam.k * (u * u).sum(1))[:, None]
    ray = np.c_[u, np.ones(len(u))] @ cam.R
    o = cam.position
    return o + ray * ((z - o[2]) / ray[:, 2])[:, None]


def init_beads(mask, cam, p, seed=0):
    """Fill the red region of the first frame with beads (hexagonal packing, one or more layers)."""
    rng = np.random.default_rng(seed)
    r = p['r']
    m = mask.astype(np.uint8)
    sd = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    sd = np.where(m > 0, sd - 0.5, sd + 0.5).astype(np.float32)
    v, u = np.nonzero(mask)
    if len(u) == 0:   # no red beads in the first frame: one bead far outside the view
        return np.array([[5.0, 5.0, r]], np.float32)
    w = unproject(cam, np.stack([u, v], 1).astype(float), r)
    lo, hi = w[:, :2].min(0) - 3 * r, w[:, :2].max(0) + 3 * r
    s = 2 * r * 1.02
    out = []
    layers = p['layers']
    for k in range(int(np.ceil(layers - 1e-9))):
        ys = np.arange(lo[1], hi[1], s * 0.866) + (k % 2) * s * 0.29
        pts = []
        for j, y in enumerate(ys):
            xs = np.arange(lo[0], hi[0], s) + (j % 2) * s / 2 + (k % 2) * s / 2
            pts.append(np.stack([xs, np.full(len(xs), y), np.full(len(xs), r + k * 1.64 * r)], 1))
        pts = np.concatenate(pts)
        uv, _ = cam.project(pts)
        d = cv2.remap(sd, uv[:, 0].astype(np.float32)[None], uv[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=-10)[0]
        keep = d > p['edge'] + k * p['edge_step']
        frac = min(1.0, layers - k)
        keep &= rng.random(len(pts)) < frac
        out.append(pts[keep])
    x = np.concatenate(out) if out else np.zeros((0, 3))
    x[:, :2] += rng.uniform(-1, 1, (len(x), 2)) * r * p.get('jitter', 0.08)
    if len(x) == 0:
        x = np.array([[5.0, 5.0, r]])
    return x.astype(np.float32)


def run(robot, mask0, params, cam, occ=None, seed=0):
    """One simulation from the first frame to the last. Returns bead positions, bristle tips, visible masks."""
    x0 = init_beads(mask0, cam, params, seed)
    tools = scene.tool_path(robot, params)
    pos, tips = engine.simulate(x0, tools, params)
    if occ is None:
        occ = scene.occluders(robot, cam, params['z_occ'])
    masks = engine.render_masks(pos, cam.pack(), params['r'] * params['vis'])
    if params.get('mask_median'):   # the camera's blur and the colour threshold drop single-pixel specks and gaps
        masks = np.stack([cv2.medianBlur(m.astype(np.uint8), 3) > 0 for m in masks])
    return pos, tips, masks & ~occ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--render', action='store_true')
    a = ap.parse_args()
    robot = dict(np.load(os.path.join(a.inp, 'robot.npz')))
    mask0 = cv2.imread(os.path.join(a.inp, 'mask_beads.png'), cv2.IMREAD_GRAYSCALE) > 127
    params = load_params()
    cam = scene.camera()
    pos, tips, masks = run(robot, mask0, params, cam)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'masks.npz'), beads=masks)
    if a.render:
        import render
        first = cv2.imread(os.path.join(a.inp, 'first.png'), cv2.IMREAD_COLOR)
        render.videos(a.out, robot, first, mask0, pos, tips, params, cam)


if __name__ == '__main__':
    main()
