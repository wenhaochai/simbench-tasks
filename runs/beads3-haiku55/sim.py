"""Bead-sweep simulator: beads are particles on the table plane (robot x,y).
Each arm's flat brush is a rectangle on the table, active while the hand is low.
A moving brush plows the particles it overlaps (contact push-out through its
leading face). Particles are mapped to the image with a fitted affine camera."""
import sys, os, argparse
import numpy as np, cv2

# fitted constants (see NOTES.md)
P = dict(A=[[-15.075662526207308, 353.4336241478935], [325.3301557668651, -79.83031320710798]], b=[105.14373225604368, 31.19479261825101],
         La=0.07402274900119311, Lw=0.03281740291625314, d=-0.013832299840069832,
         zthr=0.3279525673082831, j=2, splat=0, S=4, pile=0.026319687898500064)


def brush_frames(robot, arm, j):
    h = robot['hand_' + arm][:, :2].astype(float)
    z = robot['hand_' + arm][:, 2].astype(float)
    R = robot['hand_rot_' + arm].astype(float)
    e1 = R[:, :2, j]
    n = np.linalg.norm(e1, axis=1, keepdims=True)
    e1 = e1 / np.maximum(n, 1e-9)
    return h, z, e1


def simulate(prm, mask0, robot, T=None, record=None):
    A = np.asarray(prm['A'], float); b = np.asarray(prm['b'], float)
    Ai = np.linalg.inv(A)
    uv0 = np.argwhere(mask0)[:, ::-1].astype(float)  # (x,y) pixel
    p = (uv0 - b) @ Ai.T                              # table coords
    t = np.asarray(robot['t']); nf = len(t) if T is None else T
    j = int(prm['j']); S = int(prm['S'])
    arms = {a: brush_frames(robot, a, j) for a in ('left', 'right')}
    out = np.zeros((nf, 224, 224), bool)

    def draw(p):
        m = np.zeros((224, 224), np.uint8)
        q = np.round(p @ A.T + b).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < 224) & (q[:, 1] >= 0) & (q[:, 1] < 224)
        m[q[ok, 1], q[ok, 0]] = 1
        if prm['splat'] > 0:
            m = cv2.dilate(m, np.ones((2 * prm['splat'] + 1,) * 2, np.uint8))
        return m > 0

    frac = np.random.default_rng(1).random(len(p))  # fixed per-bead pile depth fraction
    out[0] = draw(p)
    if record is not None:
        record['p'] = [p.copy()]; record['brush'] = [[]]
    for f in range(1, nf):
        for s in range(1, S + 1):
            a_ = (s - 1) / S; a1 = s / S  # linear interpolation within frame interval
            for arm, (h, z, e1) in arms.items():
                i0 = min(f - 1, len(h) - 1); i1 = min(f, len(h) - 1)
                c0 = h[i0] * (1 - a_) + h[i1] * a_
                c1 = h[i0] * (1 - a1) + h[i1] * a1
                zz = z[i0] * (1 - a1) + z[i1] * a1
                if zz > prm['zthr']:
                    continue
                ee = e1[i0] * (1 - a1) + e1[i1] * a1
                ee = ee / max(np.linalg.norm(ee), 1e-9)
                ss = np.array([-ee[1], ee[0]])
                cc = c1 + prm['d'] * ee
                v = (c1 - c0) * S * 10.0  # m/s (10 fps frames)
                if np.linalg.norm(v) < 1e-6:
                    continue
                dq = p - cc
                q = dq @ ee; w = dq @ ss
                inside = (np.abs(q) < prm['La']) & (np.abs(w) < prm['Lw'])
                if not inside.any():
                    continue
                faces = [(ee, prm['La']), (-ee, prm['La']), (ss, prm['Lw']), (-ss, prm['Lw'])]
                dots = [v @ nrm for nrm, _ in faces]
                k = int(np.argmax(dots))
                if dots[k] <= 0:
                    continue
                # plowed beads pile up in a band of depth `pile` in front of the face
                pl = prm.get('pile', 0.0) * frac[inside]
                if k == 0: q[inside] = prm['La'] + pl
                elif k == 1: q[inside] = -prm['La'] - pl
                elif k == 2: w[inside] = prm['Lw'] + pl
                else: w[inside] = -prm['Lw'] - pl
                p[inside] = cc + np.outer(q[inside], ee) + np.outer(w[inside], ss)
        out[f] = draw(p)
        if record is not None:
            record['p'].append(p.copy())
            br = []
            for arm, (h, z, e1) in arms.items():
                i1 = min(f, len(h) - 1)
                ee = e1[i1] / max(np.linalg.norm(e1[i1]), 1e-9)
                cc = h[i1] + prm['d'] * ee
                act = z[i1] <= prm['zthr']
                br.append((cc, ee, act))
            record['brush'].append(br)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('outp'); ap.add_argument('--render', action='store_true')
    a = ap.parse_args()
    mask0 = cv2.imread(os.path.join(a.inp, 'mask_beads.png'), 0) > 0
    robot = dict(np.load(os.path.join(a.inp, 'robot.npz')))
    masks = simulate(P, mask0, robot)
    os.makedirs(a.outp, exist_ok=True)
    np.savez_compressed(os.path.join(a.outp, 'masks.npz'), beads=masks)
    if a.render:
        rec = {}
        simulate(P, mask0, robot, record=rec)
        write_video(os.path.join(a.outp, 'camera.mp4'), rec, P, view=0)
        write_video(os.path.join(a.outp, 'novel.mp4'), rec, P, view=1)


def view_map(prm, view):
    """Table (robot x,y) -> image pixel. view 0: fitted camera; view 1: a clearly different
    viewpoint (rotated ~35 deg, zoomed out, shifted) of the same table plane."""
    A = np.asarray(prm['A'], float); b = np.asarray(prm['b'], float)
    if view == 0:
        return A, b
    th = np.deg2rad(35.0)
    Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    A2 = 0.7 * Rm @ A
    b2 = np.array([112.0, 150.0]) - A2 @ np.array([0.13, 0.0])
    return A2, b2


def write_video(path, rec, prm, view):
    import imageio.v2 as iio
    A, b = view_map(prm, view)
    frames = []
    for p, br in zip(rec['p'], rec['brush']):
        img = np.full((224, 224, 3), (150, 120, 40), np.uint8)  # table colour (BGR)
        for cc, ee, act in br:
            ss = np.array([-ee[1], ee[0]])
            L, W = prm['La'], prm['Lw']
            corners = [cc + sx * L * ee + sy * W * ss for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
            uv = np.round(np.asarray(corners) @ A.T + b).astype(np.int32)
            color = (230, 230, 230) if act else (120, 120, 120)
            cv2.fillPoly(img, [uv], color)
        q = np.round(p @ A.T + b).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < 224) & (q[:, 1] >= 0) & (q[:, 1] < 224)
        img[q[ok, 1], q[ok, 0]] = (40, 40, 230)  # red beads (BGR)
        frames.append(img[:, :, ::-1].copy())
    iio.mimwrite(path, frames, fps=10, macro_block_size=1)

if __name__ == '__main__':
    main()
