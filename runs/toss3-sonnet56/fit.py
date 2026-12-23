"""Start state from the first frame: pose of the red cube (from its mask) and of the black cube."""
import numpy as np, cv2
from scipy.optimize import minimize
from model import P, Camera, arm_parts, body_poses, cast, cube_part, pose, depth_of, RED

def unproject(cam, uv, z):
    d = cam.R.T @ np.r_[(np.array(uv) - [cam.w / 2, cam.h / 2]) / cam.f, 1]
    return cam.C + d * (z - cam.C[2]) / d[2]

def fit_cube(cam, mask, size, occ, free_size=False):
    unit = cube_part('c', size, RED)
    ys, xs = np.nonzero(mask)
    start = unproject(cam, [xs.mean(), ys.mean()], size / 2)[:2]
    def loss(q):
        h = q[3] if free_size else size
        if not 0.015 < h < 0.045:
            return 10.0
        part = unit if not free_size else cube_part('c', h, RED)
        z = depth_of(cam, [(part, pose([q[0], q[1], h / 2], q[2]))])
        m = np.isfinite(z) & (z < occ)
        # IoU plus centroid distance, so that there is a slope without overlap
        u = (m | mask).sum()
        c = np.hypot(*(np.argwhere(m).mean(0) - [ys.mean(), xs.mean()])) if m.any() else 500
        return 1 - (m & mask).sum() / u + 0.002 * c
    best = None
    for yaw in (-0.6, -0.2, 0.2, 0.6):
        q0 = np.r_[start, yaw]
        steps = [.012, .012, .25]
        if free_size:
            q0, steps = np.r_[q0, size * 0.85], steps + [.004]
        r = minimize(loss, q0, method='Nelder-Mead', options=dict(
            initial_simplex=q0 + np.vstack([np.zeros(len(q0)), np.diag(steps)]), xatol=2e-4, fatol=1e-5, maxiter=400))
        if best is None or r.fun < best.fun:
            best = r
    x, y, yaw = best.x[:3]
    yaw = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return (float(x), float(y), float(yaw), float(best.x[3]) if free_size else size)

def robot_depth(cam, J, g):
    B = body_poses(J, g)
    return depth_of(cam, [(p, B[p.body]) for p in arm_parts()])

def find_black(img, robot_mask):
    dark = (img.max(2) < 45).astype(np.uint8)
    dark[:300] = 0
    dark[cv2.dilate(robot_mask.astype(np.uint8), np.ones((15, 15))) > 0] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    good = [i for i in range(1, n) if 150 < st[i, 4] < 8000 and st[i, 4] > 0.45 * st[i, 2] * st[i, 3]]
    return lab == max(good, key=lambda i: st[i, 4]) if good else None

def start_state(img, mask, J0, g0):
    cam = Camera.recorded(); size = P['cube']
    occ = robot_depth(cam, J0, g0)
    cubes = [fit_cube(cam, mask, size, occ)]
    black = find_black(img, np.isfinite(occ))
    if black is not None:
        cubes.append(fit_cube(cam, black, size, occ, free_size=True))
    return cubes
