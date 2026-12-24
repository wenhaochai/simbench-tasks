"""Foam-box simulator.

The foam box is a rigid box on a table plane (MuJoCo). The two grippers are kinematic
spheres that follow the recorded hand points (base frame -> world with fitted base poses).
The box moves only through contact, friction and gravity. The camera is a fixed pinhole
camera with fitted pose. The silhouette of the box is the projected convex hull of its 8 corners.

usage: python sim.py IN OUT [--render]
"""
import sys, os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # the run has one CPU thread
import numpy as np
import cv2
import mujoco
from scipy.optimize import minimize

H, W = 480, 640
DT = 0.002  # physics step (s)

# ---------------- fitted constants (dev calibration, see NOTES.md) ----------------
CAM_C = [-0.045527, -1.497296, 1.540000]
CAM_T = [-0.033847, 0.008042, -0.008114]
CAM_F = 505.190800
BASE_L = [-0.561217, -0.417614, 0.004437, 0.001365]
BASE_R = [0.526337, -0.475806, -0.016723, 3.088384]
BOX_HS = [0.204031, 0.204013, 0.087354]
MU_T = 0.468386
MU_P = 0.599922
R_P = 0.021476
SOLREF = 0.02                 # contact time constant (s): soft, foam-like contacts
BOX_MASS = 0.5                # kg (only the inertia depends on it)
# -----------------------------------------------------------------------------------


def look_at(C, T, up=(0.0, 0.0, 1.0)):
    C = np.asarray(C, float); T = np.asarray(T, float); up = np.asarray(up, float)
    z = T - C; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ C


class Cam:
    def __init__(self, R, t, f):
        self.R, self.t, self.f = R, t, f
        self.C = -R.T @ t

    def proj(self, X):
        Xc = X @ self.R.T + self.t
        z = np.maximum(Xc[..., 2], 1e-6)
        return np.stack([self.f * Xc[..., 0] / z + W / 2, self.f * Xc[..., 1] / z + H / 2], -1)

    def backproject_to_plane(self, u, v, h):
        d = self.R.T @ np.array([(u - W / 2) / self.f, (v - H / 2) / self.f, 1.0])
        s = (h - self.C[2]) / d[2]
        return self.C + s * d


def Rz(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def quat_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box_corners(hs):
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return s * np.asarray(hs, float)[None]


def silhouette(cam, pos, Rb, hs):
    P = pos[None] + box_corners(hs) @ Rb.T
    uv = cam.proj(P)
    pts = np.round(uv * 16).astype(np.int32)
    hull = cv2.convexHull(pts)
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, hull, 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / max(int(u), 1)


def base_to_world(base, Xb):
    px, py, pz, th = base
    return Xb @ Rz(th).T + np.array([px, py, pz])


def fit_start(cam, hs, m0):
    """Start pose (x, y, yaw) of the box on the table, fitted to the first-frame mask."""
    ys, xs = np.nonzero(m0)
    if len(xs) == 0:
        xs, ys = np.array([W / 2]), np.array([H / 2])
    p = cam.backproject_to_plane(xs.mean(), ys.mean(), hs[2])
    best = None
    for yaw in np.deg2rad(np.arange(0, 180, 10)):
        v = -iou(silhouette(cam, np.array([p[0], p[1], hs[2]]), Rz(yaw), hs), m0)
        if best is None or v < best[0]:
            best = (v, np.array([p[0], p[1], yaw]))

    def f(x):
        return -iou(silhouette(cam, np.array([x[0], x[1], hs[2]]), Rz(x[2]), hs), m0)
    res = minimize(f, best[1], method='Nelder-Mead',
                   options=dict(xatol=1e-4, fatol=1e-4, maxfev=200, adaptive=True))
    return res.x


def make_model(hs, mu_t, mu_p, r_p, mass):
    xml = f"""
<mujoco model="foam">
  <option timestep="{DT}" gravity="0 0 -9.81" iterations="60" integrator="Euler"/>
  <worldbody>
    <geom name="table" type="plane" size="3 3 0.1" pos="0 0 0" friction="{mu_t} 0.005 0.0001" solref="{SOLREF} 1"/>
    <body name="box" pos="0 0 {hs[2]}">
      <freejoint name="boxj"/>
      <geom name="boxg" type="box" size="{hs[0]} {hs[1]} {hs[2]}" mass="{mass}" friction="{mu_t} 0.005 0.0001" solref="{SOLREF} 1"/>
    </body>
    <body name="pushL" mocap="true" pos="0 0 -1">
      <geom name="pushLg" type="sphere" size="{r_p}" friction="{mu_p} 0.005 0.0001" solref="{SOLREF} 1"/>
    </body>
    <body name="pushR" mocap="true" pos="0 0 -1">
      <geom name="pushRg" type="sphere" size="{r_p}" friction="{mu_p} 0.005 0.0001" solref="{SOLREF} 1"/>
    </body>
  </worldbody>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def simulate(model, pos, quat, hL, hR, t):
    """Run the box from its start pose. hL, hR: (n,3) gripper positions in world per frame, t: (n,) times."""
    data = mujoco.MjData(model)
    data.qpos[0:3] = pos
    data.qpos[3:7] = quat
    mujoco.mj_forward(model, data)
    mL = int(model.body_mocapid[model.body('pushL').id])
    mR = int(model.body_mocapid[model.body('pushR').id])
    n = len(t)
    hL = np.array(hL, float).copy(); hR = np.array(hR, float).copy()
    hL[:, 2] = np.maximum(hL[:, 2], R_P)   # a gripper cannot go through the table
    hR[:, 2] = np.maximum(hR[:, 2], R_P)
    P = np.zeros((n, 3)); Q = np.zeros((n, 4))
    P[0] = data.qpos[0:3]; Q[0] = data.qpos[3:7]
    data.mocap_pos[mL] = hL[0]; data.mocap_pos[mR] = hR[0]
    for k in range(n - 1):
        nsub = max(1, int(round((t[k + 1] - t[k]) / DT)))
        for s in range(nsub):
            a = (s + 1) / nsub
            data.mocap_pos[mL] = (1 - a) * hL[k] + a * hL[k + 1]
            data.mocap_pos[mR] = (1 - a) * hR[k] + a * hR[k + 1]
            mujoco.mj_step(model, data)
        P[k + 1] = data.qpos[0:3]; Q[k + 1] = data.qpos[3:7]
        if not (np.all(np.isfinite(P[k + 1])) and np.all(np.isfinite(Q[k + 1]))):
            P[k + 1:] = P[k]; Q[k + 1:] = Q[k]   # numerical blow-up: freeze the last good state
            break
    return P, Q


OCCLUDE_ARMS = True           # the real mask shows only the visible part of the box
ARM_ELBOW_LIFT = 0.22         # rough height of the elbow above the midpoint of base and hand (m)
ARM_THICK_PX = 12             # thickness of the arm stand-in used for occlusion (px)


def arm_occluder(cam, hL, hR, k):
    m = np.zeros((H, W), np.uint8)
    for base, h in ((BASE_L, hL), (BASE_R, hR)):
        b = np.array(base[:3], float)
        e = 0.5 * (b + h[k]) + np.array([0, 0, ARM_ELBOW_LIFT])
        pts = np.round(cam.proj(np.stack([b, e, h[k]])) * 16).astype(np.int32)
        cv2.polylines(m, [pts], False, 1, ARM_THICK_PX, cv2.LINE_8, shift=4)
    return m.astype(bool)


def run(inp):
    m0 = cv2.imread(os.path.join(inp, 'mask_foam.png'), cv2.IMREAD_GRAYSCALE) > 127
    r = np.load(os.path.join(inp, 'robot.npz'))
    t = np.asarray(r['t'], float)
    hL_b = np.asarray(r['hand_left'], float); hR_b = np.asarray(r['hand_right'], float)
    R, tv = look_at(CAM_C, CAM_T)
    cam = Cam(R, tv, CAM_F)
    hs = np.array(BOX_HS, float)
    x0 = fit_start(cam, hs, m0)
    model = make_model(hs, MU_T, MU_P, R_P, BOX_MASS)
    hL = base_to_world(BASE_L, hL_b); hR = base_to_world(BASE_R, hR_b)
    pos = np.array([x0[0], x0[1], hs[2]])
    quat = np.array([np.cos(x0[2] / 2), 0, 0, np.sin(x0[2] / 2)])
    P, Q = simulate(model, pos, quat, hL, hR, t)
    masks = np.stack([silhouette(cam, P[k], quat_to_R(Q[k]), hs) for k in range(len(t))])
    if OCCLUDE_ARMS:
        for k in range(len(t)):
            masks[k] &= ~arm_occluder(cam, hL, hR, k)
    return masks, dict(cam=cam, P=P, Q=Q, hL=hL, hR=hR, hs=hs, t=t, m0=m0, x0=x0)


# ---------------- rendering (only with --render) ----------------
LIGHT = np.array([0.35, -0.45, 0.82]); LIGHT /= np.linalg.norm(LIGHT)


def background(inp, m0):
    """First frame with the box and the arms removed (inpainted), for the camera view."""
    first = cv2.imread(os.path.join(inp, 'first.png'))
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    dark = np.zeros((H, W), bool)
    dark[120:380, 100:580] = gray[120:380, 100:580] < 60   # arms over the table (backdrop is left alone)
    fill = (m0 | dark).astype(np.uint8)
    fill = cv2.dilate(fill, np.ones((5, 5), np.uint8))
    return cv2.inpaint(first, fill * 255, 5, cv2.INPAINT_TELEA)


def draw_box(img, cam, P, Q, hs):
    Rb = quat_to_R(Q)
    corners = P[None] + box_corners(hs) @ Rb.T  # index = 4*ix + 2*iy + iz with i in {0:-1, 1:+1}
    uv = cam.proj(corners)
    faces = []
    for ax in range(3):
        for sgn in (-1, 1):
            idx = [i for i, c in enumerate(box_corners(hs)) if c[ax] * sgn > 0]
            n_world = Rb[:, ax] * sgn
            depth = float(np.mean((corners[idx] @ cam.R.T + cam.t)[:, 2]))
            faces.append((depth, idx, n_world))
    faces.sort(key=lambda f: -f[0])
    for depth, idx, n_world in faces:
        poly = uv[idx]
        # order the 4 corners around the face centre
        cen = poly.mean(0)
        order = np.argsort(np.arctan2(poly[:, 1] - cen[1], poly[:, 0] - cen[0]))
        poly = np.round(poly[order] * 16).astype(np.int32)
        shade = 0.62 + 0.38 * max(0.0, float(n_world @ LIGHT))
        col = np.array([238, 242, 244], float) * shade
        cv2.fillConvexPoly(img, poly, tuple(int(c) for c in col), lineType=cv2.LINE_AA, shift=4)
        cv2.polylines(img, [poly], True, (120, 120, 120), 1, cv2.LINE_AA, shift=4)


def draw_arms(img, cam, bases, hL, hR, k):
    for base, h in ((bases[0], hL), (bases[1], hR)):
        b = np.array(base[:3], float)
        e = 0.5 * (b + h[k]) + np.array([0, 0, 0.22])
        pts = cam.proj(np.stack([b, e, h[k]]))
        pts = np.round(pts * 16).astype(np.int32)
        cv2.polylines(img, [pts], False, (25, 25, 25), 10, cv2.LINE_AA, shift=4)
        cv2.polylines(img, [pts], False, (80, 80, 80), 3, cv2.LINE_AA, shift=4)
        g = cam.proj(h[k][None])[0]
        depth = float((cam.R @ h[k] + cam.t)[2])
        rad = max(3, int(R_P * CAM_F / max(depth, 0.1)))
        cv2.circle(img, (int(round(g[0])), int(round(g[1]))), rad, (20, 20, 20), -1, cv2.LINE_AA)


def novel_cam(theta_deg=40.0, lift=1.25):
    c, s = np.cos(np.deg2rad(theta_deg)), np.sin(np.deg2rad(theta_deg))
    Rz_ = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    C = Rz_ @ np.asarray(CAM_C, float)
    C = np.array([C[0], C[1], C[2] * lift])
    R, t = look_at(C, CAM_T)
    return Cam(R, t, CAM_F)


def write_videos(inp, out, st):
    cam = st['cam']; P = st['P']; Q = st['Q']; hs = st['hs']
    bg = background(inp, st['m0'])
    bases = (BASE_L, BASE_R)
    ncam = novel_cam()
    w_cam = cv2.VideoWriter(os.path.join(out, 'camera.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (W, H))
    w_nov = cv2.VideoWriter(os.path.join(out, 'novel.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (W, H))
    table_nov = cam_table_quad(ncam)
    for k in range(len(P)):
        img = bg.copy()
        draw_box(img, cam, P[k], Q[k], hs)
        draw_arms(img, cam, bases, st['hL'], st['hR'], k)
        w_cam.write(img)
        nov = np.full((H, W, 3), (46, 42, 40), np.uint8)
        cv2.fillConvexPoly(nov, table_nov, (95, 130, 160), lineType=cv2.LINE_AA)
        draw_box(nov, ncam, P[k], Q[k], hs)
        draw_arms(nov, ncam, bases, st['hL'], st['hR'], k)
        w_nov.write(nov)
    w_cam.release(); w_nov.release()


def cam_table_quad(cam):
    pts = np.array([[-0.8, -0.6, 0], [0.8, -0.6, 0], [0.8, 0.6, 0], [-0.8, 0.6, 0]], float)
    uv = np.round(cam.proj(pts) * 16).astype(np.int32)
    return uv


def main():
    args = sys.argv[1:]
    inp, out = args[0], args[1]
    render = '--render' in args
    os.makedirs(out, exist_ok=True)
    masks, st = run(inp)
    np.savez(os.path.join(out, 'masks.npz'), foam=masks)
    if render:
        write_videos(inp, out, st)


if __name__ == '__main__':
    main()
