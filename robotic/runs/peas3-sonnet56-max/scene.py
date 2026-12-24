"""Fixed description of the scene, all measured from the three development videos.

Base frame of the arm: x forward (towards the camera), y to the image's right, z up.
"""
import numpy as np

# ---------------- arm: product of exponentials, fitted exactly to (joints, hand) ----
AXES = np.array([[0, 0, 1], [0, 1, 0], [0, -1, 0], [0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
POINTS = np.array([[0, 0, 0], [0.02, 0, 0.104], [-0.244, 0, 0.104], [0.001, 0, 0.164],
                   [0.075, 0, 0], [0, 0, 0.164]], float)
HAND0 = np.array([0.245, 0.0, 0.164])

# ---------------- camera (pinhole), fitted to scoop keypoints -------------------------
CAM_R = np.array([[-0.000462, 0.999986, -0.005263],
                  [0.879084, -0.002102, -0.476662],
                  [-0.476666, -0.004847, -0.879071]])
CAM_T = np.array([-0.237403, -0.389856, 0.743012])
FOCAL, CX, CY = 461.0, 320.65, 238.21
WIDTH, HEIGHT = 640, 480
LIGHT = np.array([-0.473, 0.643, 3.63])      # lamp position, from scoop shadows

# ---------------- scoop: four-sided open pyramid, rigid in the hand -------------------
# vertices at the arm's zero pose: back (at bracket), front tip, bottom apex, sides
SCOOP_B = np.array([0.2150, 0.0036, 0.1273])
SCOOP_F = np.array([0.3942, 0.0036, 0.1423])
SCOOP_M = np.array([0.2726, 0.0036, 0.0795])
SCOOP_L = np.array([0.2710, -0.0589, 0.1374])
SCOOP_R = np.array([0.2710, 0.0661, 0.1374])
SCOOP_FACES = [(SCOOP_B, SCOOP_L, SCOOP_M), (SCOOP_B, SCOOP_M, SCOOP_R),
               (SCOOP_L, SCOOP_F, SCOOP_M), (SCOOP_R, SCOOP_M, SCOOP_F)]

# ---------------- static geometry ----------------------------------------------------
TABLE_Z = -0.037
# white box: centre x, y, yaw, outer length (x) and width (y) at the rim
BOX = dict(cx=0.3378, cy=-0.0407, yaw=-0.0647, lx=0.247, ly=0.163, rim=0.068,
           floor=-0.034, wall=0.003, taper=0.006)
# red tray standing on the scale
TRAY = dict(cx=0.3511, cy=0.2282, yaw=-0.0031, lx=0.1969, ly=0.1299, rim=0.042,
            floor=-0.0028, wall=0.003, ix=0.0083, iy=0.0059)

# ---------------- peas and contact model ---------------------------------------------
# simulated particle: coarser than a real split pea (about 3.5 mm radius) so that a
# whole run fits in the time limit; the density keeps the bulk weight right
PEA = dict(radius=0.0056, spread=0.08, density=1330.0)


def rect(cx, cy, yaw, lx, ly, z):
    """Corners in the order far-left, far-right, near-right, near-left."""
    p = np.array([[-lx / 2, -ly / 2], [-lx / 2, ly / 2], [lx / 2, ly / 2], [lx / 2, -ly / 2]])
    c, s = np.cos(yaw), np.sin(yaw)
    p = p @ np.array([[c, s], [-s, c]]) + [cx, cy]
    return np.column_stack([p, np.full(4, z)])


def box_inner():
    b = BOX
    lx, ly = b['lx'] - 2 * b['wall'], b['ly'] - 2 * b['wall']
    top = rect(b['cx'], b['cy'], b['yaw'], lx, ly, b['rim'])
    bot = rect(b['cx'], b['cy'], b['yaw'], lx - 2 * b['taper'], ly - 2 * b['taper'], b['floor'])
    return top, bot


def tray_inner():
    t = TRAY
    top = rect(t['cx'], t['cy'], t['yaw'], t['lx'] - 2 * t['wall'], t['ly'] - 2 * t['wall'], t['rim'])
    bot = rect(t['cx'], t['cy'], t['yaw'], t['lx'] - 2 * t['wall'] - 2 * t['ix'],
               t['ly'] - 2 * t['wall'] - 2 * t['iy'], t['floor'])
    return top, bot


def _rot(w, a):
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def chain(q):
    """Transforms (R, t) after joints 1..6: a zero-pose point x of link i is at R x + t."""
    R, t = np.eye(3), np.zeros(3)
    out = []
    for i in range(6):
        Ri = _rot(AXES[i], q[i])
        t = R @ (POINTS[i] - Ri @ POINTS[i]) + t
        R = R @ Ri
        out.append((R, t))
    return out


def fk(q):
    return chain(q)[-1]


def project(P):
    Pc = np.atleast_2d(P) @ CAM_R.T + CAM_T
    return np.column_stack([FOCAL * Pc[:, 0] / Pc[:, 2] + CX, FOCAL * Pc[:, 1] / Pc[:, 2] + CY])


def backproject_z(uv, z):
    """Points on the horizontal plane(s) z seen at pixels uv."""
    uv = np.atleast_2d(uv).astype(float)
    d = np.column_stack([(uv[:, 0] - CX) / FOCAL, (uv[:, 1] - CY) / FOCAL, np.ones(len(uv))]) @ CAM_R
    o = -CAM_R.T @ CAM_T
    s = (np.broadcast_to(z, len(uv)) - o[2]) / d[:, 2]
    return o + s[:, None] * d


def cam_array(R=CAM_R, t=CAM_T, f=FOCAL, cx=CX, cy=CY):
    return np.concatenate([np.ravel(R), t, [f, cx, cy]]).astype(np.float32)


def look_at(eye, target, f, cx, cy):
    fw = np.asarray(target, float) - eye
    fw /= np.linalg.norm(fw)
    right = np.cross(fw, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fw, right)
    R = np.stack([right, down, fw])
    return cam_array(R, -R @ np.asarray(eye, float), f, cx, cy)
