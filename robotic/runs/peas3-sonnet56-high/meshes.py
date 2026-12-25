"""Triangle meshes of the arm, gripper and static surroundings (used for occlusion and rendering)."""
import numpy as np

import scene


def box(lo, hi):
    """Axis-aligned box as 12 triangles."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    f = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
         [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    return v[np.array(f)]


def cylinder(a, b, r, n=12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    d = d / max(np.linalg.norm(d), 1e-9)
    u = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.9 else [1, 0, 0])
    u /= np.linalg.norm(u)
    w = np.cross(d, u)
    ang = np.linspace(0, 2 * np.pi, n + 1)
    ring = (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w) * r
    T = []
    for i in range(n):
        p, q = a + ring[i], a + ring[i + 1]
        s, t = b + ring[i], b + ring[i + 1]
        T += [[p, q, t], [p, t, s], [a, q, p], [b, s, t]]
    return np.array(T)


# parts fixed in the hand frame: (lo, hi, colour BGR)
WHITE, BLACK, SILVER = (190, 190, 186), (28, 28, 28), (135, 135, 140)
HAND_PARTS = [
    ((-0.048, -0.011, -0.040), (-0.024, 0.011, 0.006), WHITE),    # neck of the scoop bracket
    ((-0.074, -0.040, -0.010), (-0.040, 0.012, 0.012), WHITE),    # arm of the bracket
    ((-0.132, -0.046, -0.030), (-0.072, 0.046, 0.022), BLACK),    # gripper body and fingers
    ((-0.175, -0.050, -0.032), (-0.130, 0.005, 0.032), SILVER),   # wrist housing
]


def moving_body():
    """Everything that can touch grains, in the hand frame: vertices, triangles, group of each
    triangle (0 = scoop, 1.. = bracket, gripper and wrist housing)."""
    verts, tris, groups = [scene.SCOOP_V], [scene.SCOOP_TRIS], [np.zeros(len(scene.SCOOP_TRIS))]
    n = len(scene.SCOOP_V)
    for g, (lo, hi, _) in enumerate(HAND_PARTS):
        v = box(lo, hi).reshape(-1, 3)
        uv, idx = np.unique(v, axis=0, return_inverse=True)
        verts.append(uv)
        tris.append(idx.reshape(-1, 3) + n)
        groups.append(np.full(12, g + 1))
        n += len(uv)
    return (np.concatenate(verts), np.concatenate(tris).astype(np.int32),
            np.concatenate(groups).astype(np.int32))


def gripper_parts(q):
    _, R, h = scene.forward_kinematics(q)
    return [(box(lo, hi) @ R.T + h, np.array(c)) for lo, hi, c in HAND_PARTS]


def gripper_triangles(q):
    return np.concatenate([t for t, _ in gripper_parts(q)])


def arm_parts(q):
    """The whole arm: [(triangles, colour)]."""
    links, R, h = scene.forward_kinematics(q)

    def move(i, p):
        Ri, ti = links[i]
        return Ri @ p + ti

    Q = scene.ARM_Q
    base = np.array([0.0, 0, 0])
    sh = np.array([0.02, 0, 0.104])
    el = np.array([-0.244, 0, 0.104])
    wr = np.array([0.001, 0, 0.164])
    w5 = np.array([0.075, 0, 0.164])
    w6 = np.array([0.090, 0, 0.164])
    P2 = move(0, sh)
    P3 = move(1, el)
    P4 = move(2, wr)
    P5 = move(3, w5)
    y1 = links[0][0] @ np.array([0, 1.0, 0])
    y2 = links[1][0] @ np.array([0, 1.0, 0])
    y3 = links[2][0] @ np.array([0, 1.0, 0])
    z4 = links[4][0] @ np.array([0, 0, 1.0])
    out = [(cylinder(base + [0, 0, -0.045], move(0, base + [0, 0, 0.075]), 0.047), np.array(BLACK)),
           (cylinder(move(0, base + [0, 0, 0.06]), P2, 0.035), np.array(WHITE)),
           (cylinder(P2 - 0.045 * y1, P2 + 0.045 * y1, 0.038), np.array(BLACK)),
           (cylinder(P2, P3, 0.022), np.array(WHITE)),
           (cylinder(P3 - 0.04 * y2, P3 + 0.04 * y2, 0.034), np.array(BLACK)),
           (cylinder(P3, P4, 0.022), np.array(WHITE)),
           (cylinder(P4 - 0.033 * y3, P4 + 0.033 * y3, 0.028), np.array(BLACK)),
           (cylinder(P4, P5, 0.022), np.array(WHITE)),
           (cylinder(P5 - 0.03 * z4, P5 + 0.03 * z4, 0.026), np.array(SILVER)),
           (cylinder(P5, move(4, w6), 0.022), np.array(SILVER))]
    out += gripper_parts(q)
    return out
