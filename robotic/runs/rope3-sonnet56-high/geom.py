"""Shapes of the two fingers, used both for contact (simulator) and for drawing.
Each finger is two convex prisms: an outline in the x-y plane of its jaw, extruded along z with a
half thickness that may differ per vertex (the fingers get thinner towards the tip)."""
import numpy as np
import robot

# fixed jaw, fixed-jaw frame (x: towards the outside of the fixed finger, -y: towards the tip)
FIXED = [  # (outline [(x, y, half thickness)...])
    [(0.0058, -0.1085, 0.0040), (0.0125, -0.1105, 0.0040), (0.0170, -0.1040, 0.0045), (0.0255, -0.0780, 0.0065), (0.0085, -0.0780, 0.0065)],
    [(0.0085, -0.0780, 0.0065), (0.0255, -0.0780, 0.0065), (0.0345, -0.0500, 0.0085), (0.0340, -0.0400, 0.0085), (0.0115, -0.0400, 0.0085)],
]
CLOSED_GRIP = 3.0   # recorded gripper value at which the two inner faces meet


def moving_outline():
    """moving finger = mirror image of the fixed finger at the closed position, in the moving-jaw frame"""
    theta = robot.C['jaw'][0] + robot.C['jaw'][1] * CLOSED_GRIP / 100
    R, p = robot.jaw_R(theta), robot.PIVOT
    out = []
    for piece in FIXED:
        q = []
        for x, y, h in piece[::-1]:
            v = np.array([2 * 0.0058 - x, y + 0.0035 * min(1.0, max(0.0, (-y - 0.05) / 0.05)), 0.0])
            m = R.T @ (v - p)
            q.append((m[0], m[1], h))
        out.append(q)
    return out


def prism(outline):
    """-> vertices (2n,3), triangle list, planes (k,4) with n.x <= d inside"""
    o = np.array(outline, float); n = len(o)
    top = np.c_[o[:, :2], o[:, 2]]; bot = np.c_[o[:, :2], -o[:, 2]]
    V = np.r_[top, bot]
    faces = [list(range(n)), list(range(2 * n - 1, n - 1, -1))] + [[i, i + n, (i + 1) % n + n, (i + 1) % n] for i in range(n)]
    cen = V.mean(0); planes = []; tris = []
    for f in faces:
        P = V[f]
        u, s, vt = np.linalg.svd(P - P.mean(0)); nrm = vt[2]
        if np.dot(P.mean(0) - cen, nrm) < 0: nrm = -nrm
        planes.append(np.r_[nrm, np.dot(nrm, P.mean(0))])
        for k in range(1, len(f) - 1): tris.append((f[0], f[k], f[k + 1]))
    return V, np.array(tris), np.array(planes)


def fingers():
    """list of (body index, outline)"""
    return [(5, q) for q in FIXED] + [(6, q) for q in moving_outline()]
