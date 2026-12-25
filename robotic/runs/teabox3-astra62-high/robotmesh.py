from pathlib import Path

import numpy as np
from scene import P, FLOOR, robot, UP
from mesh import Mesh


def unit(v):
    return v / np.linalg.norm(v)


def axes(x, y):
    x = unit(x)
    y = unit(y - x * np.dot(x, y))
    return np.array([x, y, np.cross(x, y)])


def frames(q, pads=None, c=None):
    a, e, w, A, B, D, N, S, T, hub, pivot, u, u0, v0 = robot(q, c['arm_scale'] if c else 1.0)
    rad = np.cross(T, UP)
    root = P[4:7].copy() * (c['arm_scale'] if c else 1.0)
    root[2] = FLOOR
    slope = c.get('claw_slope', 0.32) if c else 0.32
    ub = u0 * np.cos(slope) + v0 * np.sin(slope)
    dA = dB = np.zeros(3)
    if pads is not None:
        dA = pads[0] - A - c['toe'] * u
        dB = pads[1] - B - c['toe'] * ub
    return {10: (root, np.eye(3)), 11: (a, axes(rad, T)), 12: (a, axes(e - a - P[27] * T, T)), 13: (e, axes(w - e - P[28] * T, T)), 14: (w, axes(D, T)), 15: (pivot, axes(u0, S)), 16: (A + dA, axes(u, S)), 17: (B + dB, axes(u0, S))}


def make_robot(q, cfg):
    fr = frames(q, c=cfg)
    m = Mesh()
    z = UP
    black = np.array([24, 22, 22])
    bracket = np.array([46, 44, 41])
    motor = np.array([34, 31, 29])
    silver = np.array([145, 146, 142])

    def box(c, x, y, size, col, g):
        m.box(c, axes(x, y), np.asarray(size) / 2, col, g)

    def post(c, ax, r, d, color, g):
        m.cylinder(c, unit(ax), r, d, color, g)

    def bolt(c, ax, r, g):
        post(c, ax, r, 0.0014, silver, g)
        post(c + ax * 0.0003, ax, r * 0.39, 0.0004, black, g)
    # The pedestal is clamped across the back edge of the tabletop.
    along = unit(np.array([0.633, -0.774, 0.0]))
    inside = np.cross(along, z)
    center = fr[10][0] + along * 0.01 + inside * 0.005
    box(center + z * 0.005, along, inside, [0.105, 0.048, 0.01], black, 10)
    box(center + z * 0.019, along, inside, [0.066, 0.043, 0.032], motor, 10)
    for sg in [-1, 1]:
        leg = center + along * sg * 0.048
        box(leg + z * 0.013, along, inside, [0.007, 0.047, 0.025], black, 10)
        bolt(leg + inside * 0.024 + z * 0.016, inside, 0.0026, 10)
    post(center + z * 0.044, z, 0.018, 0.014, black, 10)
    # Bracket underneath the back lip and the screw drawing it tight against the wood.
    anchor = center - along * 0.003 - inside * 0.028
    box(anchor - z * 0.007, along, inside, [0.044, 0.005, 0.023], black, 10)
    box(anchor - z * 0.018 + inside * 0.013, along, inside, [0.044, 0.03, 0.005], bracket, 10)
    post(anchor + inside * 0.022 - z * 0.012, z, 0.005, 0.013, silver, 10)
    p, t, mat = m.arrays()
    local = p.copy()
    for g, (o, ax) in fr.items():
        local[mat[:, 3] == g] = (p[mat[:, 3] == g] - o) @ ax.T
    with np.load(Path(__file__).with_name('links.npz')) as model:
        pts = model['points'].astype('float64') * 1e-05
        albedo = model['material'].astype('int32')
    fitted = np.zeros((len(pts), 6), 'int32')
    fitted[:, :4] = albedo
    base = mat[:, 3] == 10
    return (np.concatenate([local[base], pts]), np.concatenate([t[base], np.zeros((len(pts), 3, 2))]), np.concatenate([mat[base], fitted]), fr)
