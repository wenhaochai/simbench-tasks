"""Rendering: door masks (visible door pixels, with the robot occluding it) and RGB frames."""
import numpy as np
import raycast
import robot as RB
from scene import P, mw_axes


def door_pose(q, th):
    """door plane origin, ex (along door), ez (up), n (into microwave) in world for hinge angle th"""
    X, Y, psi = q
    M = mw_axes(psi); o = np.array([X, Y, P['hinge_z']])
    ct, st = np.cos(-th), np.sin(-th)
    ex = M @ np.array([ct, st, 0]); ny = M @ np.array([-st, ct, 0])
    return o, ex, M[:, 2], ny


def robot_scene(HF, grip, f, with_arm=True):
    sc = raycast.Scene(); info = []
    pid = 0
    for side in ('left', 'right'):
        T = HF[side][f]; g = grip[side][f]
        for kind, Tl, dims, col, name in RB.hand_parts(g):
            Tw = T @ Tl
            pl = raycast.box_planes(Tw, dims) if kind == 'box' else raycast.prism_planes(Tw, dims[0], dims[1])
            sc.add_poly(pl, pid, col); info.append((side, name, col)); pid += 1
    return sc, info


def door_bbox(cam, q, th, margin=4):
    o, ex, ez, ny = door_pose(q, th)
    W, H = P['door_W'], P['door_H']; a = P['hinge_a']
    pts = np.array([o + ex * x + ez * z + ny * P['hinge_b'] for x in (a - 0.08, a + W + 0.08) for z in (-0.06, H + 0.08)])
    uv, z = cam.project(pts)
    if np.any(z <= 0): return (0, 0, cam.W, cam.H)
    x0 = int(max(uv[:, 0].min() - margin, 0)); x1 = int(min(uv[:, 0].max() + margin, cam.W))
    y0 = int(max(uv[:, 1].min() - margin, 0)); y1 = int(min(uv[:, 1].max() + margin, cam.H))
    return (x0, y0, max(x1, x0 + 1), max(y1, y0 + 1))


DOOR_T = -0.018   # door thickness: layers from the masked front plane towards the viewer
DOOR_NL = 6

def door_depth(cam, loc, q, th, bb=None):
    o, ex, ez, ny = door_pose(q, th)
    if bb is None: bb = door_bbox(cam, q, th)
    dd = raycast.cast_masked_plane(cam, o + P['hinge_b'] * ny, ex, ez, *loc, bbox=bb)
    if DOOR_T != 0:
        for off in np.linspace(0, DOOR_T, DOOR_NL)[1:]:
            dd = np.minimum(dd, raycast.cast_masked_plane(cam, o + (P['hinge_b'] + off) * ny, ex, ez, *loc, bbox=bb))
    return dd

def door_mask(cam, loc, q, th, HF, grip, f):
    bb = door_bbox(cam, q, th)
    dd = door_depth(cam, loc, q, th, bb)
    vis = np.isfinite(dd)
    if not vis.any(): return vis
    sc, _ = robot_scene(HF, grip, f)
    dr, _, _ = raycast.cast(cam, sc, bbox=bb)
    return vis & (dd < dr)
