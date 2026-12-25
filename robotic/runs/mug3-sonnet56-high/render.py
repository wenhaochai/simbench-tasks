"""Visible part of the mug as the calibrated camera sees it."""
import numpy as np
import cv2
from camera import raster, W, H
import meshes
import physics
from perception import CAM, pose_matrix, fill_holes


def xform(V, T):
    return V @ T[:3, :3].T + T[:3, 3]


def gripper_world(hand, opening):
    """(name, (V, F)) of the gripper for a hand pose and a finger opening."""
    out = [(n, (xform(v, hand), f)) for n, (v, f) in meshes.gripper_body_parts()]
    for s in (1, -1):
        link, fin = meshes.finger_parts(s)
        off = np.array([s * max(opening, 0.0026) / 2, 0, 0])
        out += [('white', (xform(v + off, hand), f)) for v, f in link]
        out.append(('orange', (xform(fin[0] + off, hand), fin[1])))
    return out


def scene_depth(parts, origin, size, scale, cam=CAM):
    """Depth image of a list of (V, F) inside a window."""
    x0, y0 = origin
    w, h = size
    if not parts:
        return np.full((h * scale, w * scale), np.inf)
    V, F = meshes.merge(parts)
    Xc = cam.to_cam(V)
    uv = (cam.project_cam(Xc) - [x0, y0]) * scale
    return raster(uv[F], Xc[F][:, :, 2], w * scale, h * scale)[1]


def mug_mask(mug_parts, occluders, scale=3):
    """mug_parts / occluders: lists of (V, F) in world coordinates -> bool (H, W)."""
    out = np.zeros((H, W), bool)
    V, F = meshes.merge(mug_parts)
    Xc = CAM.to_cam(V)
    if not np.isfinite(Xc).all() or Xc[:, 2].min() < 0.05:
        return out
    uv = CAM.project_cam(Xc)
    lo = np.clip(np.floor(uv.min(0)).astype(int) - 2, 0, [W, H])
    hi = np.clip(np.ceil(uv.max(0)).astype(int) + 2, 0, [W, H])
    w, h = hi - lo
    if w <= 0 or h <= 0:
        return out
    ids, depth = raster(((uv - lo) * scale)[F], Xc[F][:, :, 2], w * scale, h * scale)
    m = ids >= 0
    # the reference masks are solid: the holes of the handle count as mug
    m = fill_holes(m)
    if m.any():
        depth = depth.copy()
        hole = m & (ids < 0)
        depth[hole] = np.median(depth[ids >= 0])
        occ = scene_depth(occluders, lo, (w, h), scale)
        m &= depth < occ + 0.001
    cov = cv2.resize(m.astype(np.float32), (int(w), int(h)), interpolation=cv2.INTER_AREA)
    out[lo[1]:hi[1], lo[0]:hi[0]] = cov >= 0.7
    return out


def make_masks(mug_T, opening, hand_T, tree_pose, mug, tree, table_z):
    """Masks of all frames of one simulation run."""
    mv, mf = meshes.mug_mesh(mug, n=36)
    T = pose_matrix(*tree_pose, z=table_z)
    # pegs do not occlude: the reference masks include a peg that passes through the handle
    tree = [(xform(v, T), f) for n, (v, f) in meshes.tree_parts(tree) if not n.startswith('peg')]
    out = np.zeros((len(mug_T), H, W), bool)
    for i in range(len(mug_T)):
        occ = [vf for _, vf in gripper_world(hand_T[i], opening[i])] + tree
        out[i] = mug_mask([(xform(mv, mug_T[i]), mf)], occ)
    return out
