"""Visible part of the door: exact silhouettes of convex bodies seen by the calibrated camera (no OpenGL needed)."""
import numpy as np, cv2, mujoco
import model as M

_c = np.linspace(0, 2 * np.pi, 21)[:-1]
_s = np.array([[np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)] for b in (-1.35, -.8, -.4, 0, .4, .8, 1.35) for a in _c[::2]])


def local_vertices(mj, i, grow=0.0):
    t, s = mj.geom_type[i], mj.geom_size[i].copy()
    G = mujoco.mjtGeom
    s[:{G.mjGEOM_CAPSULE: 1, G.mjGEOM_CYLINDER: 2}.get(t, 3)] += grow
    if t == G.mjGEOM_BOX:
        return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
    if t == G.mjGEOM_CYLINDER:
        return np.vstack([np.c_[np.cos(_c) * s[0], np.sin(_c) * s[0], np.full(20, z)] for z in (-s[1], s[1])])
    if t == G.mjGEOM_CAPSULE:
        return np.vstack([_s * s[0] + [0, 0, z] for z in (-s[1], s[1])])
    if t == G.mjGEOM_SPHERE:
        return _s * s[0]
    if t == G.mjGEOM_MESH:
        k = mj.geom_dataid[i]
        a = mj.mesh_vertadr[k]
        return mj.mesh_vert[a:a + mj.mesh_vertnum[k]].copy()
    return None


def fill(img, uv, val):
    p = np.clip(uv, -4000, 4000)
    h = cv2.convexHull(np.round(p * 16).astype(np.int32))
    cv2.fillConvexPoly(img, h, val, lineType=cv2.LINE_8, shift=4)


# fingers, palm and knuckles are simpler than the real parts; their outline in the videos lies about 2 mm further out
OUTLINE = {k: 0.002 for k in ('pad', 'padlow', 'prox', 'prox2', 'palm0', 'palm1', 'palm2', 'lobeL', 'lobeR')}


class Silhouettes:
    def __init__(self, mj, pose):
        self.mj, self.pose = mj, pose
        self.robot = [i for i in range(mj.ngeom) if mj.geom(i).name.startswith(M.SIDES) and mj.geom_group[i] == 1]
        self.verts = {i: local_vertices(mj, i, OUTLINE.get(mj.geom(i).name.split('_')[-1], 0.0)) for i in self.robot}
        self.slab = mj.geom('door_slab').id
        self.jd = mj.joint('door').qposadr[0]

    def door(self, d, theta):
        img = np.zeros((480, 640), np.uint8)
        fill(img, M.project(M.door_points(self.pose, theta)), 1)
        # door frame: which faces of the slab does the camera see?
        o, R, h = d.geom_xpos[self.slab], d.geom_xmat[self.slab].reshape(3, 3), self.mj.geom_size[self.slab]
        cam = (M.CAM_POS - o) @ R
        for i in self.robot:
            v = self.verts[i] @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
            if ((v - M.CAM_POS) @ M.CAM_R[2] < 0.03).all():
                continue
            q = (v - o) @ R
            front = hidden = -1.0
            for ax in range(3):
                for sg in (-1, 1):
                    gap = (sg * q[:, ax]).min() - h[ax]      # clearance beyond this face
                    if sg * cam[ax] > h[ax]:
                        front = max(front, gap)
                    else:
                        hidden = max(hidden, gap)
            if front >= hidden:                               # nothing of the door can hide this body
                v = v[(v - M.CAM_POS) @ M.CAM_R[2] > 0.03]
                fill(img, M.project(v), 0)
        return img.astype(bool)


def door_masks(mj, Q, pose):
    d = mujoco.MjData(mj)
    S = Silhouettes(mj, pose)
    out = np.zeros((len(Q), 480, 640), bool)
    for k, q in enumerate(Q):
        d.qpos[:] = q
        mujoco.mj_kinematics(mj, d)
        out[k] = S.door(d, q[S.jd])
    return out
