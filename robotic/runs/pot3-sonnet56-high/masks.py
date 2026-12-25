"""Visible part of the pot for a camera: z-buffer of pot, gripper and kitchen."""
import numpy as np
import params as P
import meshes
import raster

SS = 3                  # supersampling of the masks


def kitchen_tris():
    parts = [meshes.counter_top(), meshes.sink_bowl()]
    return np.concatenate([p[0] for p in parts])


def static_depth(cam):
    d = np.zeros((cam.h, cam.w))
    raster.raster(cam, kitchen_tris(), d)
    fx, fy = P.FAUCET
    m = meshes.Mesh()
    m.tube((fx, fy, P.Z_COUNTER), (fx, fy, P.Z_COUNTER + 1.75), 0.14, 0.12, (0, 0, 0))
    raster.raster(cam, m.arrays()[0], d)
    return d


def place(tris, pos, mat):
    return tris @ np.asarray(mat).T + pos


def downsample(a, ss):
    h, w = a.shape
    return a.reshape(h//ss, ss, w//ss, ss).mean((1, 3))


def pot_coverage(cam, static, pot_tris, gripper_tris=None):
    d = static.copy()
    if gripper_tris is not None:
        raster.raster(cam, gripper_tris, d)
    ids = np.zeros((cam.h, cam.w), np.uint8)
    raster.raster(cam, pot_tris, d, ids, np.ones(len(pot_tris), np.uint8))
    return downsample(ids.astype(np.float32), cam.ss)


def predict(res):
    cam = raster.Camera(ss=SS)
    static = static_depth(cam)
    pot_t = meshes.pot()[0]
    out = []
    for k in range(len(res['pot_pos'])):
        g = place(meshes.gripper(*res['gap'][k])[0], res['hand_pos'][k], res['hand_mat'][k])
        out.append(pot_coverage(cam, static, place(pot_t, res['pot_pos'][k], res['pot_mat'][k]), g) > 0.5)
    return np.array(out)
