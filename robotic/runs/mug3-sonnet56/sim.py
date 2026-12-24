"""python sim.py IN OUT [--render]"""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
sys.dont_write_bytecode = True
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot
cv2.setNumThreads(1)
import scene as S, physics, raster, models

def quat_R(q):
    return Rot.from_quat(np.r_[q[1:], q[0]]).as_matrix()

def scene_tris(rob, k, pose, finger, mug, tree):
    """Triangles of one frame; ids: 1 mug, 2 tree, 3 robot."""
    pos, q, _, joints = rob(k)
    mt = mug[0] @ quat_R(pose[3:]).T + pose[:3]
    arm = models.arm_model(joints)
    grip = models.gripper_model(pos, Rot.from_quat(q).as_matrix(), finger)
    parts = [(mt, mug[1], 1), (tree[0], tree[1], 2), (arm[0], arm[1], 3), (grip[0], grip[1], 3)]
    return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
            np.concatenate([np.full(len(p[0]), p[2], np.uint8) for p in parts]))

def buffers(cam, bg=None):
    return (np.zeros((cam.h, cam.w)), None if bg is None else bg.copy(), np.zeros((cam.h, cam.w), np.uint8))

def run(indir, outdir, render=False, params=None):
    os.makedirs(outdir, exist_ok=True)
    img = cv2.imread(os.path.join(indir, 'first.png'))
    mask = cv2.imread(os.path.join(indir, 'mask_mug.png'), 0) > 127
    rec = dict(np.load(os.path.join(indir, 'robot.npz')))
    tree_pose, qt = S.fit_tree(img)
    mug_pose, qm = S.fit_mug(mask)
    print(f'tree {np.round(tree_pose, 3)} iou {qt:.2f}; mug {np.round(mug_pose, 3)} iou {qm:.2f}', flush=True)
    poses, fingers = physics.simulate(rec, tree_pose, mug_pose, params)
    rob = physics.Robot(rec)
    mug, tree = models.mug_model(), models.tree_model(tree_pose)
    cam = raster.Camera(S.CAM_R, S.CAM_T, S.F, 640, 360)
    masks = np.zeros((rob.n, 360, 640), bool)
    for k in range(rob.n):
        tris, col, ids = scene_tris(rob, k, poses[k], fingers[k], mug, tree)
        zb, _, idb = buffers(cam)
        raster.draw(cam, tris[ids == 1], col[ids == 1], ids[ids == 1], zb, None, idb, light=False)
        ys, xs = np.nonzero(idb)
        if len(ys):   # only triangles that can cover the mug need to be drawn
            Xc = tris @ cam.R.T + cam.t
            uv = cam.f * Xc[..., :2] / np.maximum(Xc[..., 2:], .03) + [320, 180]
            near = ((ids != 1) & (uv[..., 0].max(1) >= xs.min()) & (uv[..., 0].min(1) <= xs.max() + 1)
                    & (uv[..., 1].max(1) >= ys.min()) & (uv[..., 1].min(1) <= ys.max() + 1))
            raster.draw(cam, tris[near], col[near], ids[near], zb, None, idb, light=False)
        masks[k] = idb == 1
    np.savez_compressed(os.path.join(outdir, 'masks.npz'), mug=masks)
    if render:
        import video
        video.render(outdir, img, mask, rob, poses, fingers, mug, tree, tree_pose)
    return masks, poses

if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], '--render' in sys.argv[3:])
