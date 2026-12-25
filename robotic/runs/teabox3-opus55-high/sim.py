"""Tea-box door simulator.  usage: python sim.py IN OUT [--render]"""
import sys, os, json, time
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from simcore import Sim, Cam
from render import GeomMeshes, raster
from boxfit import fit_box_pose
import mujoco


def make_cam(P):
    C = P['cam']
    return Cam(C['f'], C['cx'], C['cy'], C['k1'], C['pitch'], C['roll'], C['h'])


def door_masks(S, out, cam):
    m = S.m
    GM = GeomMeshes(m, sub_names=('door_front',))
    geoms = [g for g in GM.local]
    door = m.geom('door_front').id
    # only geoms that can occlude the door matter; skip robot base etc. by depth test anyway
    M = np.zeros((len(out), 480, 640), bool)
    for i, st in enumerate(out):
        T, I = GM.world_tris(st['geom_xpos'], st['geom_xmat'], geoms)
        uv = cam.proj(T.reshape(-1, 3)).reshape(-1, 3, 2)
        z = cam.tocam(T.reshape(-1, 3))[:, 2].reshape(-1, 3)
        # cull triangles outside the door's screen bbox (cheap speed-up)
        dsel = I == door
        du = uv[dsel].reshape(-1, 2)
        x0, y0 = du.min(0) - 2; x1, y1 = du.max(0) + 2
        keep = dsel | ~((uv[:, :, 0].max(1) < x0) | (uv[:, :, 0].min(1) > x1) | (uv[:, :, 1].max(1) < y0) | (uv[:, :, 1].min(1) > y1))
        zb, ib = raster(uv[keep], z[keep], I[keep])
        M[i] = ib == door
    return M, GM, geoms


def clean_inputs(t, J, Gr):
    """Make the recorded robot inputs safe to use: finite, time non-decreasing."""
    t = np.asarray(t, float).reshape(-1)
    J = np.asarray(J, float).reshape(len(t), -1)[:, :5]
    Gr = np.asarray(Gr, float).reshape(len(t), -1)[:, 0] if np.ndim(Gr) > 1 else np.asarray(Gr, float).reshape(-1)
    def fill(x):
        x = x.copy(); ok = np.isfinite(x)
        if ok.all() or not ok.any():
            return np.nan_to_num(x)
        idx = np.arange(len(x)); x[~ok] = np.interp(idx[~ok], idx[ok], x[ok]); return x
    t = fill(t); Gr = fill(Gr)
    J = np.stack([fill(J[:, k]) for k in range(J.shape[1])], 1)
    t = np.maximum.accumulate(t)
    return t, J, Gr


def sane(S, out, pose):
    """Detect a numerically blown-up simulation (non-finite or absurd box motion)."""
    for st in out:
        if not np.all(np.isfinite(st['qpos'])):
            return False
    bid = S.m.body('box').id
    p0 = out[0]['xpos'][bid]
    for st in out:
        p = st['xpos'][bid]
        if np.linalg.norm(p[:2] - p0[:2]) > 0.5 or p[2] < -0.05 or p[2] > 0.5:
            return False
    return True


def run_physics(P, pose, t, J, Gr, t0):
    """One simulation run; only if it blows up numerically is it repeated with a smaller step."""
    dt = P['phys'].get('dt', 0.002)
    for attempt in range(3):
        P2 = json.loads(json.dumps(P)); P2['phys']['dt'] = dt
        S = Sim(P2, pose)
        out = S.run(t, J, Gr)
        if sane(S, out, pose) or time.time() - t0 > 25:
            return S, out
        print('simulation unstable, retry with dt', dt / 2)
        dt /= 2
    return S, out


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    IN, OUT = a[0], a[1]
    do_render = '--render' in sys.argv
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    P = json.load(open(os.path.join(HERE, 'params.json')))
    cam = make_cam(P)
    first = cv2.imread(os.path.join(IN, 'first.png'))
    mask0 = cv2.imread(os.path.join(IN, 'mask_door.png'), 0) > 127
    R = np.load(os.path.join(IN, 'robot.npz'))
    t, J, Gr = clean_inputs(R['t'], R['joints'], R['gripper'])
    # 1. start state: box pose fitted to the door mask of the first frame
    pose, loss = fit_box_pose(cam, P['G'], mask0, P['init_poses'])
    # 2. physics
    S, out = run_physics(P, pose, t, J, Gr, t0)
    # 3. door masks (visible part of the door front)
    M, GM, geoms = door_masks(S, out, cam)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), door=M)
    print('box pose %s (iou %.3f), sim+masks %.1fs' % (np.round(pose, 4), 1 - loss, time.time() - t0))
    if do_render:
        from video import CameraRenderer, NovelRenderer, write_video
        cr = CameraRenderer(cam, first, GM, S.m, out[0], geoms)
        write_video(os.path.join(OUT, 'camera.mp4'), [cr.frame(st) for st in out])
        O = np.array(pose[:2] + [0.0]) if isinstance(pose, list) else np.array([pose[0], pose[1], 0.0])
        target = np.array([0.0, 0.47, 0.12])
        ncam = Cam.look_at([0.55, -0.15, 0.55], target, 560)
        nr = NovelRenderer(ncam, GM, S.m, geoms)
        write_video(os.path.join(OUT, 'novel.mp4'), [nr.frame(st) for st in out])
        print('render done %.1fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
