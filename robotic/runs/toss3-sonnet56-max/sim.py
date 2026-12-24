"""Simulator of the scene: SO-100 arm, red cube, black cube on a table.

    python sim.py IN OUT [--render]

IN  has first.png, mask_cube.png, robot.npz (t, joints, gripper, hand).
OUT gets masks.npz (cube: bool (len(t), 480, 640)) and, with --render, camera.mp4 and novel.mp4."""
import argparse
import json
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
sys.dont_write_bytecode = True                      # the submission directory is read-only
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2
import model as M
import render as Rd
import perceive as Pc

cv2.setNumThreads(1)


def load_params():
    """params.json: several different good parameter sets found by the search on the dev videos. Three videos
    do not pin the physics down, so none of them is trusted alone."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params.json')
    with open(path) as f:
        return json.load(f)


def members(n=4, seed=1):
    """Small deviations of the size the start state and the fitted values are uncertain by. Member 0 = none."""
    rng = np.random.default_rng(seed)
    out = [(np.zeros(3), 0.0, 0.0, 1.0)]
    for _ in range(n - 1):
        out.append((np.r_[rng.normal(0, 0.001, 2), rng.normal(0, 0.035)],     # red cube start: m, m, rad
                    rng.normal(0, 0.004),                                     # gripper timing, s
                    rng.normal(0, 0.2),                                       # grip margin, deg
                    np.exp(rng.normal(0, 0.07))))                             # table friction, factor
    return out


def typical_run(t, joints, gripper, red, black, sets, per_set=8, budget_s=25.0):
    """The throw is chaotic and the fitted physics is uncertain, so one arbitrary run is often an outlier.
    Simulate complete runs with each parameter set, each slightly perturbed, and return the single one that
    is closest to all the others (the medoid), unchanged. Only the simulated runs are compared with each
    other; nothing recorded is used to choose."""
    jobs = [(i, m) for m in range(per_set) for i in range(len(sets))]       # every set once before any twice
    variants = [members(per_set, 1 + i) for i in range(len(sets))]
    drives, runs, seen, used = {}, [], [], []
    start = time.time()
    for i, m in jobs:
        jit, d_delay, d_squeeze, mu = variants[i][m]
        p = dict(M.DEFAULT, **sets[i])
        p['grip_delay'] += d_delay
        p['jaw_squeeze'] += d_squeeze
        p['table_mu'] *= mu
        key = (p['dt'], p['delay'], p['spline'])
        if key not in drives:
            drives[key] = M.RobotDrive(t, joints, gripper, *key)
        run = M.simulate(t, joints, gripper, red + jit, black, p, drive=drives[key])
        runs.append(run)
        seen.append(Rd.project(run['cube'][:, :3]))
        used.append((i, m))
        if len(runs) >= len(sets) and time.time() - start > budget_s:
            break
    seen = np.stack(seen)                                                     # (runs, frames, 2) pixels
    cost = [np.minimum(np.linalg.norm(seen - s, axis=2), 100.0).sum() for s in seen]
    best = int(np.argmin(cost))
    print('simulated %d runs in %.1f s, showing parameter set %d, variant %d'
          % (len(runs), time.time() - start, *used[best]))
    return runs[best]


def masks_of(sim, t):
    robot = M.pieces()
    red = M.cube_piece(M.RED_SIZE)
    blk = M.cube_piece(M.BLACK_SIZE, M.BLACK)
    q, _ = sim['traj'](t)
    occ = Rd.Occluders(robot, q, sim['jaw'])
    out = np.zeros((len(t), M.H, M.W), bool)
    for i in range(len(t)):
        o = occ.frame(i)
        if sim['black'] is not None:
            p = sim['black'][i]
            o = o + [(blk, Rd.quat2mat(p[3:]), p[:3])]
        out[i] = Rd.cube_mask(red, sim['cube'][i], o)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--render', action='store_true')
    args = ap.parse_args()

    img = cv2.imread(os.path.join(args.inp, 'first.png'))
    mask = cv2.imread(os.path.join(args.inp, 'mask_cube.png'), cv2.IMREAD_GRAYSCALE) > 127
    r = np.load(os.path.join(args.inp, 'robot.npz'))
    t, joints, gripper = r['t'].astype(float), r['joints'].astype(float), r['gripper'].astype(float)

    red, iou, black, black_mask = Pc.start_state(img, mask, joints[0], gripper[0])
    print('red cube x=%.4f y=%.4f yaw=%.1f deg (mask IoU %.3f)' % (red[0], red[1], np.degrees(red[2]), iou))
    print('black cube', 'not found' if black is None else 'x=%.4f y=%.4f' % (black[0], black[1]))

    sim = typical_run(t, joints, gripper, red, black, load_params())
    print('red cube ends at', np.round(sim['cube'][-1, :3], 3).tolist())

    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, 'masks.npz'), cube=masks_of(sim, t))
    if args.render:
        import video
        video.write_videos(args.out, sim, t, img, mask, black_mask, joints[0], gripper[0])


if __name__ == '__main__':
    main()
