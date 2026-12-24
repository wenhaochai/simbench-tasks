#!/usr/bin/env python3
"""python sim.py IN OUT [--render]

IN:  first.png, mask_foam.png, robot.npz
OUT: masks.npz (and with --render also camera.mp4, novel.mp4)
"""
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
sys.dont_write_bytecode = True

import json
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import table_scaled, CAM, FOAM_ZREF                  # noqa: E402
from observe import Foam, fit_start, robot_depth                # noqa: E402
from physics import simulate                                    # noqa: E402

cv2.setNumThreads(1)


def start_pose(first, mask, depth0, z_table):
    """Fit at the reference table height, then carry the result to this height
    (seen from the camera, position and size scale together)."""
    ref, iou = fit_start(first, mask, depth0, table_scaled(FOAM_ZREF), FOAM_ZREF)
    s = (CAM['C'][2] - z_table) / (CAM['C'][2] - FOAM_ZREF)
    return np.array([ref[0] * s, ref[1] * s, ref[2]]), iou


def main(argv):
    args = [a for a in argv if a != '--render']
    render = '--render' in argv
    if len(args) != 2:
        sys.exit(__doc__)
    inp, out = Path(args[0]), Path(args[1])
    out.mkdir(parents=True, exist_ok=True)

    with np.load(inp / 'robot.npz') as z:
        robot = {k: z[k] for k in z.files}
    first = cv2.imread(str(inp / 'first.png'), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(inp / 'mask_foam.png'), cv2.IMREAD_GRAYSCALE)
    with open(Path(__file__).resolve().parent / 'params.json') as fh:
        prm = json.load(fh)

    # start state: the piece lies flat on the table; fit where and which way
    z_table = prm['z_table']
    size = table_scaled(z_table) * prm['size_scale']
    depth0 = robot_depth(robot, 0)
    start, iou = start_pose(first, mask, depth0, z_table)
    print(f'start x={start[0]:.3f} y={start[1]:.3f} yaw={np.degrees(start[2]):.1f} deg, outline IoU {iou:.3f}')

    # one forward run of the physics
    Rs, ps, size = simulate(robot, start, prm)

    # what the camera sees of the piece
    inner = prm.get('inner', (1.0, 1.0, 1.0))
    foam = Foam(size, inner)
    masks = np.zeros((len(Rs), 480, 640), bool)
    for k in range(len(Rs)):
        masks[k] = foam.visible(Rs[k], ps[k], depth0 if k == 0 else robot_depth(robot, k))
    np.savez_compressed(out / 'masks.npz', foam=masks)
    tilt = np.degrees(np.arccos(np.clip(Rs[-1, 2, 2], -1, 1)))
    print(f'{len(Rs)} frames, final tilt of the piece {tilt:.0f} deg')

    if render:
        from video import render_videos
        render_videos(out, first, mask, robot, Rs, ps, size, z_table, inner, prm)


if __name__ == '__main__':
    main(sys.argv[1:])
