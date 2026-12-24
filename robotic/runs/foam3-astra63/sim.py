"""Run with: python sim.py IN OUT [--render]."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
from pathlib import Path
import numpy as np
import cv2
from model import Robot, start_pose, simulate, material, PARAM
from graphics import Scene, encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--render',action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    src,dst = args.input,args.output
    dst.mkdir(parents=True,exist_ok=True)
    first = cv2.imread(str(src/'first.png'))
    mask = cv2.imread(str(src/'mask_foam.png'),cv2.IMREAD_GRAYSCALE)
    with np.load(src/'robot.npz') as motion:
        robot = Robot(motion)
    init = start_pose(mask)
    t,r,_ = simulate(robot,init)
    h = material(PARAM)[0][2]
    scene = Scene(robot, t, r, h, first, args.render)
    foam = np.empty((len(t),480,640),dtype=bool)
    writers = []
    try:
        if args.render:
            for view in ['camera','novel']:
                writers.append(encoder(dst/(view+'.mp4')))
        for j in range(len(t)):
            foam[j],a,b = scene.frame(j)
            if args.render:
                writers[0].send(a)
                writers[1].send(b)
    finally:
        for w in writers:
            w.close()
    np.savez_compressed(dst/'masks.npz',foam=foam)


if __name__ == '__main__':
    main()
