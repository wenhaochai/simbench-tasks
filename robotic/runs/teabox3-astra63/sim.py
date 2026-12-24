"""Simulate Moss manipulating the tea box from a single calibrated image."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from pathlib import Path
import numpy as np
import cv2
from scene import estimate, motion
from physics import simulate
from geometry import masks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--render',action='store_true')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(exist_ok=True,parents=True)
    image=cv2.imread(str(args.input/'first.png'))
    door=cv2.imread(str(args.input/'mask_door.png'),cv2.IMREAD_GRAYSCALE)
    start=estimate(image,door)
    with np.load(args.input/'robot.npz',allow_pickle=False) as record:
        robot=motion(record)
        states=simulate(record['t'],robot,start)
    labels=masks(states,robot)
    np.savez_compressed(args.output/'masks.npz',door=labels)
    if args.render:
        from render import render
        render(args.output,image,door,states,robot)


if __name__=='__main__':
    main()
