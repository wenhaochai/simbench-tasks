#!/usr/bin/env python3
"""Run one simulation from the supplied initial view and SO-100 motion."""
import os
for env in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[env] = '1'
import argparse
from pathlib import Path
import cv2
import numpy as np
from scene import motion, transforms, CAM
from physics import integrate, PROPS
from initialize import setup
from render import generate


# Jointly fitted blade shape and dimensions. Distances in mm and taper in radians.
BLADES = dict(reach=11.3962, taper=.149771, lateral=-6.35278,
              factor=.427904, zero=3.25097, transverse=.596455)


def simulate(inputs, output, render):
    cv2.setNumThreads(1)
    first = cv2.imread(str(inputs/'first.png'))
    mask = cv2.imread(str(inputs/'mask_rope.png'),cv2.IMREAD_GRAYSCALE)
    start, s0 = setup(first, mask, PROPS, CAM)
    with np.load(inputs/'robot.npz') as data:
        t = data['t']
        joints = motion(data)
    poses = transforms(joints, **BLADES)
    rope, bead = integrate(t, poses, start, s0, PROPS, steps=83, iters=9)
    output.mkdir(parents=True, exist_ok=True)
    generate(joints, poses, rope, bead, PROPS, first, mask, output, render)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inputs',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--render', action='store_true')
    args=cli.parse_args()
    simulate(args.inputs,args.output,args.render)
