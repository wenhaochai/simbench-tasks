"""Airbot toy scene. See NOTES.md for model and calibration details."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
from model import initial,left_hand,right_hand
from dynamics import simulate
from settings import LEFT,RIGHT,PHYS
from view import Models,silhouettes,movies


def solve(src,dst,render=False):
    dst=Path(dst)
    dst.mkdir(exist_ok=True,parents=True)
    d,im,mask,b,r=initial(src)
    left,right=left_hand(d,LEFT),right_hand(d,RIGHT)
    states=simulate(d['t'],b,r,left,right,PHYS)
    models=Models(left,right)
    ball=silhouettes(states,models)
    np.savez_compressed(dst/'masks.npz',ball=ball)
    if render:
        movies(dst,states,models,im,mask)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--render',action='store_true')
    solve(**vars(ap.parse_args()))
