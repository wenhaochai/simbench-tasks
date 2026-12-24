"""Simulate one clip of the mug rack scene."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from pathlib import Path
import numpy as np
import cv2
from mechanics import Settings,simulate,trajectory
from calibration import fit_mug,fit_stand
from projection import Masks


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--render',action='store_true')
    args=ap.parse_args()
    cv2.setNumThreads(1)
    # Keep the video encoders on the same logical CPU as the renderer.
    if args.render and hasattr(os,'sched_getaffinity'):
        try:
            os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
        except OSError:
            pass
    root=args.input; out=args.output
    out.mkdir(exist_ok=True,parents=True)
    first=cv2.imread(str(root/'first.png'))
    mask=cv2.imread(str(root/'mask_mug.png'),0)>0
    with np.load(root/'robot.npz') as src:
        data=dict(src)
    s=Settings()
    mug=fit_mug(s,first,mask)
    tree=fit_stand(s,first)
    robot=trajectory(data,s)
    poses=simulate(s,robot,mug,tree)
    hands=robot[0][robot[3]]
    m=Masks(s,tree).sequence(poses,hands,robot[4])
    np.savez_compressed(out/'masks.npz',mug=m)
    if args.render:
        from render import movies
        movies(s,out,poses,hands,robot[4],tree,first,mask)

if __name__=='__main__':main()
