"""Simulate an instrumented UR5 picking a plastic mug off a foam mat."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from pathlib import Path
import cv2
import numpy as np
from model import Scene
from estimate import fit_mug, fit_stand
from view import Video


def movies(out,video,tree,first,mask):
    from studio import Studio
    import imageio_ffmpeg
    for name in ('camera','novel'):
        renderer=Studio(video,tree,first,mask,name=='novel')
        writer=imageio_ffmpeg.write_frames(str(out/(name+'.mp4')),(640,360),pix_fmt_in='bgr24',
                fps=10,codec='libx264',macro_block_size=1,quality=None,
                output_params=['-crf','15','-preset','fast','-threads','1','-movflags','+faststart'])
        writer.send(None)
        try:
            for j in range(len(video.out)):
                writer.send(renderer.frame(j))
        finally:
            writer.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--render',action='store_true')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    first=cv2.imread(str(args.source/'first.png'))
    mask=cv2.imread(str(args.source/'mask_mug.png'),cv2.IMREAD_GRAYSCALE)>0
    with np.load(args.source/'robot.npz') as data:
        robot=dict(data)
    scene=Scene()
    mug=fit_mug(scene,mask)
    tree=fit_stand(scene,first)
    states,arms=scene.simulate(robot,mug,tree)
    video=Video(scene,tree,states,arms,robot)
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/'masks.npz',mug=video.masks())
    if args.render: movies(args.out,video,tree,first,mask)

if __name__=='__main__':
    main()
