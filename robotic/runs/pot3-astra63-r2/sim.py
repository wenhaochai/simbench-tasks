"""Reconstruct and simulate the toy kitchen from the specified input directory."""
import os
for lib in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[lib]='1'
import argparse
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
from scene import init_pose
from physics import simulate
from render import views, moving


def video(path,size):
    import imageio_ffmpeg
    writer=imageio_ffmpeg.write_frames(str(path),(size,size),fps=5,codec='libx264',
                 pix_fmt_in='rgb24',pix_fmt_out='yuv420p',macro_block_size=1,
                 output_params=['-threads','1','-crf','14','-preset','veryfast','-movflags','+faststart'],quality=None)
    writer.send(None)
    return writer


def run(src, out, render):
    out.mkdir(parents=True,exist_ok=True)
    first=cv2.imread(str(src/'first.png'))
    mask=cv2.imread(str(src/'mask_pot.png'),cv2.IMREAD_GRAYSCALE)>0
    with np.load(src/'robot.npz') as log:
        t=np.asarray(log['t'],float)
        states=np.asarray(log['state'],float)
    poses,rotations,arm=simulate(t,states,init_pose(mask,first))
    camera,novel=views(first,mask,render)
    masks=[]
    if render:
        a=video(out/'camera.mp4',camera.camera.size)
        b=video(out/'novel.mp4',novel.camera.size)
    try:
        for pos,rot,state in zip(poses,rotations,arm):
            mesh=moving(pos,rot,state)
            silhouette,rgb=camera.draw(mesh,pos,state,True)
            masks.append(silhouette)
            if render:
                a.send(rgb)
                b.send(novel.draw(mesh,pos,state)[1])
    finally:
        if render:
            a.close()
            b.close()
    np.savez_compressed(out/'masks.npz',pot=np.asarray(masks,dtype=bool))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--render',action='store_true')
    args=cli.parse_args()
    run(args.input,args.output,args.render)
