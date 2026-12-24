"""Run the calibrated two-arm towel simulation and record its visible silhouette."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
from contextlib import ExitStack,closing
import time
import numpy as np
import cv2
cv2.setNumThreads(1)
import scene,solver,render,robot


def encoder(path):
    import imageio_ffmpeg
    stream=imageio_ffmpeg.write_frames(str(path),(640,480),fps=10,codec='libx264',quality=None,
            pix_fmt_in='rgb24',pix_fmt_out='yuv420p',ffmpeg_log_level='error',
            output_params=['-threads','1','-preset','veryfast','-crf','16','-movflags','+faststart'])
    stream.send(None)
    return stream


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--render',action='store_true')
    args=cli.parse_args()
    src,dst=args.input,args.output
    dst.mkdir(parents=True,exist_ok=True)
    first=cv2.cvtColor(cv2.imread(str(src/'first.png')),cv2.COLOR_BGR2RGB)
    mask=cv2.imread(str(src/'mask_towel.png'),cv2.IMREAD_GRAYSCALE)>127
    with np.load(src/'robot.npz') as rec:
        arms=[scene.frames(rec,k) for k in range(2)]
        n=len(rec['t'])
    start=time.monotonic()
    trajectory,pads=solver.run(mask,arms)
    print('Simulated %d frames in %.2f s'%(n,time.monotonic()-start),flush=True)
    renderer=render.Renderer(first,mask,trajectory[0],args.render)
    masks=np.empty((n,480,640),bool)
    with ExitStack() as files:
        writers=[]
        if args.render:
            for name in ('camera.mp4','novel.mp4'):
                writers.append(files.enter_context(closing(encoder(dst/name))))
        for j,shape in enumerate(trajectory):
            rig=robot.robot(arms,pads[j],j)
            masks[j],images=renderer.draw(shape,rig)
            for w,im in zip(writers,images):w.send(im)
    np.savez_compressed(dst/'masks.npz',towel=masks)
    print('Done in %.2f s'%(time.monotonic()-start),flush=True)


if __name__=='__main__':
    main()
