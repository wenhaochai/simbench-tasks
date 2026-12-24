"""Run a scoop simulation: python sim.py IN OUT [--render]."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import time
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
from scene import Scene
from render import Renderer


def videos(renderer,path):
    import imageio_ffmpeg as ff
    for photo,name in [(True,'camera'),(False,'novel')]:
        writer=ff.write_frames(str(path/(name+'.mp4')),(640,480),fps=10,
            pix_fmt_in='bgr24',pix_fmt_out='yuv420p',codec='libx264',quality=None,
            ffmpeg_log_level='error',output_params=['-threads','1','-filter_threads','1',
                '-preset','veryfast','-crf','16','-movflags','+faststart'])
        writer.send(None)
        try:
            for i in range(len(renderer.s.t)):
                _,img=renderer.frame(i,photo,True,S=2)
                writer.send(img)
        finally:
            writer.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--render',action='store_true')
    args=ap.parse_args()
    start=time.monotonic()
    args.output.mkdir(exist_ok=True,parents=True)
    s=Scene(args.input).run()
    print(f'{len(s.pos)} frames, {len(s.radius)} grains; physics {time.monotonic()-start:.2f}s',flush=True)
    np.savez(args.output/'scale.npz',grams=s.grams)
    renderer=Renderer(s)
    np.savez_compressed(args.output/'masks.npz',peas=renderer.masks())
    print(f'Final tray: {s.grams[-1]:.1f} g; masks written at {time.monotonic()-start:.2f}s',flush=True)
    if args.render:
        videos(renderer,args.output)
        print(f'Videos written at {time.monotonic()-start:.2f}s',flush=True)

if __name__=='__main__':
    main()
