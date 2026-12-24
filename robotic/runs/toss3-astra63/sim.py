"""SO-100 workbench simulator. Usage: python sim.py IN OUT [--render]"""
import argparse
import os
from pathlib import Path

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import cv2
import numpy as np
from scene import blocks, CAM
from dynamics import simulate, STEPS
from visual import Scene, novel, W, H


def movie(scene, camera, filename):
    import imageio_ffmpeg
    writer = imageio_ffmpeg.write_frames(str(filename), (W,H), pix_fmt_in='bgr24',
                 pix_fmt_out='yuv420p', fps=30, codec='libx264', quality=None,
                 input_params=['-threads','1'], output_params=['-threads','1','-crf','15','-preset','fast'])
    writer.send(None)
    try:
        for i in range(len(scene.frames)):
            writer.send(scene.picture(i,camera))
    finally:
        writer.close()


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('source',type=Path)
    args.add_argument('output',type=Path)
    args.add_argument('--render', action='store_true')
    opt = args.parse_args()
    cv2.setNumThreads(1)
    opt.output.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(opt.source/'first.png'))
    mask = cv2.imread(str(opt.source/'mask_cube.png'),cv2.IMREAD_GRAYSCALE)
    with np.load(opt.source/'robot.npz') as file:
        record = {key:file[key] for key in ('t','joints','gripper')}
    start, sizes = blocks(image,mask)
    state, joints = simulate(record,start,sizes,retain_substeps=opt.render)
    scene = Scene(state,sizes,joints,stride=STEPS if opt.render else 1)
    np.savez_compressed(opt.output/'masks.npz', cube=scene.masks())
    if opt.render:
        movie(scene,CAM,opt.output/'camera.mp4')
        movie(scene,novel,opt.output/'novel.mp4')


if __name__=='__main__':
    main()
