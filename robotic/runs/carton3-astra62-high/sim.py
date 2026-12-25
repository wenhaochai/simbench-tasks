import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

# The two video writers inherit the simulator's CPU allocation.
if hasattr(os,'sched_getaffinity'):
    allowed = os.sched_getaffinity(0)
    if len(allowed)>1:
        os.sched_setaffinity(0,{min(allowed)})

import argparse
from pathlib import Path
import subprocess
import tempfile
import zipfile

import cv2
import numpy as np

from drawing import SceneRenderer, fit_initial_robot_pose
from dynamics import CONFIG, simulate


def writer(path):
    import imageio_ffmpeg
    return subprocess.Popen([
        imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel','error','-y',
        '-threads','1','-filter_threads','1','-f','rawvideo','-pix_fmt','bgr24','-s','640x480','-r','10','-i','-',
        '-an','-c:v','libx264','-threads','1','-preset','veryfast',
        '-crf','18','-pix_fmt','yuv420p',str(path)
    ],stdin=subprocess.PIPE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--render',action='store_true')
    arg = parser.parse_args()
    arg.output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    first = cv2.imread(str(arg.input/'first.png'))
    mask = cv2.imread(str(arg.input/'mask_box.png'),cv2.IMREAD_GRAYSCALE)>0
    with np.load(arg.input/'robot.npz') as archive:
        robot = dict(archive)
    fit_initial_robot_pose(robot,first)
    state,exposure = simulate(robot,mask,CONFIG,first,exposure=True)
    renderer = SceneRenderer(first,mask,robot,state,CONFIG['table'],arg.render,exposure)
    frames = len(robot['t'])
    # Stream a standard NumPy array into the archive. Video length does not
    # determine how many full-resolution masks have to fit in memory.
    with tempfile.TemporaryDirectory(dir=arg.output) as temporary:
        temporary = Path(temporary)
        pipes = []
        try:
            if arg.render:
                for view in ('camera','novel'):
                    pipes.append(writer(temporary/f'{view}.mp4'))
            with zipfile.ZipFile(temporary/'masks.npz','w',zipfile.ZIP_DEFLATED,compresslevel=4) as archive:
                with archive.open('box.npy','w',force_zip64=True) as output:
                    np.lib.format.write_array_header_1_0(output,{'descr':'|b1','fortran_order':False,
                                                               'shape':(frames,*mask.shape)})
                    for t in range(frames):
                        image,visible = renderer.frame(t)
                        output.write(np.ascontiguousarray(visible).data)
                        if pipes:
                            novel,_ = renderer.frame(t,True)
                            pipes[0].stdin.write(image.tobytes())
                            pipes[1].stdin.write(novel.tobytes())
        finally:
            for pipe in pipes:
                try:
                    pipe.stdin.close()
                except BrokenPipeError:
                    pass
            status = [pipe.wait() for pipe in pipes]
        if any(status):
            raise RuntimeError('Video encoding failed')
        for path in temporary.iterdir():
            path.replace(arg.output/path.name)

if __name__=='__main__':
    main()
