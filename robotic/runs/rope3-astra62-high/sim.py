"""Reconstruct the starting scene, simulate it once and project its visible rope."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
import subprocess
import zipfile

import cv2
import imageio_ffmpeg
import numpy as np

from cord import fiber_spread, initial
from engine import FIT, runmj
from models import arm
from rendering import (NOVEL, camera_frame, clean_background, fast_rope,
                       ground_shadow, novel_background, first_view_albedo)
from scene import CAM, robot


class Video:
    def __init__(self, path):
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-y',
               '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', '640x480',
               '-framerate', '10', '-i', 'pipe:0', '-an', '-c:v', 'libx264',
               '-preset', 'fast', '-crf', '18', '-threads', '1', '-pix_fmt', 'yuv420p', str(path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def __enter__(self):
        return self

    def write(self, image):
        self.proc.stdin.write(image.tobytes())

    def __exit__(self, exc_type, value, trace):
        self.proc.stdin.close()
        if self.proc.wait() and exc_type is None:
            raise RuntimeError('Video encoding failed')


def simulate(input_dir, output_dir, render):
    cv2.setNumThreads(1)
    image = cv2.imread(str(input_dir/'first.png'))
    mask = cv2.imread(str(input_dir/'mask_rope.png'),cv2.IMREAD_GRAYSCALE)>0
    with np.load(input_dir/'robot.npz') as data:
        times = data['t']
        positions, axes, links, lateral = robot(data)
    positions += FIT['base_offset']
    links += FIT['base_offset']
    start = initial(image,mask)
    states, nut_axes, braid_axes = runmj(times,positions,axes,start)
    radii, nut_radius = start[1], start[-1]

    spread = fiber_spread(image,mask,start[0],radii,start[2])
    hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    cotton = mask & (hsv[:,:,0]>17) & (hsv[:,:,0]<42) & (hsv[:,:,1]>22) & (hsv[:,:,2]>87)
    color = np.percentile(image[cotton],75,axis=0)*1.14 if cotton.any() else None
    if render:
        original_arm = arm(positions[0],axes[0],links[0],lateral[0])
        albedo = first_view_albedo(original_arm,image,mask)

    @lru_cache(maxsize=3)
    def geometry(k):
        moving = arm(positions[k],axes[k],links[k],lateral[k])
        if render:
            v,t,c = moving
            moving = v,t,np.clip(c+albedo,0,255)
        rope = fast_rope(states[k],radii,nut_radius,nut_axes[k],braid_axes[k],color,spread)
        return (moving,*rope)

    output_dir.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        # Stream a standard bool NPY into its NPZ member. Peak mask memory
        # is independent of the duration of the recording.
        archive = stack.enter_context(zipfile.ZipFile(output_dir/'masks.npz','w',zipfile.ZIP_DEFLATED))
        masks = stack.enter_context(archive.open('rope.npy','w',force_zip64=True))
        np.lib.format.write_array_header_1_0(masks,dict(descr='|b1',fortran_order=False,shape=(len(times),480,640)))
        if render:
            recorded = stack.enter_context(Video(output_dir/'camera.mp4'))
            alternate = stack.enter_context(Video(output_dir/'novel.mp4'))
            background, material = clean_background(image,mask,positions[0],axes[0],links[0],lateral[0])
            novel_background_image = novel_background(background,material)
        for k,x in enumerate(states):
            current = geometry(k)
            back = ground_shadow(CAM,x,radii,background,links[k],positions[k],axes[k]) if render else None
            visible,camera = camera_frame(CAM,current[0],current[1:],background=back)
            masks.write((visible if k else mask).tobytes())
            if render:
                novel_back = ground_shadow(NOVEL,x,radii,novel_background_image,links[k],positions[k],axes[k])
                _,novel = camera_frame(NOVEL,current[0],current[1:],True,novel_back)
                # Integrate a short optical exposure in each RGB view. Vertex
                # positions at the shutter edges interpolate the same rollout.
                # The instance mask is sampled at the frame timestamp.
                camera_sum = camera.astype('float32')*.5
                novel_sum = novel.astype('float32')*.5
                for j in (max(0,k-1),min(k+1,len(times)-1)):
                    neighbor = geometry(j)
                    shift = max(np.max(np.abs(m[0][::20]-n[0][::20])) for m,n in zip(current,neighbor))
                    cam_sample,nov_sample = camera,novel
                    if j!=k and shift>.004:
                        phase = min(.12,.0072/abs(times[j]-times[k]))
                        edge = [(v+phase*(other[0]-v),faces,colors)
                                for (v,faces,colors),other in zip(current,neighbor)]
                        _,cam_sample = camera_frame(CAM,edge[0],edge[1:],background=back)
                        _,nov_sample = camera_frame(NOVEL,edge[0],edge[1:],True,novel_back)
                    camera_sum += .25*cam_sample
                    novel_sum += .25*nov_sample
                recorded.write(camera_sum.astype('uint8') if k else image)
                alternate.write(novel_sum.astype('uint8'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--render',action='store_true')
    args = parser.parse_args()
    simulate(args.input,args.output,args.render)
