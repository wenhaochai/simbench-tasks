"""Simulate the pea-scooping scene and write masks, mass, and optional video."""
import os

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np

from graphics import Renderer
from scene import Scene


class Movie:
    def __init__(self, path):
        import imageio_ffmpeg
        self.process = subprocess.Popen([
            imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '640x480', '-r', '10',
            '-i', '-', '-an', '-c:v', 'libx264', '-threads', '1', '-preset',
            'veryfast', '-crf', '19', '-pix_fmt', 'yuv420p', str(path),
        ], stdin=subprocess.PIPE)

    def frame(self, image):
        self.process.stdin.write(image.tobytes())

    def close(self):
        try:
            self.process.stdin.close()
        finally:
            status = self.process.wait()
        if status:
            raise RuntimeError(f'Video encoder exited with status {status}')


def outputs(scene, positions, out, render):
    out.mkdir(exist_ok=True, parents=True)
    camera = Renderer(scene, novel=False, detailed=render)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    with TemporaryDirectory(dir=out) as temporary:
        stage = Path(temporary)
        np.savez(stage / 'scale.npz', grams=scene.grams(positions))
        with ExitStack() as writers:
            archive = writers.enter_context(ZipFile(stage / 'masks.npz', 'w', ZIP_DEFLATED))
            masks = writers.enter_context(archive.open('peas.npy', 'w', force_zip64=True))
            np.lib.format.write_array_header_1_0(masks, {
                'descr': np.dtype(bool).str,
                'fortran_order': False,
                'shape': (len(positions), 480, 640),
            })
            if render:
                novel = Renderer(scene, novel=True, detailed=True)
                camera_movie = Movie(stage / 'camera.mp4')
                writers.callback(camera_movie.close)
                novel_movie = Movie(stage / 'novel.mp4')
                writers.callback(novel_movie.close)
            for frame, grains in enumerate(positions):
                image, visible = camera.frame(frame, grains)
                silhouette = cv2.morphologyEx(visible, cv2.MORPH_CLOSE, kernel)
                masks.write((scene.region & silhouette.astype(bool)).tobytes())
                if render:
                    camera_movie.frame(scene.first if frame == 0 else image)
                    novel_movie.frame(novel.frame(frame, grains)[0])
        for path in stage.iterdir():
            path.replace(out / path.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    scene = Scene(args.input)
    outputs(scene, scene.run(), args.output, args.render)
