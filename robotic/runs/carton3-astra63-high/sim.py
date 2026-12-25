"""Simulate a cardboard carton in contact with a driven arm and hand."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import argparse
import ctypes
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from drive import Robot, chain
from scene import HALF, fit_box
import render

cv2.setNumThreads(1)
BASE = Path(__file__).resolve().parent
SUBSTEPS = 110


def simulate(start, robot, p):
    """Integrate once and return world positions and local-to-world rotations."""
    lib = ctypes.CDLL(str(BASE / 'dynamics.so'))
    lib.run.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 7
    lib.run.restype = None
    # Body layout in dynamics.cpp stores the three basis vectors consecutively.
    initial = np.r_[start[0], start[1].T.ravel()]
    geom = np.r_[HALF, p['table'], p['iner']]
    # k/m, c/m, mu, shear k/m, shear c/m, twisting and rolling radii.
    materials = np.array([
        [76000., 175., p['tf'], 34000., 100., 0., 0.],
        [p['handk'], p['handd'], p['fric'], p['handk'] * p['kt'],
         p['handd'] * p['damp'], p['twist'], p['roll']],
    ])
    frames, count = robot.loc.shape[:2]
    output = np.empty((frames, 12))
    assert count <= 128
    lib.run(frames, SUBSTEPS, count, initial.ctypes.data, geom.ctypes.data,
            materials.ctypes.data, robot.shape.ctypes.data, robot.traj.ctypes.data,
            output.ctypes.data, None)
    return output[:, :3], output[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)


def compressed_links(robot, p, j, box):
    """Skin the hand mesh using normal compression of the pad springs."""
    parts = chain(robot.f[j], p)
    (_, c, d, tips, *_), (_, u, thumb, *_) = parts
    pos, R = box
    # Signed distances from the unloaded spring targets to the carton.
    pts = (robot.loc[j] - pos) @ R
    delta = pts - np.clip(pts, -HALF, HALF)
    depth = np.linalg.norm(delta, axis=-1)
    normal = delta / np.maximum(depth[:, None], 1e-9)
    inside = depth < 1e-9
    if np.any(inside):
        gaps = abs(pts[inside]) - HALF
        depth[inside] = gaps.max(1)
        normal[inside] = np.eye(3)[gaps.argmax(1)] * np.sign(pts[inside])
    # Distribute the deflection onto nearby joints in the visual finger
    # chains. The indices follow the order of the spheres in drive.pads.
    shift = np.maximum(robot.shape[:, 0] - depth, 0)[:, None] * normal @ R.T @ robot.R[j]
    tips += shift[1:4] * .9
    thumb += shift[0] * .92
    d += .6 * shift[11:14] + .34 * shift[5:8]
    c += .55 * shift[14:17] + .2 * shift[8:11]
    u += .45 * shift[17] + .45 * shift[4]
    return parts


def open_video(path):
    import imageio_ffmpeg
    writer = imageio_ffmpeg.write_frames(
        str(path), (640, 480), fps=10, pix_fmt_in='bgr24', codec='libx264',
        quality=None, input_params=['-threads', '1', '-filter_threads', '1'],
        output_params=['-threads', '1', '-crf', '16', '-preset', 'fast'],
    )
    writer.send(None)
    return writer


def main(src, dest, video):
    dest.mkdir(parents=True, exist_ok=True)
    p = json.loads((BASE / 'fit.json').read_text())
    mask = cv2.imread(str(src / 'mask_box.png'), 0)
    first = cv2.imread(str(src / 'first.png'))
    start = fit_box(mask, p['table'], first)
    with np.load(src / 'robot.npz') as data:
        robot = Robot(data, p)
    xyz, rotations = simulate(start, robot, p)

    masks = np.empty((len(xyz), 480, 640), bool)
    with ExitStack() as stack:
        views = []
        if video:
            for name, cam, bg in [
                ('camera', render.CAM, render.base_image(first, mask)),
                ('novel', render.NOVEL, render.novel_bg(p['table'])),
            ]:
                writer = open_video(dest / (name + '.mp4'))
                stack.callback(writer.close)
                views.append((cam, bg, writer))

        for j, box in enumerate(zip(xyz, rotations)):
            hand = robot.H[j], robot.R[j]
            links = compressed_links(robot, p, j, box)
            mesh = render.assemble(robot.q[j], hand, links, box, p)
            masks[j] = render.raster(mesh)[0]
            for cam, bg, writer in views:
                writer.send(render.raster(mesh, cam, bg, 2)[1])
    np.savez_compressed(dest / 'masks.npz', box=masks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    main(args.src, args.dest, args.render)
