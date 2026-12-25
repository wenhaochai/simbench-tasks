"""Tabletop cord simulation. python sim.py IN OUT [--render]"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
import sys
import json
import argparse
from pathlib import Path
import cv2
cv2.setNumThreads(1)
import numpy as np
from scene import Camera, initial
from dynamics import simulate, defaults
from film import novel, backdrop, shot, robot, build_mesh, render

def encode(path):
    import imageio_ffmpeg as ff
    stream = ff.write_frames(str(path), (640, 480), fps=10, codec='libx264', pix_fmt_in='bgr24', quality=8, output_params=['-threads', '1', '-preset', 'fast'])
    stream.send(None)
    return stream

def main(src, out, video):
    out.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(src/'first.png'))
    mask = cv2.imread(str(src/'mask_rope.png'), 0) > 0
    data = dict(np.load(src/'robot.npz'))
    settings = json.loads(Path(__file__).with_name('constants.json').read_text())
    params = {**defaults, **settings}
    pos, coord = initial(img, mask)
    X, s, f, q = simulate(data, pos, coord, subframes=True, **settings)
    cam = Camera()
    masks = np.empty((len(data["t"]), 480, 640), bool)
    if video:
        views = [cam, novel()]
        arm = robot(q[0], f[0], params, True)
        backgrounds = [backdrop(view, img, mask, arm, k) for k, view in enumerate(views)]
        streams = [encode(out/(name+'.mp4')) for name in ('camera', 'novel')]
        rng = np.random.default_rng(73)
    steps = settings['steps']
    for j in range(len(masks)):
        k = j*steps
        mesh = build_mesh(q[k], f[k], params, X[k], s[k], True)
        camera_frame = render(mesh, cam, 2)
        coverage = cv2.resize((camera_frame[:, :, 3] == 1).astype(np.float32), (640, 480), interpolation=cv2.INTER_AREA)
        masks[j] = coverage >= .5
        if video:
            # Sample the recorded camera's exposure over the same physical run.
            # Keep a short shutter in the overhead view to inspect fast motion.
            frames = [camera_frame]
            w = round(steps*.14)
            left = max(0, k-w)
            right = min(len(X)-1, k+w)
            speed = max(np.linalg.norm(X[left]-X[right], axis=1).max(), np.linalg.norm(f[left, :, 0]-f[right, :, 0], axis=1).max())
            if speed > 1.8:
                count = min(4, int(1+speed/3))
                for r in np.linspace(-w, w, 2*count+1).round().astype(int):
                    u = k+r
                    if r and 0 <= u < len(X):
                        sample = build_mesh(q[u], f[u], params, X[u], s[u], True)
                        frames.append(render(sample, cam, 1))
            noise = rng.standard_normal((480, 640, 1), dtype=np.float32)*2.4
            streams[0].send(shot(frames, cam, backgrounds[0], X[k], f[k], noise))
            streams[1].send(shot([render(mesh, views[1], 2)], views[1], backgrounds[1], X[k], f[k], noise*.36))
    if video:
        for stream in streams:
            stream.close()
    np.savez_compressed(out/'masks.npz', rope=masks)

if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('src', type=Path)
    args.add_argument('out', type=Path)
    args.add_argument('--render', action='store_true')
    opt = args.parse_args()
    main(opt.src, opt.out, opt.render)
