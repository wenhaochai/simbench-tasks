"""Fixed-view microwave simulation and two-view rendering."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import ctypes as ct
from pathlib import Path

import cv2
import numpy as np
from scene import measure, hands, simulate, links

cv2.setNumThreads(1)
lib = ct.CDLL(str(Path(__file__).resolve().with_name('draw.so')))
lib.draw.restype = None
lib.draw.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 5


def scene_data(folder):
    folder = Path(folder)
    first = cv2.imread(str(folder / 'first.png'))
    initial = cv2.imread(str(folder / 'mask_door.png'), 0)
    with np.load(folder / 'robot.npz') as f:
        robot = dict(f)
    t = robot['t']
    origin, yaw = measure(first, initial)
    arms = hands(robot)
    motion = simulate(t, arms, origin, yaw)
    # Every view uses the same rigid transforms and mechanical states.
    fields = [np.tile(np.r_[origin, yaw], (len(t), 1)), motion[:, [0, 2, 3]]]
    for side, (tip, axes, grip, joints) in enumerate(arms):
        fields.extend([tip, axes.transpose(0, 2, 1).reshape(len(t), 9),
                       grip[:, None], joints[:, 5:7], *links(side, joints)])
    return first, initial, np.ascontiguousarray(np.hstack(fields), np.float32)


def ptr(arr):
    return ct.c_void_p(arr.ctypes.data)


def masks(initial, data):
    output = np.empty((len(data), 480, 640), bool)
    tags = np.empty_like(initial)
    closed = initial > 0
    for j, frame in enumerate(data):
        lib.draw(ptr(frame), 1, None, ptr(tags), None, None, None)
        # At the closed mechanical stop the input gives the exact outline.
        # Still do the depth test for new robot occlusions.
        if frame[4] == 0:
            output[j] = closed & (tags != 2)
        else:
            output[j] = tags == 1
    return output


def finish(pic, depth):
    # Approximate ambient occlusion from pairs of depth samples. Use the
    # opposite sample to account for the slope of flat surfaces.
    p = cv2.resize(pic, (640, 480), interpolation=cv2.INTER_AREA)
    z = cv2.resize(depth, (640, 480), interpolation=cv2.INTER_NEAREST)
    occ = np.zeros_like(z)
    padded = cv2.copyMakeBorder(z, 17, 17, 17, 17, cv2.BORDER_REPLICATE)
    for x,y in [(3,0),(0,3),(5,5),(-5,5),(10,0),(0,10),(13,9),(-9,13)]:
        r = np.hypot(float(x),float(y)).astype(np.float32)
        a = z - padded[17+y:497+y,17+x:657+x]
        b = z - padded[17-y:497-y,17-x:657-x]
        slope = np.maximum(a,b)
        weight = np.clip((3*r+40-slope) / (2*r+25), 0, 1)
        occ += weight*np.clip((a+b-.3*r) / (2*r), 0, 1)
    ambient = 1 - .047 * cv2.GaussianBlur(occ, (7,7), 1.6)
    p = (p * ambient[:, :, None]).astype(np.uint8)
    return cv2.GaussianBlur(p, (5,5), .91)


def frame_pair(first, data, scale=2):
    a, b = [np.empty((scale*480, scale*640, 3), np.uint8) for _ in range(2)]
    d, e = [np.empty(a.shape[:2], np.float32) for _ in range(2)]
    lib.draw(ptr(data), scale, ptr(first), ptr(a), ptr(d), ptr(b), ptr(e))
    return finish(a, d), finish(b, e)


def video(folder, first, data):
    from imageio_ffmpeg import write_frames
    writers = []
    try:
        for name in ['camera', 'novel']:
            writer = write_frames(str(folder / (name+'.mp4')), (640,480),
                                  pix_fmt_in='bgr24', fps=10, codec='libx264',
                                  quality=None, output_params=['-threads','1',
                                  '-crf','16','-preset','veryfast'])
            writer.send(None)
            writers.append(writer)
        for frame in data:
            for writer, image in zip(writers, frame_pair(first, frame)):
                writer.send(image)
    finally:
        for writer in writers:
            writer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    first, initial, data = scene_data(args.input)
    np.savez_compressed(args.output / 'masks.npz', door=masks(initial, data))
    if args.render:
        video(args.output, first, data)


if __name__ == '__main__':
    main()
