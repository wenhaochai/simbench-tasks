import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from pathlib import Path
import subprocess
import imageio_ffmpeg
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from geometry import Camera, CAM
from pot import fit_pot, COUNTER
from dynamics import World
from graphics import draw, pot_mesh, photograph, Mesh
from arm import Arm
from kitchen import restore, Kitchen

def shadow(cam, buf, pot, robot):
    img, depth, ids = buf
    size = len(img)
    scale = size / 224
    shade = np.zeros(depth.shape, np.float32)
    light = np.array([0.48, 0.48, -1])
    for mesh, alpha in ((robot, 0.18), (pot, 0.33)):
        mesh3 = mesh.xyz.reshape(-1, 3)
        height = mesh3[:, 2] - COUNTER
        if height.max() < 0:
            continue
        floor = mesh3 + height[:, None] * light
        poly = cv2.convexHull(np.int32(np.rint((cam.project(floor) + 0.5) * scale - 0.5)))
        layer = np.zeros(depth.shape, np.uint8)
        cv2.fillConvexPoly(layer, poly, 255, cv2.LINE_AA)
        blur = scale * (1.15 + 1.55 * max(0, height.mean()))
        shade += cv2.GaussianBlur(layer, (0, 0), blur) * (alpha / 255.0)
    img[:] = np.uint8(img * (1 - np.minimum(shade, 0.43) * (ids == 3))[:, :, None])

def run(src, out, render):
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=True, parents=True)
    first = cv2.imread(str(src / 'first.png'))
    firstmask = cv2.imread(str(src / 'mask_pot.png'), 0) > 0
    with np.load(src / 'robot.npz') as track:
        t = track['t']
        states = track['state']
    fitted = fit_pot(first, firstmask)
    world = World(fitted, states[0])
    poses = world.run(t, states)
    obj = pot_mesh(fitted)
    photograph(obj, poses[0, :3], firstmask, first)
    robot = Arm(first, poses[0])
    bg = Kitchen(*restore(first, firstmask, poses[0], robot))
    cams = [CAM]
    writers = []
    if render:
        cams.append(Camera.lookat(np.array([1.43, -6.32, 7.48]), [3.26, 2.47, 1.24], 355))
        for name in ['camera', 'novel']:
            writer = subprocess.Popen(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    '-loglevel',
                    'error',
                    '-y',
                    '-filter_threads',
                    '1',
                    '-filter_complex_threads',
                    '1',
                    '-threads',
                    '1',
                    '-f',
                    'rawvideo',
                    '-pixel_format',
                    'bgr24',
                    '-video_size',
                    '224x224',
                    '-framerate',
                    '5',
                    '-i',
                    '-',
                    '-an',
                    '-c:v',
                    'libx264',
                    '-threads',
                    '1',
                    '-preset',
                    'fast',
                    '-crf',
                    '14',
                    '-pix_fmt',
                    'yuv420p',
                    str(out / (name + '.mp4')),
                ],
                stdin=subprocess.PIPE,
            )
            writers.append(writer)
    backgrounds = [bg.background(cam, j == 0, 448) for j, cam in enumerate(cams)]
    masks = []
    for k, q in enumerate(poses):
        pot = obj.at(q[:3], Rotation.from_quat(q[3:7], scalar_first=True).as_matrix())
        arm = robot.meshes(q)
        moving = Mesh.merge(pot, arm)
        for j, (cam, base) in enumerate(zip(cams, backgrounds)):
            frame = tuple((v.copy() for v in base))
            if render:
                shadow(cam, frame, pot, arm)
            draw(cam, moving, frame, first)
            if j == 0:
                coverage = cv2.resize(np.float32(frame[2] == 1), (224, 224), interpolation=cv2.INTER_AREA)
                exposure = cv2.GaussianBlur(coverage, (5, 5), 0.68)
                if k == 0:
                    # Calibrate the boundary of an optically blurred silhouette from the initial observation.
                    area = min(int(firstmask.sum()), exposure.size - 1)
                    cut = np.partition(exposure.ravel(), exposure.size - 1 - area)[exposure.size - 1 - area]
                    threshold = float(np.clip(cut, 0.18, 0.57))
                masks.append(exposure >= threshold)
            if render:
                # Cool fill illumination is stronger over the sink than in the left wooden recess.
                lit = np.clip((q[7] - 0.8) / 3.8, 0, 1)
                arm_px = frame[2] == 2
                frame[0][arm_px] = np.clip(
                    frame[0][arm_px] * [1 + 0.105 * lit, 1 + 0.048 * lit, 1 - 0.006 * lit] + [2 * lit, 1 * lit, 0],
                    0,
                    255,
                )
                pic = cv2.resize(frame[0], (224, 224), interpolation=cv2.INTER_AREA)
                dynamic = cv2.resize(np.uint8((frame[2] == 1) | (frame[2] == 2)), (224, 224), interpolation=cv2.INTER_AREA) > 0
                soft = cv2.GaussianBlur(pic, (3, 3), 0.55)
                pic[dynamic] = soft[dynamic]
                if k == 0 and j == 0:
                    pic = first
                writers[j].stdin.write(pic.tobytes())
    for writer in writers:
        writer.stdin.close()
        if writer.wait():
            raise OSError('MP4 encoder failed')
    masks = np.asarray(masks)
    masks[0] = firstmask
    np.savez_compressed(out / 'masks.npz', pot=masks)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('src', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--render', action='store_true')
    a = parser.parse_args()
    run(a.src, a.out, a.render)
