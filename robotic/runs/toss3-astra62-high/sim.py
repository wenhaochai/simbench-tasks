"""Simulate and photograph the scene from the first image and robot encoders."""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'


import argparse
from contextlib import ExitStack, contextmanager
import json
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
import zipfile
import cv2
import numpy as np
from scene import CAM, SIZE, FLOOR, fit_cube, obstacle, foreground_material
from dynamics import simulate
from visual import World, raster
from film import background, remap_room, shadows, frame_novel
from photometry import Surface


def at_table(pose, size, height, resize=False):
    """Intersect the measured centre ray with the calibrated support height."""
    if pose is None:
        return None
    result = pose.copy()
    if resize:
        scale = (CAM.center[2]-height)/(CAM.center[2]-FLOOR)
        result[:2] = CAM.center[:2] + scale*(pose[:2]-CAM.center[:2])
        result[3] *= scale
        return result
    pixel = CAM.project(np.r_[pose[:2], FLOOR + size / 2])
    result[:2] = CAM.unproject(pixel, np.array([0, 0, height + size / 2]), np.array([0, 0, 1]))[:2]
    return result


def pose_at(tracks, index):
    return [(centers[index], bases[index]) for centers, bases in tracks]


@contextmanager
def movie(path):
    import imageio_ffmpeg
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-y',
               '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', '640x480',
               '-framerate', '30', '-threads', '1', '-i', 'pipe:0', '-an', '-filter_threads', '1',
               '-c:v', 'libx264', '-threads', '1', '-preset', 'veryfast', '-crf', '14',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            yield process.stdin
        except BaseException:
            process.terminate()
            raise
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError(f'Could not encode {path.name}')


SHUTTER_SAMPLES = 15
EXPOSURE = .80 / 30


def motion_during_exposure(tracks, world, samples=5):
    """Bound the screen displacement of a rigid link during the open shutter."""
    count = len(tracks[0][0]) // samples
    speed = np.zeros(count)
    for (centers, bases), mesh in zip(tracks, world.mesh):
        extent = np.abs(mesh.p).max(axis=0)
        linear = np.linalg.norm(centers[samples-1::samples] - centers[::samples], axis=1)
        angular = np.linalg.norm(bases[samples-1::samples] - bases[::samples], axis=1) @ extent
        scale = CAM.f / np.maximum(CAM.view(centers[samples//2::samples])[:, 2], 120)
        speed = np.maximum(speed, (linear + angular) * scale)
    return speed


def snapshot(world, camera, geometry, poses, surfaces, room):
    vertices, colors, groups = geometry
    if room is not None:
        colors = colors.copy()
        for k, surface in enumerate(surfaces, 6):
            position, basis = poses[k]
            colors[world.ids == k + 1] = surface.colors(world.mesh[k].normal @ basis.T, position, camera)
    region = camera.project(groups[6]) if not world.paint else None
    return raster(camera, vertices, world.faces, world.uv, colors, world.ids, world.atlas, room, region, world.floor_depth(camera))


def simulate_scene(source, out, render):
    cv2.setNumThreads(1)
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frame = cv2.imread(str(source / 'first.png'))
    mask = cv2.imread(str(source / 'mask_cube.png'), cv2.IMREAD_GRAYSCALE) > 0
    with np.load(source / 'robot.npz') as data:
        robot = {key: data[key] for key in data.files}
    material = json.loads(Path(__file__).with_name('material.json').read_text())
    red = at_table(fit_cube(mask, occluders=foreground_material(frame, mask)), SIZE, material['floor'])
    black, black_mask = obstacle(frame, red=mask)
    if black is not None:
        black = at_table(black, black[3], material['floor'], resize=True)

    times = robot['t']
    midpoint = SHUTTER_SAMPLES // 2
    sample_times = (np.arange(SHUTTER_SAMPLES) - midpoint) * (EXPOSURE / SHUTTER_SAMPLES)
    shutter = (times[:, None] + sample_times).ravel()
    links, cube, other = simulate(robot, red, black, material, shutter)
    base = (np.broadcast_to(np.zeros(3), (len(shutter), 3)),
            np.broadcast_to(np.eye(3), (len(shutter), 3, 3)))
    tracks = [*links, base, cube]
    if other is not None:
        tracks.append(other)
    world = World(SIZE, black, render, material['floor'])
    displacement = motion_during_exposure(tracks, world, SHUTTER_SAMPLES)
    surfaces, rooms, writers = [], [None], []
    cameras = [CAM]
    with ExitStack() as resources:
        if render:
            first_poses = pose_at(tracks, 0)
            first_mesh = world.geometry(first_poses)
            labels, _ = snapshot(world, CAM, first_mesh, first_poses, [], None)
            robot_mask = ((labels > 0) & (labels <= 6)) | (labels > len(tracks))
            bg, line = background(frame, mask, black_mask, robot_mask, first_mesh[2], material['floor'])
            novel = frame_novel(tracks, world, SHUTTER_SAMPLES)
            cameras.append(novel)
            rooms = [bg, remap_room(bg, line, novel, material['floor'])]
            surfaces.append(Surface(True, frame, mask, cube[0][0], cube[1][0], SIZE))
            if other is not None:
                surfaces.append(Surface(False, frame, black_mask, other[0][0], other[1][0], black[3]))
            for name in ('camera.mp4', 'novel.mp4'):
                writers.append(resources.enter_context(movie(out / name)))
        reflection_colors = [surface.reflection for surface in surfaces]
        sensors = [np.random.default_rng(304+view) for view in range(len(writers))]
        grain = [np.zeros((60,80,3),np.float32) for _ in writers]

        archive = resources.enter_context(zipfile.ZipFile(out / 'masks.npz', 'w', zipfile.ZIP_DEFLATED, compresslevel=3))
        stream = resources.enter_context(archive.open('cube.npy', 'w', force_zip64=True))
        np.lib.format.write_array_header_1_0(stream, {'descr': '|b1', 'fortran_order': False, 'shape': (len(times), 480, 640)})
        for j, speed in enumerate(displacement):
            center = SHUTTER_SAMPLES * j + midpoint
            poses = pose_at(tracks, center)
            geometry = world.geometry(poses)
            exposures = [(poses, geometry)]
            if speed > 12:
                offsets = (*range(-midpoint,0), *range(1,midpoint+1))
            elif speed > 4.5:
                offsets = (-6,-3,3,6)
            elif speed > 1.5:
                offsets = (-5,5)
            else:
                offsets = ()
            for offset in offsets:
                sample = pose_at(tracks, center + offset)
                exposures.append((sample, world.geometry(sample)))
            for view, (camera, room) in enumerate(zip(cameras, rooms)):
                lit = shadows(room, camera, geometry[2], material['floor'], reflection_colors) if render else None
                coverage = np.zeros((480, 640), np.uint8) if view == 0 else None
                foreground = np.zeros((480,640),np.uint8) if render else None
                total = np.zeros((480, 640, 3), np.uint16) if render else None
                for sample, mesh in exposures:
                    label, color = snapshot(world, camera, mesh, sample, surfaces, lit)
                    if view == 0:
                        coverage += label == 7
                    if render:
                        total += color
                        foreground |= label > 0
                if view == 0:
                    opacity = cv2.GaussianBlur(coverage.astype(np.float32), (7, 7), .98)
                    stream.write((opacity > .27 * len(exposures)).tobytes())
                if render:
                    image = np.uint8(total / len(exposures))
                    # The input photograph already contains the lens point spread.
                    margins = cv2.dilate(foreground,np.ones((7,7),np.uint8))
                    cv2.copyTo(cv2.GaussianBlur(image,(7,7),1.03),margins,image)
                    # Low-amplitude, spatially correlated sensor noise measured on the wall.
                    grain[view] *= .25
                    grain[view] += sensors[view].standard_normal(grain[view].shape,dtype=np.float32)
                    noise = grain[view]*np.array([.58,0.,.52],np.float32) + .93*grain[view][:,:,1:2]
                    image = cv2.add(image,cv2.resize(noise,(640,480)),dtype=cv2.CV_8U)
                    writers[view].write(image)


def run(source, out, render=False):
    if hasattr(os, 'sched_getaffinity'):
        available = os.sched_getaffinity(0)
        if len(available)>1:
            os.sched_setaffinity(0,{min(available)})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as scratch:
        path = Path(scratch)
        simulate_scene(source, path, render)
        for name in (('camera.mp4','novel.mp4','masks.npz') if render else ('masks.npz',)):
            (path / name).replace(out / name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('IN')
    parser.add_argument('OUT')
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    run(args.IN, args.OUT, args.render)
