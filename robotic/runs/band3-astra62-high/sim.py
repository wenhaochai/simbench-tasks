import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import argparse
import zipfile
from contextlib import contextmanager
from pathlib import Path

import cv2 as cv
import numpy as np

from geometry import CAM, initial_band, transforms
from occlusion import complete_band
from lighting import Shadows
from mesh import triangles
from physics import jaw_motion, run
from robot_contacts import arm_colliders
from render import NOVEL, arm, arm_meshes, fixture, plates
from surface import RibbonSurface


def video_writer(path):
    stream = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*'mp4v'), 10.0, (640, 480))
    if not stream.isOpened():
        raise OSError(f'Could not open {path} for writing')
    return stream


@contextmanager
def mask_stream(path, shape):
    # Store the boolean NPY array one frame at a time in its compressed archive.
    temporary = path.with_suffix('.npz.partial')
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            with archive.open('band.npy', 'w', force_zip64=True) as member:
                header = dict(descr=np.dtype(bool).str, fortran_order=False, shape=shape)
                np.lib.format.write_array_header_1_0(member, header)
                yield member
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def short_exposure(current, neighbors, frame, times):
    robot, _, _, band, _, _ = current
    samples = []
    for packet, index in neighbors:
        if index == frame:
            continue
        dr, db = packet[0] - robot, packet[3] - band
        if max(np.abs(dr).max(), np.abs(db).max()) < .004:
            continue
        fraction = min(.45, .0065 / max(.001, abs(times[index] - times[frame])))
        samples.append((robot + fraction*dr, band + fraction*db))
    return samples


def camera_frame(camera, scene, current, exposure, index, render):
    background_z, background_ids, background = scene
    robot, rf, rc, band, bf, bc = current

    def draw(rv, bv):
        z = background_z.copy()
        ids = background_ids.copy()
        image = background.copy() if render else None
        triangles(camera, z, ids, image, 3, bv, bf, bc)
        triangles(camera, z, ids, image, 1, rv, rf, rc[index])
        return z, ids, image

    depth, ids, image = draw(robot, band)
    central_weight = 1 - .24*len(exposure)
    visible = ids == 3 if index == 0 else None
    if exposure and render:
        averaged = image.astype(np.float32)*central_weight
    for rv, bv in exposure:
        _, _, sample = draw(rv, bv)
        if render:
            averaged += .24*sample
    if exposure and render:
        image = averaged.astype(np.uint8)
    # Segmentation uses the depth-tested surface at the centre of the exposure.
    return depth, ids, image, visible


def simulate(input_dir, output_dir, render=False):
    cv.setNumThreads(1)
    output_dir.mkdir(parents=True, exist_ok=True)
    first = cv.imread(str(input_dir / 'first.png'))
    mask = cv.imread(str(input_dir / 'mask_band.png'), cv.IMREAD_GRAYSCALE) > 0
    with np.load(input_dir / 'robot.npz') as data:
        times = data['t']
        pose = transforms(data)

    initial = initial_band(complete_band(mask, first))
    jaws, sizes = jaw_motion(*pose[:3])
    jaws, sizes = arm_colliders(pose, jaws, sizes)
    states = run(times, initial, jaws, sizes)
    surface = RibbonSurface(initial, mask, first)
    models = arm_meshes()
    plate = first
    if render:
        robot, faces, _ = arm(pose, 0, models, lit=False)
        depth = np.full(mask.shape, 1000., np.float32)
        ids = np.zeros(mask.shape, np.uint8)
        triangles(CAM, depth, ids, None, 1, robot, faces)
        plate = plates(first, mask, ids)[0]
    cameras = (CAM, NOVEL) if render else (CAM,)
    scenes = [fixture(cam, plate, k == 0) for k, cam in enumerate(cameras)]
    writers = []
    try:
        if render:
            shadows = Shadows(cameras)
            for name in ('camera', 'novel'):
                writers.append(video_writer(output_dir / f'{name}.mp4'))
        def packet(frame):
            v, f, colors = arm(pose, frame, models, lit=render, other_eye=NOVEL.eye if render else None)
            return (v, f, colors if render else (None,), *surface.mesh(states[frame]))

        with mask_stream(output_dir / 'masks.npz', (len(times), *mask.shape)) as masks:
            previous = current = packet(0)
            for frame in range(len(times)):
                following = packet(frame + 1) if frame + 1 < len(times) else current
                robot, rf, _, band, bf, _ = current
                neighbors = ((previous, max(0, frame - 1)), (following, min(frame + 1, len(times) - 1)))
                exposure = short_exposure(current, neighbors, frame, times) if render else ()
                if render:
                    shadows.update(robot, rf, band, bf)
                for k, (camera, scene) in enumerate(zip(cameras, scenes)):
                    depth, ids, image, visible = camera_frame(camera, scene, current, exposure, k, render)
                    if k == 0:
                        masks.write((mask if frame == 0 else visible).tobytes())
                    if render:
                        if frame == 0 and k == 0:
                            image = first
                        else:
                            shadows.apply(k, depth, image)
                            moving = ((ids == 1) | (ids == 3)).astype(np.uint8)
                            moving = cv.dilate(moving, np.ones((5, 5), np.uint8)) > 0
                            softened = cv.GaussianBlur(image, (5, 5), .74)
                            image[moving] = softened[moving]
                        writers[k].write(image)
                previous, current = current, following
    finally:
        for writer in writers:
            writer.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Simulate the elastic band and articulated robot.')
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    simulate(args.input, args.output, args.render)
