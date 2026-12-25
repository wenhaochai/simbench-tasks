import os

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
from pathlib import Path

import cv2
import numpy as np

from appliance import Door
from model import ROOT, Arm, Raster, integrate
from robotmesh import RobotMesh
from scene import Camera, localize


def run(source, out, render):
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=True, parents=True)
    first = cv2.imread(str(source / 'first.png'))
    mask = cv2.imread(str(source / 'mask_door.png'), cv2.IMREAD_GRAYSCALE) > 0
    calibration = np.load(ROOT / 'camera.npy')
    camera = Camera(calibration[:7])
    dimensions = calibration[7:]
    pose = localize(camera, dimensions, first, mask)

    with np.load(source / 'robot.npz') as recording:
        arms = [Arm(recording, name) for name in ('left', 'right')]
        states = integrate(arms, recording['t'], dimensions, pose)
    robots = [RobotMesh(arm, name) for arm, name in zip(arms, ('left', 'right'))]
    door = Door(dimensions, pose, camera, first, mask)
    masks = np.empty((len(states), 480, 640), bool)
    movie = None
    if render:
        from environment import Movie
        movie = Movie(camera, first, mask, door, robots, out)

    try:
        for i, (angle, button) in enumerate(states):
            parts = [robot.place(i) for robot in robots]
            raster = Raster(camera)
            door.draw(raster, angle)
            if i == 0:
                rest_projection = raster.ids == 1
            for arm_parts in parts:
                RobotMesh.draw(raster, arm_parts)
            if i == 0:
                # Retain the input outline at the mechanical stop. Complete any
                # initially occluded patch using the registered 3D panel.
                closed_outline = mask | (rest_projection & (raster.ids == 2))
                masks[i] = mask
            elif angle == 0:
                masks[i] = closed_outline & (raster.ids != 2)
            else:
                masks[i] = raster.ids == 1
            if movie is not None:
                movie.frame(i, angle, button, parts)
    finally:
        if movie is not None:
            movie.close()
    np.savez_compressed(out / 'masks.npz', door=masks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Simulate the robot and hinged microwave door.')
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    run(args.source, args.out, args.render)
