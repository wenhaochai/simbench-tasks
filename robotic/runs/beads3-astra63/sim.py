"""Simulate beads swept by two brushes. Usage: python sim.py IN OUT [--render]."""
import argparse
import ctypes as ct
import os
from pathlib import Path

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'

import cv2
import numpy as np
from scene import Motion, CAM, FLOOR
from models import Robot
from render import occluders, render

cv2.setNumThreads(1)

STEP = 54  # substeps per 100 ms
# Packing distance and contact diameter (mm), sensor blur (px), coverage threshold
MATERIAL = (6.25, 6.158, 1.43, .376)

FORCES = (
    67000., 71., 133., 1.24,     # grain stiffness, damping, shear damping, friction
    .116, 2.45, 1.18,            # dry floor friction, viscous drag, stiction ratio
    130000., 181., 330., 1., 25.,  # brush stiffness, damping, shear, friction, load depth
    7., 0., 1., 9.4, 0., 1.,     # brush radii, height offsets and stiffness multipliers
)
# Effective span, bristle bending, cross offset, change in pitch,
# length offset, axial shift, yaw and lateral bending of each pressure strip
BLADE = (
    (100.7, .74, -2.94, .107, -14.9, -1.9, -.016, -.217),
    (95., .44, 1.1, .143, -11.8, -1., .090, 0.),
)


def init_layer(firstmask, mat=MATERIAL):
    """Fit a deterministic, slightly disordered close packing to the first image."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(firstmask.astype('uint8'))
    # Ignore small specular red reflections on the metal band of a brush.
    areas = stats[:, cv2.CC_STAT_AREA].copy()
    areas[0] = 0
    mask = (areas[labels] >= max(1, min(42, areas.max()))).astype('f')
    gap, diam = mat[:2]
    surface = FLOOR + diam * .65

    k = int(640 / gap)
    i, j = np.mgrid[-k:k, -k:k]
    xy = np.stack([j + .5 * (i % 2), i * np.sqrt(.75)], axis=-1).reshape(-1, 2) * gap
    c, s = np.cos(.21245), np.sin(.21245)
    xy = xy @ np.array([[c, s], [-s, c]]) + [-5, 320]
    rng = np.random.default_rng(952)
    xy += rng.normal(size=xy.shape) * gap * .059

    uv = CAM.project(np.column_stack([xy, np.full(len(xy), surface)]))
    coverage = cv2.remap(cv2.GaussianBlur(mask, (5, 5), .73),
                         uv.astype('f').reshape(2*k, 2*k, 2), None, cv2.INTER_LINEAR)
    xy = xy[coverage.ravel() > .5]
    radii = diam * .5 * (1 + rng.uniform(-.048, .048, len(xy)))
    return np.column_stack((xy, radii))


def run(motion, start, forces=FORCES, blade=BLADE, steps=STEP):
    """Pass the two moving colliders to the single-threaded DEM solver."""
    lib = ct.CDLL(str(Path(__file__).resolve().with_name('grains.so')))
    dynamics = lib.dynamics
    dynamics.restype = None
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    dynamics.argtypes = [ct.c_int] * 3 + [array] * 5

    pose = np.stack([arm.blade(blade[a]) for a, arm in enumerate(motion.arms)], axis=1)
    for a, arm in enumerate(motion.arms):
        arm.loaded_edge = pose[:, a], forces[12 + 3*a]
    history = np.empty((motion.n, len(start), 2), float)
    if len(start):
        dynamics(len(start), motion.n, steps, motion.times, np.ascontiguousarray(start),
                 np.ascontiguousarray(pose), np.array(forces, float), history)
    return history


def silhouettes(history, start, occ, mat=MATERIAL):
    """Splat the projected particle footprints into the camera and test visibility."""
    gap, diam, sigma, threshold = mat
    result = np.empty((len(history), 224, 224), bool)
    p = np.empty((len(start), 3), float)
    p[:, 2] = FLOOR + diam * .65
    # For a horizontal differential patch the perspective area factor is
    # fx * fy * height_above_patch / depth**3.
    area = gap**2 * np.sqrt(.75) * (start[:, 2] * 2 / diam)**2
    numerator = area * (CAM.f.prod() * (CAM.loc[2] - p[:, 2]))
    buffer = np.zeros((224, 224), np.float32)
    neighbours = np.array([[0], [1], [224], [225]])
    for k, positions in enumerate(history):
        p[:, :2] = positions
        uv, depth = CAM.project(p, True)
        pixel_area = numerator / np.maximum(100, depth)**3
        cell = np.floor(uv).astype(int)
        dx, dy = (uv - cell).T
        x, y = cell.T
        valid = (x >= 0) & (x < 223) & (y >= 0) & (y < 223)
        idx = (x + 224*y)[valid]
        val = np.stack([(1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy]) * pixel_area
        buffer.fill(0.)
        np.add.at(buffer.ravel(), (idx + neighbours).ravel(), val[:, valid].ravel())
        density = cv2.GaussianBlur(buffer, (0, 0), sigma)
        result[k] = (density > threshold) & ~occ[k]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    mask = cv2.imread(str(args.input / 'mask_beads.png'), cv2.IMREAD_GRAYSCALE) > 0
    with np.load(args.input / 'robot.npz') as data:
        motion = Motion(data)
    start = init_layer(mask)
    history = run(motion, start)
    robot = Robot(motion)
    masks = silhouettes(history, start, occluders(robot, motion.n))
    np.savez_compressed(args.output / 'masks.npz', beads=masks)
    if args.render:
        first = cv2.imread(str(args.input / 'first.png'))
        render(args.output, first, mask, robot, start, history)


if __name__ == '__main__':
    main()
