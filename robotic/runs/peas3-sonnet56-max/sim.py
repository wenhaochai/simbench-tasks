"""python sim.py IN OUT [--render]

Simulates the dried peas of the scene from the first frame and the recorded arm
motion. The arm and scoop follow robot.npz; the peas move only through contact,
friction and gravity computed by the particle model in dem.cpp.
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

import physics
import render
import scene

cv2.setNumThreads(1)

# pea surface in the box at the start (m, arm frame), calibrated on the scale readings
BED = dict(z0=0.055, su=0.012, sv=0.004)
# run-time budget for the time loop (s); the limit without --render is 180 s
BUDGET = 115.0


def tray_start(mask_peas, region):
    """(footprint, grams) of peas already in the tray in the first frame, or None."""
    m = (mask_peas > 0) & region
    m[:, :200] = False
    area = int(m.sum())
    if area < 300:
        return None
    soft = cv2.GaussianBlur(cv2.dilate(m.astype(np.float32), np.ones((3, 3))), (7, 7), 0)
    level = scene.TRAY['floor'] + 0.012  # typical height of the pile's surface

    def footprint(x, y):
        uv = scene.project(np.column_stack([x, y, np.full(len(x), level)]))
        u = np.clip(np.round(uv[:, 0]).astype(int), 0, 639)
        v = np.clip(np.round(uv[:, 1]).astype(int), 0, 479)
        return np.where(soft[v, u] > 0.5, scene.TRAY['floor'] + 0.045, -1.0)

    return footprint, 0.022 * area  # about 22 g per 1000 px of visible pile


def pea_mass(rad):
    return scene.PEA['density'] * 4.0 / 3.0 * np.pi * rad ** 3 * 1000.0


def tray_grams(pos, rad):
    """Mass of the simulated peas resting in the tray."""
    t = scene.TRAY
    inside = (np.abs(pos[..., 0] - t['cx']) < t['lx'] / 2) & (np.abs(pos[..., 1] - t['cy']) < t['ly'] / 2)
    low = pos[..., 2] < t['rim'] + 0.024
    return ((inside & low) * pea_mass(rad)).sum(-1)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    do_render = '--render' in sys.argv
    src, out = args[0], args[1]
    os.makedirs(out, exist_ok=True)
    start = time.monotonic()

    first = cv2.imread(os.path.join(src, 'first.png'))
    mask_peas = cv2.imread(os.path.join(src, 'mask_peas.png'), cv2.IMREAD_GRAYSCALE)
    region = cv2.imread(os.path.join(src, 'region.png'), cv2.IMREAD_GRAYSCALE) > 0
    rob = np.load(os.path.join(src, 'robot.npz'))
    t, J, grip = rob['t'], rob['joints'], rob['gripper']

    pos, rad = physics.simulate(t, J, BED, tray_fill=tray_start(mask_peas, region),
                                budget=BUDGET - (time.monotonic() - start))
    print(f'simulated {len(t)} frames with {len(rad)} peas in {time.monotonic() - start:.0f} s', flush=True)

    masker = render.Masker(region, scene.PEA['radius'])
    peas = np.zeros((len(t), scene.HEIGHT, scene.WIDTH), bool)
    for i in range(len(t)):
        peas[i] = masker(pos[i], J[i], grip[i])
    np.savez_compressed(os.path.join(out, 'masks.npz'), peas=peas)
    np.savez(os.path.join(out, 'scale.npz'), grams=np.asarray(tray_grams(pos, rad), float))
    print(f'masks and scale written after {time.monotonic() - start:.0f} s', flush=True)

    if do_render:
        render.write_videos(out, first, mask_peas, t, J, grip, pos, scene.PEA['radius'])
        print(f'videos written after {time.monotonic() - start:.0f} s', flush=True)


if __name__ == '__main__':
    main()
