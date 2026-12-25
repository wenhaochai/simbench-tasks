"""Usage: python sim.py IN OUT [--render]."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import argparse
from pathlib import Path
import numpy as np
import cv2
from scene import cam, fit
from dynamics import commands, run
from models import Objects, kitchen, GRIP
from raster import Buffer

cv2.setNumThreads(1)

# One calibration of the parallel jaws, contact materials and bowl wall.
PARAM = dict(
    fx=.061, fy=.302, fz=-.427, yaw=-.098, gap=.094, depth=.176, rad=.050,
    table=.096, tmu=.062, sink_mu=.324, roll=.080, thick=.043,
    kz=3850., imp=895.
)


def masks(x, traj, objects):
    render = Buffer(cam, 3)
    static, _ = render.render(kitchen(), False)
    for state, q in zip(x, traj):
        z, label = render.render(objects.dynamic(state,q), False)
        # Reciprocal depth, higher is closer.
        visible = (label > 0) & (label <= GRIP) & (z > static)
        coverage = cv2.resize(visible.astype(np.float32), (224,224), interpolation=cv2.INTER_AREA)
        yield coverage > .32


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    src, out = args.source, args.out
    out.mkdir(parents=True, exist_ok=True)
    mask = cv2.imread(str(src/'mask_pot.png'), cv2.IMREAD_GRAYSCALE) > 127
    with np.load(src/'robot.npz') as data:
        t, state = data['t'], data['state']
    x = commands(t, state)
    traj = run(t, state, *fit(mask), **PARAM)
    objects = Objects(PARAM)
    pot = np.array(list(masks(x, traj, objects)))
    np.savez_compressed(out/'masks.npz', pot=pot)
    if args.render:
        from video import render_both
        render_both(out, cv2.imread(str(src/'first.png')), mask, x, traj, objects)


if __name__ == '__main__':
    main()
