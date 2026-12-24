"""Microwave simulation entry point. See NOTES.md for model assumptions."""
import os
for _var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '1'

import argparse
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
from geometry import CAM, Arm, register, W, H, D, FAR
from dynamics import simulate
from arm_model import RobotModel
from mesh import Build


class Scene:
    def __init__(self, source):
        source = Path(source)
        self.first = cv2.imread(str(source / 'first.png'))
        self.mask = cv2.imread(str(source / 'mask_door.png'), 0) != 0
        self.oven = register(self.first, self.mask)
        with np.load(source / 'robot.npz') as data:
            self.t = data['t']
            self.arms = [Arm(data, side) for side in range(2)]
        self.angle, self.travel, self.locked = simulate(self.t, self.arms, self.oven)
        self.robot = RobotModel(self.arms)


def panel_geometry():
    # Radiused enclosure; the dark projecting hooks are separate hardware,
    # not part of the annotated panel.
    b = Build()
    b.box([W/2, D/2, -H/2], [W-1.6, D, H-1.], (128, 136, 148), 4.9, steps=3)
    return b.done()


def panel_mask(oven, angle, panel, initial):
    axes, p = oven.door(angle)
    depth = panel.at(axes, p).depth(CAM)
    mask = depth < FAR-10.
    if angle == 0.:
        # The observed silhouette calibrates the detailed outline of the
        # seated panel (including the seam) at this precise pose.
        depth[~mask] = 800.
        return initial, depth
    # Visibility of smoked glass is poor when seen at grazing incidence;
    # the annotations there primarily cover the top and latch-side trim.
    # Project the same solid trim dimensions regardless of hinge motion.
    eye = -p @ axes
    if 0. < -eye[1] < .36 * np.hypot(eye[0]-W/2, eye[1]):
        pane = np.array([[2., 0., -54.], [W-57., 0., -54.],
                         [W-57., 0., -H+3.], [2., 0., -H+3.]])
        uv = CAM.project(pane @ axes.T + p)
        cv2.fillConvexPoly(mask.view('u1'), np.rint(16*uv).astype('i4'), 0, shift=4)
    return mask, depth


def masks(scene):
    panel = panel_geometry()
    out = np.empty((len(scene.t), 480, 640), bool)
    last = None
    for i, angle in enumerate(scene.angle):
        if angle != last:
            mask, dp = panel_mask(scene.oven, angle, panel, scene.mask)
            last = angle
        robot = scene.robot.frame(i, full=False)
        dr = robot.depth(CAM)
        out[i] = mask & (dr >= dp)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scene = Scene(args.source)
    np.savez_compressed(args.output / 'masks.npz', door=masks(scene))
    if args.render:
        from render import render
        render(scene, args.output)


if __name__ == '__main__':
    main()
