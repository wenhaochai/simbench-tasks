"""Box manipulation simulator. Usage: python sim.py IN OUT [--render]."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import argparse
from pathlib import Path
import numpy as np
import cv2
import scene
import dynamics
import geometry
from calibration import FLOOR

cv2.setNumThreads(1)


class Run:
    def __init__(self, folder):
        self.cam = scene.Camera()
        self.first = cv2.imread(str(folder / 'first.png'))
        self.mask = cv2.imread(str(folder / 'mask_box.png'), 0) > 127
        initial = scene.initial_pose(self.mask, self.cam)

        with np.load(folder / 'robot.npz', allow_pickle=False) as log:
            self.h, self.r, fingers, joints = scene.robot_stream(log)
        self.arm, self.axes = scene.arm_fk(joints)
        self.pts, self.ori = scene.hand_fk(fingers)

        # Only the kinematic contact surfaces and initial condition are passed
        # to the solver. Visible silhouettes and video use the resulting poses.
        nodes = scene.nodes(self.h, self.r, self.pts, self.ori)
        self.p, self.R, _, _ = dynamics.simulate(initial, nodes)
        self.model = geometry.Model()

    def pose(self, t):
        return self.model.frame(self.p[t], self.R[t], self.arm[t], self.axes[t],
                                self.h[t], self.r[t], self.pts[t], self.ori[t])

    def output(self, folder, render):
        folder.mkdir(parents=True, exist_ok=True)
        masks = np.empty((len(self.p), 480, 640), bool)
        movies = []
        try:
            if render:
                import video
                other = video.novel_camera()
                a = video.View(self.cam, video.clean_background(self.first, self.mask), FLOOR)
                b = video.View(other, video.set_background(other, FLOOR), FLOOR)
                for view, file in [(a, 'camera.mp4'), (b, 'novel.mp4')]:
                    movies.append((view, video.Movie(folder / file)))
            for t in range(len(self.p)):
                mesh = self.pose(t)
                ids, _, _ = geometry.draw(self.cam, mesh, colors=False)
                masks[t] = ids == geometry.BOX
                for view, movie in movies:
                    hand = self.h[t] + self.pts[t] @ self.r[t].T
                    movie.write(view.render(mesh, self.p[t], self.R[t], hand, self.arm[t]))
        finally:
            for _, movie in movies:
                movie.close()
        np.savez_compressed(folder / 'masks.npz', box=masks)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--render', action='store_true')
    args = ap.parse_args()
    Run(args.input).output(args.output, args.render)
