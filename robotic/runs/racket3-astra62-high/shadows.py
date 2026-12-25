import cv2
import numpy as np
from scene import TABLE, HEAD, RADIUS, unproject
from backdrop import H, W, texcoords

class Shadows:

    def __init__(self, model, cloth, plate, light):
        self.slope = -light[:2]/max(.25,light[2])
        self.model = model
        self.plate = plate
        self.size = (W // 2, H // 2)
        pix = np.float32([[0, 0], [639, 0], [639, 479], [0, 479]])
        src = (texcoords(unproject(pix, TABLE)) * 0.5).astype('f')
        self.to_camera = cv2.getPerspectiveTransform(src, pix)
        phi, lat = np.meshgrid(np.arange(14) * np.pi / 7, np.linspace(-np.pi / 2, np.pi / 2, 7))
        self.samples = np.stack(
            [np.cos(phi) * np.cos(lat), np.sin(phi) * np.cos(lat), np.sin(lat)], axis=-1
        ).reshape(-1, 3)
        self.circle = np.c_[
            np.cos(np.arange(72) * np.pi / 36), np.sin(np.arange(72) * np.pi / 36), np.zeros(72)
        ]
        self.rack = model.body('racket').id
        self.ball = model.body('ball').id
        self.rb = model.geom('sphere').size[0]
        self.arms = [(j, model.geom_size[j].copy()) for j in range(model.ngeom) if model.geom_group[j] == 0 and model.geom_bodyid[j] > self.rack]
        fabric = model.texture('fabric').id
        start = model.tex_adr[fabric]
        ht = model.tex_height[fabric]
        wd = model.tex_width[fabric]
        channels = model.tex_nchannel[fabric]
        self.fabric = model.tex_data[start:start + ht * wd * channels].reshape(ht, wd, channels)
        self.orig = self.fabric.copy()
        self.id = fabric
        # Locate row zero of the GL texture in the source image.
        rgb = cv2.resize(cloth[:, :, ::-1], (wd, ht))
        self.flipped = np.abs(self.orig[:, :, :3].astype('f') - rgb[::-1]).mean() < np.abs(self.orig[:, :, :3].astype('f') - rgb).mean()

    def project_shadow(self, p):
        q = p.copy()
        q[:, :2] += (q[:, 2] - TABLE)[:, None] * self.slope
        return (texcoords(q) * 0.5).round().astype(np.int32)

    def hull(self, img, p, value):
        cv2.fillConvexPoly(img, cv2.convexHull(self.project_shadow(p)), value, cv2.LINE_AA)

    def update(self, data, renderer):
        masks = [np.zeros(self.size[::-1], np.uint8) for k in range(3)]
        center = data.xpos[self.rack]
        M = data.xmat[self.rack].reshape(3, 3)

        def rpoints(local):
            return np.array(local) @ M.T + center
        self.hull(masks[0], rpoints(self.circle * HEAD), 107)
        self.hull(masks[0], rpoints(self.circle * (HEAD - 0.011)), 45)
        self.hull(
            masks[0],
            rpoints([[-2.6 * RADIUS, -0.013, 0], [-1.53 * RADIUS, -0.013, 0], [-1.53 * RADIUS, 0.013, 0], [-2.6 * RADIUS, 0.013, 0]]),
            115
        )
        for side in [-1, 1]:
            t = np.linspace(0, 1, 20)
            q = rpoints(np.c_[(-1.58 + 0.75 * t) * RADIUS, side * (0.004 + 0.052 * t * t), 0 * t])
            cv2.polylines(masks[0], [self.project_shadow(q)], False, 100, 9, cv2.LINE_AA)
        bc = data.xpos[self.ball]
        self.hull(masks[1], self.samples * self.rb + bc, 135)
        for j, sz in self.arms:
            if sz[2] <= 0:
                sz = np.array([sz[0], sz[0], sz[1] + sz[0]])
            self.hull(
                masks[2], self.samples * sz @ data.geom_xmat[j].reshape(3, 3).T + data.geom_xpos[j], 72
            )
        shade = np.ones(self.size[::-1], np.float32)
        for mask, blur in zip(
            masks, [2 + max(0, center[2] - TABLE) * 48, 2.2 + max(0, bc[2] - TABLE) * 42, 7.0]
        ):
            shade *= 1 - cv2.GaussianBlur(mask, (0, 0), min(32, blur)).astype('f') / 255
        main = cv2.warpPerspective(shade, self.to_camera, (640, 480), borderValue=1.0)
        main = np.clip(self.plate * main[:, :, None], 0, 255).astype(np.uint8)
        dims = self.fabric.shape[:2][::-1]
        dark = cv2.resize(shade, dims)
        self.fabric[:, :, :3] = self.orig[:, :, :3] * (dark[::-1] if self.flipped else dark)[:, :, None]
        import mujoco as mj
        mj.mjr_uploadTexture(self.model, renderer._mjr_context, self.id)
        return main
