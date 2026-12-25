"""Estimate the two blocks' reflectance from visible faces in the initial photo."""
import cv2
import numpy as np
from scene import CAM, CORNERS


class Surface:
    def __init__(self, red, image, mask, position, basis, size):
        self.red = red
        self.reflection = np.median(image[mask],axis=0)
        corner_pixels = CAM.project(CORNERS * size @ basis.T + position)
        directions = []
        corrections = []
        self.weights = []
        for axis in range(3):
            for sign in (-1, 1):
                normal = basis[:, axis] * sign
                if (CAM.center - position) @ normal < size / 2:
                    continue
                outline = corner_pixels[CORNERS[:, axis] * sign > 0]
                polygon = cv2.convexHull(np.rint(outline).astype(np.int32))
                pixels = np.zeros(mask.shape, dtype=np.uint8)
                cv2.fillConvexPoly(pixels, polygon, 1)
                inside = cv2.erode(pixels, np.ones((5, 5), np.uint8)).astype(bool) & mask
                if inside.sum() < 14:
                    continue
                observed = np.median(image[inside], axis=0)
                predicted = self.diffuse(normal[None], position, CAM)[0]
                directions.append(normal)
                corrections.append(np.clip(observed - predicted, -45, 45))
                self.weights.append(min(1., inside.sum() / 100))
        self.directions = np.asarray(directions).reshape(-1, 3)
        self.corrections = np.asarray(corrections).reshape(-1, 3)

    def diffuse(self, normals, position, cam):
        view = cam.center - position
        view = view / np.linalg.norm(view)
        facing = np.abs(normals @ view)
        up = np.maximum(0., normals[:, 2])
        # Broad white reflections from the room are strongest at grazing incidence.
        grazing = 18 * (1 - facing) ** 3
        if self.red:
            blue = 12 * up ** 3 + grazing
            green = 2 + 18 * up ** 3 + 1.1 * grazing
            red = 125 + normals @ np.array([-20., -20., 37.])
            return np.column_stack((blue, green, red))
        level = 11 + 20 * up - 6 * normals[:, 1] + .15 * grazing
        return np.column_stack((level - 4, level, level + 2))

    def colors(self, normals, position, cam):
        base = self.diffuse(normals, position, cam)
        alignment = np.maximum(0., normals @ self.directions.T) ** 5
        return np.clip(base + (alignment * self.weights) @ self.corrections, 0, 255)
