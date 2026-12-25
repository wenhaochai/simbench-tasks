import cv2
import numpy as np

from scene import TABLE, unproject


# Image search windows for the fixed row of toys on each side of the tray.
# Hue is OpenCV hue (degrees / 2). The high-saturation top surface is used
# to avoid extruding the toy's long cast shadow into its 3-D silhouette.
TOYS = [
    ('cake', (84, 4, 178, 119), (4, 41), .050),
    ('brick', (171, 23, 254, 111), (-9, 9), .021),
    ('biscuit', (257, 66, 320, 122), (6, 29), .008),
    ('stack', (318, 26, 384, 91), (37, 88), .035),
    ('triangle', (379, 39, 450, 111), (89, 115), .010),
    ('cake', (448, 0, 548, 111), (2, 42), .052),
    ('triangle', (18, 358, 127, 455), (15, 37), .011),
    ('brick', (67, 430, 182, 480), (-12, 8), .012),
    ('biscuit', (152, 435, 222, 480), (2, 17), .012),
    ('biscuit', (201, 438, 276, 480), (22, 41), .012),
    ('triangle', (421, 390, 539, 480), (39, 84), .012),
    ('button', (495, 340, 612, 438), (-10, 9), .027),
]


def static_props(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    items = []
    for kind, (x, y, right, bottom), (low, high), height in TOYS:
        hue, sat, val = cv2.split(hsv[y:bottom, x:right])
        hue = hue.astype(int)
        if low < 0:
            hue[hue > 115] -= 180
        pick = (hue >= low) & (hue <= high) & (sat > (35 if kind == 'stack' else 63))
        if kind != 'cake' and pick.sum() > 10:
            pick &= val >= np.percentile(val[pick], 40) * .92
        mask = cv2.morphologyEx(pick.astype('uint8'), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) < 65:
            continue
        hull = cv2.approxPolyDP(cv2.convexHull(cnt), 1.4, True)[:, 0].astype(float) + [x, y]
        if len(hull) < 3:
            continue
        lo, hi = hull.min(0), hull.max(0)
        if kind == 'cake':
            mid = [(hi[0] + lo[0]) / 2, hi[1] - (hi[0] - lo[0]) * .22]
            center = unproject(mid, TABLE)[:2]
            radius = .025
        else:
            mid = (hi + lo) * .5
            if kind == 'biscuit' and hi[1] >= 478:
                mid[1] = lo[1] + .47 * (hi[0] - lo[0])
            center = unproject(mid, TABLE + height)[:2]
            radius = np.linalg.norm(unproject(mid + [1, 0], TABLE + height) - unproject(mid, TABLE + height)) * (hi[0] - lo[0]) / 2
        outline = unproject(hull, TABLE + height)[:, :2]
        if kind in ('triangle', 'brick'):
            center = outline.mean(axis=0)
            radius = np.linalg.norm(outline - center, axis=1).max()
        color = np.median(im[y:bottom, x:right][pick], axis=0)[::-1] / 255
        items.append((kind, center, radius, height, outline, color))
    return items
