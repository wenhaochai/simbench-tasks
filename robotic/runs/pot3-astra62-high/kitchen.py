import numpy as np
import cv2
from geometry import CAM
from dynamics import COUNTER, HOB, blocksink
from graphics import Mesh, strips, tube, blank, draw
STOVE = np.float32([[16, 93], [78, 100], [110, 73], [57, 67]])

def restore(first, mask, q, arm):
    # Reconstruct the two obscured regions in the supplied first frame.
    img = first.copy()
    robot = arm.meshes(q)
    b = blank(224)
    draw(CAM, robot, b, img)
    rm = cv2.dilate((b[2] == 2).astype(np.uint8), np.ones((9, 9), np.uint8))
    v, u = np.indices(mask.shape, dtype=float)
    # The two vertical edges converge toward the vertical vanishing point.
    left = 19.3 + 0.059 * v
    right = 46.7 + 0.041 * v
    front = np.clip(u - left, 0, 1)
    rear = np.clip(right - u, 0, 1)
    backedge = np.where(u >= 49, 65.8 + (u - 49) * 0.101, 65.8 + (49 - u) * 0.49)
    slat = front * rear
    wallcolor = np.median(first[26:57, 80:140], axis=(0, 1))
    wall = wallcolor + (56 - v[:, :, None]) * 0.16
    U = np.clip((u - left) / 26.0, 0, 1)
    V = np.clip(v / 78.0, 0, 1)
    grain = 2 * np.sin(u * 0.8) + 2 * np.sin(u * 0.3 + v * 0.05) + 1.5 * np.cos(v * 0.21 + u * 0.5)
    panel = (1 - U) * (1 - V) * 13 + U * V * 21 - U * (1 - V) * 12 + grain + 40 * np.exp(-((u - left - 1.35) / 1.35) ** 2)
    panel = np.array([102.0, 111.0, 122.0]) + panel[:, :, None]
    wall = (1 - slat[:, :, None]) * wall + slat[:, :, None] * panel
    # Fit the black glass color from unoccluded texels in rectified stove coordinates.
    source = np.float32([[0, 279], [223, 279], [223, 0], [0, 0]])
    H = cv2.getPerspectiveTransform(source, STOVE)
    rect = cv2.warpPerspective(first, np.linalg.inv(H), (224, 280))
    covered = cv2.warpPerspective(cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)), np.linalg.inv(H), (224, 280)) > 0
    yy, xx = np.indices(covered.shape)
    df = np.hypot(xx - 107, yy - 202)
    db = np.hypot(xx - 107, yy - 77)
    good = ~covered & (xx > 8) & (xx < 216) & (yy > 9) & (yy < 271) & (df > 35) & (db > 35) & (rect.max(2) < 105)
    base = np.median(rect[good], axis=0) if good.any() else np.array([58, 57, 50])
    hob = np.zeros((280, 224, 3), np.uint8)
    hob[:] = base
    for cy, r in [(77, 46), (202, 56)]:
        cv2.circle(hob, (107, cy), r, tuple(base + 14), 2, cv2.LINE_AA)
        cv2.circle(hob, (107, cy), r - 3, tuple(base + 6), 1, cv2.LINE_AA)
        cv2.circle(hob, (107, cy), 27, tuple(base + [1, 0, 34]), -1, cv2.LINE_AA)
        for radius in [7, 13, 20, 26]:
            cv2.circle(hob, (107, cy), radius, tuple(base + [3, 3, 48]), 2, cv2.LINE_AA)
        sy = np.clip(yy + (125 if cy == 77 else -125), 0, 279)
        copy = (np.hypot(xx - 107, yy - cy) < 32) & ~covered[sy, xx]
        hob[copy] = rect[sy, xx][copy]
    for row in [110, 130]:
        cv2.circle(hob, (202, row), 5, tuple(base + [1, 4, 69]), -1, cv2.LINE_AA)
    # Supersampling keeps the oblique back edge of the glass smooth.
    S = np.array([[3.0, 0, 1], [0, 3, 1], [0, 0, 1]])
    glass = cv2.resize(cv2.warpPerspective(hob, S @ H, (672, 672)), (224, 224), interpolation=cv2.INTER_AREA)
    inside = cv2.resize(
        cv2.warpPerspective(np.full(hob.shape[:2], 255, np.uint8), S @ H, (672, 672)),
        (224, 224),
        interpolation=cv2.INTER_AREA,
    ) / 255.0
    wood = np.dstack([
        145 + 0.14 * u + (v - backedge) * 0.46,
        182 + 0.12 * u + (v - backedge) * 0.32,
        208 + 0.1 * u + (v - backedge) * 0.3,
    ])
    corner = np.exp(-np.maximum(0, u - 27) / 34 - np.maximum(0, v - backedge) / 15)
    wood -= corner[:, :, None] * [42, 51, 58]
    blend = np.clip(v - backedge + 0.5, 0, 1)[:, :, None]
    repl = blend * wood + (1 - blend) * wall
    repl = np.where((v > 99 + u * 0.126)[:, :, None], first, repl)
    repl = glass + (1 - inside[:, :, None]) * repl
    missing = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    shadow = cv2.warpAffine(missing, np.float32([[1, 0, 4], [0, 1, 1]]), (224, 224))
    missing |= shadow
    missing |= rm
    alpha = cv2.GaussianBlur(missing.astype(float), (5, 5), 0.85)
    img = np.uint8(np.clip(alpha[:, :, None] * repl + (1 - alpha[:, :, None]) * img, 0, 255))
    observed = ~covered & (rect.max(2) < 124) & (yy > 4) & (xx > 4) & (yy < 275) & (xx < 220)
    hob[observed] = np.uint8(0.46 * rect[observed] + 0.54 * hob[observed])
    return (img, hob)

class Kitchen:

    def __init__(self, clean, hob):
        self.clean = clean
        z = COUNTER
        self.original_view = None
        faucet_mask = np.zeros((224, 224), np.uint8)
        outline = [
            [170, 86],
            [174, 69],
            [175, 54],
            [173, 52],
            [175, 36],
            [178, 29],
            [182, 27],
            [185, 31],
            [183, 51],
            [181, 57],
            [184, 63],
            [190, 64],
            [193, 58],
            [196, 58],
            [195, 69],
            [191, 73],
            [185, 73],
            [184, 86],
            [181, 89],
        ]
        cv2.fillPoly(faucet_mask, [np.int32(outline)], 255)
        # Keep the wall/counter boundary under the tap, for disocclusion from the side view.
        tex = clean.copy()
        strip = cv2.dilate(faucet_mask, np.ones((5, 5), np.uint8)).astype(bool)
        v, u = np.where(strip)
        vv = np.clip(np.rint(v - (u - 164) * 0.1).astype(int), 0, 223)
        tex[v, u] = clean[vv, np.full(len(v), 164)]
        self.texture = tex
        parts = []

        def panel(a, b, c, d, col, label, step=0.6):
            a, b, c, d = np.array([a, b, c, d])
            nx = max(1, int(np.ceil(np.linalg.norm(a - b) / step)))
            ny = max(1, int(np.ceil(np.linalg.norm(a - d) / step)))
            xx = np.linspace(0, 1, nx + 1)[None, :, None]
            yy = np.linspace(0, 1, ny + 1)[:, None, None]
            grid = (1 - yy) * (a * (1 - xx) + b * xx) + yy * (d * (1 - xx) + c * xx)
            tr = np.concatenate([
                np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:]], 2).reshape(-1, 3, 3),
                np.stack([grid[:-1, :-1], grid[1:, 1:], grid[1:, :-1]], 2).reshape(-1, 3, 3),
            ])
            m = Mesh(tr, col, label)
            parts.append(m)
        xmin = 0.29
        xmax = 6.99
        front = 0.528
        back = 4.27
        # Rounded glass plate, its narrow metal edge and the printed heating elements.
        self.glass_texture = hob
        ring = []
        for corner, (xc, yc) in enumerate([(213, 269), (10, 269), (10, 10), (213, 10)]):
            phase = np.linspace(0, np.pi / 2, 7) + corner * np.pi / 2
            ring.extend(np.stack([xc + 9 * np.cos(phase), yc + 9 * np.sin(phase)], 1))
        uv = np.array(ring, dtype=np.float32)
        stove_map = cv2.getPerspectiveTransform(np.float32([[0, 279], [223, 279], [223, 0], [0, 0]]), STOVE)
        screen = cv2.perspectiveTransform(uv[None], stove_map)[0]
        top_ring = CAM.hit(screen, z + HOB)
        hub = top_ring.mean(0)
        glass = Mesh(
            np.stack([top_ring, np.roll(top_ring, 1, axis=0), np.tile(hub, (len(ring), 1))], 1),
            [255, 255, 255],
            3,
        )
        glass.uv[:] = np.stack([uv, np.roll(uv, 1, axis=0), np.tile(uv.mean(0), (len(ring), 1))], 1)
        metal = Mesh(strips(top_ring - [0, 0, HOB], top_ring), [112, 119, 122], 3)
        self.hob = Mesh.merge(glass, metal)
        pulls = []
        pullmask = np.zeros((224, 224), np.uint8)
        for left_anchor, right_anchor in [([30, 125], [70, 132]), ([131, 142], [177, 150])]:
            r = CAM.ray([left_anchor, right_anchor])
            anchors = CAM.center + r * ((front - CAM.center[1]) / r[:, 1, None])
            a, b = anchors
            path = [
                a,
                a + [0, -0.1, 0],
                a + [0.035, -0.19, 0],
                a + [0.105, -0.235, 0],
                b + [-0.105, -0.235, 0],
                b + [-0.035, -0.19, 0],
                b + [0, -0.1, 0],
                b,
            ]
            pulls.append(tube(path, [0.108, 0.095, 0.087, 0.082, 0.082, 0.087, 0.095, 0.108], [[114, 119, 123]] * 7, 13))
            cv2.polylines(pullmask, [np.int32(np.rint(CAM.project(path)))], False, 255, 9, cv2.LINE_AA)
        self.pulls = Mesh.merge(*pulls)
        n = np.cross(self.pulls.xyz[:, 2] - self.pulls.xyz[:, 0], self.pulls.xyz[:, 1] - self.pulls.xyz[:, 0])
        n /= np.maximum(1e-09, np.linalg.norm(n, axis=1, keepdims=True))
        spec = 35 * np.maximum(0, n @ np.array([-0.12, -0.83, 0.54])) ** 7
        self.pulls.color[:] = np.clip(self.pulls.color.astype(float) * [0.98, 0.96, 0.92] + spec[:, None], 0, 255)
        self.texture = cv2.inpaint(self.texture, pullmask, 3, cv2.INPAINT_TELEA)
        # Cabinetry, oven and counter end grain use projective texture sampled from the input.
        panel(
            [xmin, front, -2.75],
            [xmax, front, -2.75],
            [xmax, front, z - 0.1],
            [xmin, front, z - 0.1],
            [215, 220, 220],
            5,
        )
        panel([xmax, front, -2.75], [xmax, back, -2.75], [xmax, back, z], [xmax, front, z], [164, 176, 187], 6)
        panel([xmin, back, -2.75], [xmin, front, -2.75], [xmin, front, z], [xmin, back, z], [160, 176, 196], 7)
        panel(
            [xmin, front, z - 0.1],
            [xmax, front, z - 0.1],
            [xmax, front, z],
            [xmin, front, z],
            [164, 191, 209],
            8,
        )
        panel(
            [-8, back + 0.035, -3],
            [15, back + 0.035, -3],
            [15, back + 0.035, 9],
            [-8, back + 0.035, 9],
            [51, 57, 55],
            9,
        )
        panel([xmin, back, z], [xmin, 2.54, z], [xmin, 2.54, 6.1], [xmin, back, 6.1], [132, 157, 174], 10)
        panel([-8, -4, -2.76], [13, -4, -2.76], [13, 9, -2.76], [-8, 9, -2.76], [78, 81, 77], 11)
        sink = blocksink()
        edge = sink[0]
        # Tile the countertop up to the curved sink lip, then add tapered basin walls and floor.
        xr = [edge[:, 0].min() - 0.02, edge[:, 0].max() + 0.02]
        yr = [edge[:, 1].min() - 0.02, edge[:, 1].max() + 0.02]

        def top(x0, x1, y0, y1):
            panel([x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z], [165, 190, 213], 3)
        top(xmin, xr[0], front, back)
        top(xr[1], xmax, front, back)
        top(xr[0], xr[1], front, yr[0])
        top(xr[0], xr[1], yr[1], back)
        outer = edge.copy()
        for k in range(len(edge)):
            q = k // 7
            outer[k, :2] = [xr[int(q in [0, 3])], yr[int(q in [0, 1])]]
        tr = strips(outer, edge)
        m = Mesh(tr, [161, 185, 213], 3)
        parts.append(m)
        for a, b in zip(sink[:-1], sink[1:]):
            m = Mesh(strips(a, b), [104, 104, 105], 4)
            n = np.cross(m.xyz[:, 1] - m.xyz[:, 0], m.xyz[:, 2] - m.xyz[:, 0])
            n /= np.maximum(1e-09, np.linalg.norm(n, axis=1, keepdims=True))
            m.color[:] = np.clip((0.57 + 0.38 * np.abs(n[:, 0:1]) + 0.26 * np.abs(n[:, 2:3])) * [132, 132, 130], 0, 255)
            parts.append(m)
        floor = sink[-1]
        m = Mesh(
            np.stack([floor, np.roll(floor, -1, axis=0), np.tile(floor.mean(0), (len(floor), 1))], 1),
            [126, 128, 129],
            4,
        )
        parts.append(m)
        # Curved spout and mixer stem. Their photographed metal surface is projected onto the tubes.
        foot = CAM.hit([180, 86], z)
        path = foot + np.array([
            [0, 0, 0],
            [0, 0, 0.12],
            [0, 0, 0.52],
            [0.002, 0, 1.12],
            [0.01, -0.02, 1.44],
            [0.015, -0.11, 1.6],
            [0.02, -0.23, 1.66],
            [0.04, -0.34, 1.6],
            [0.05, -0.41, 1.46],
            [0.05, -0.45, 1.15],
            [0.05, -0.46, 1.04],
        ])
        faucet = tube(
            path,
            [0.21, 0.17, 0.15, 0.119, 0.11, 0.104, 0.102, 0.105, 0.108, 0.107, 0.105],
            [[136, 134, 131]] * 10,
            0,
        )
        lever = tube(
            foot + np.array([[0, 0, 0.49], [0.21, 0, 0.54], [0.35, 0, 0.57], [0.36, 0, 0.82]]),
            [0.14, 0.126, 0.096, 0.053],
            [[134, 132, 130]] * 3,
            0,
        )
        self.tap = Mesh.merge(faucet, lever)
        self.tap.label[:] = 12
        self.stage = Mesh.merge(*parts)

    def background(self, cam, recorded, size):
        buf = blank(size, [50, 57, 57])
        draw(cam, self.stage, buf, self.texture)
        draw(cam, self.tap, buf, self.clean)
        img, depth, ids = buf
        if recorded:
            self.original_view = (depth.copy(), ids.copy())
            img[:] = cv2.resize(self.clean, (size, size), interpolation=cv2.INTER_NEAREST)
        else:
            # Reproject photograph only onto surfaces visible to the taking camera. Use the
            # material of the 3D surface wherever the new view uncovers hidden geometry.
            v, u = np.indices((size, size))
            rays = cam.ray((np.stack([u, v], -1) + 0.5) * 224 / size - 0.5)
            xyz = cam.center + rays / np.maximum(depth[..., None], 0.02)
            uv = CAM.project(xyz)
            z = (xyz - CAM.center) @ CAM.R[2]
            olddepth, oldids = self.original_view
            high = np.clip(((uv + 0.5) * len(oldids) / 224).astype(int), 0, len(oldids) - 1)
            x, y = (high[:, :, 0], high[:, :, 1])
            inside = np.all((uv >= 0) & (uv <= 223), axis=2)
            same = oldids[y, x] == ids
            visible = np.clip((0.13 - np.abs(z - 1 / np.maximum(0.01, olddepth[y, x]))) / 0.09, 0, 1)
            # At the image border continue the texture of a planar wall or door.
            weight = same * np.where(inside, visible, np.isin(ids, [5, 8, 9, 10, 11]))
            weight *= depth > 0
            sampled = cv2.remap(self.texture, uv.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            tap = cv2.remap(self.clean, uv.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            sampled[ids == 12] = tap[ids == 12]
            weight[ids == 12] *= 0.81 * np.clip((tap[ids == 12].min(1).astype(float) - 43) / 56, 0, 1)
            # Extend the dark photographic backdrop into the region behind the faucet.
            wall = ids == 9
            bgcol = cv2.remap(
                self.texture,
                np.stack([np.clip(uv[:, :, 0], 58, 223), np.minimum(uv[:, :, 1], 62)], -1).astype(np.float32),
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            sampled[wall] = bgcol[wall]
            weight[wall] = 1
            # The front wall of the steel basin is newly visible. Shade its curved
            # surface from the view direction and the height above the rounded floor.
            basin = ids == 4
            if basin.any():
                n = np.cross(np.gradient(xyz, axis=0), np.gradient(xyz, axis=1))
                n /= np.maximum(1e-08, np.linalg.norm(n, axis=2, keepdims=True))
                facing = np.sum(n * -rays, axis=2) < 0
                n[facing] *= -1
                nx, ny, nz = np.moveaxis(n, -1, 0)
                height = (xyz[:, :, 2] - COUNTER + 0.722) / 0.722
                sky = 90 + 27 * nz - 15 * ny + 10 * nx + 14 * height
                floorlight = np.exp(-((xyz[:, :, 1] - 2.77) / 0.32) ** 2 - ((xyz[:, :, 0] - 5.4) / 1.4) ** 2) * 30
                brushed = sky + floorlight + 8 * np.cos(2.1 * xyz[:, :, 0] + 0.6 * xyz[:, :, 1])
                img[basin] = np.clip(brushed[basin, None] * np.array([1.04, 1.015, 1.0]), 34, 206)
                weight[basin] *= 0.73
            # Subtle brushed finish on the unseen front of the basin and end panels.
            noise = 1 + 0.014 * np.sin(73 * xyz[:, :, 0] + 5 * xyz[:, :, 2]) + 0.009 * np.cos(24 * xyz[:, :, 1])
            base = img * noise[:, :, None]
            img[:] = np.uint8(np.clip(weight[:, :, None] * sampled + (1 - weight[:, :, None]) * base, 0, 255))
            draw(cam, self.hob, buf, self.glass_texture)
            draw(cam, self.pulls, buf, self.texture)
        ids[ids == 4] = 3
        return buf
