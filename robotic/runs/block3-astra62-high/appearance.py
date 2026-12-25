import cv2
import numpy as np
from geometry import CAM, GROUND, Camera
from raster import Canvas, norm


def novel_camera():
    eye = np.array([8.55, -8.2, 5.7])
    target = np.array([3.77, -1.18, 0.54])
    z = norm(target - eye)
    x = norm(np.cross(z, [0, 0, 1]))
    y = np.cross(z, x)
    return Camera(eye, np.array([x, y, z]), [345, 345], [111.5, 111.5])

def sample(im, uv, border=cv2.BORDER_REPLICATE):
    return cv2.remap(im, uv.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=border)

def samples(im, uv):
    # remap has a signed 16-bit limit on each output dimension.
    chunks = np.array_split(uv, max(1, (len(uv) + 29999) // 30000))
    return np.concatenate([sample(im, chunk.reshape(-1, 1, 2))[:, 0] for chunk in chunks])

def clean_background(first, mask, items):
    rob = np.zeros((224, 224), np.uint8)
    for mesh, pos, rot, tag in items:
        if tag == 1:
            continue
        uv = CAM.project(mesh.v @ rot.T + pos).round().astype(np.int32)
        cv2.fillConvexPoly(rob, cv2.convexHull(uv), 255)
    # Include the observed bright casing even when the sampled start pose
    # is slightly displaced from the first exposure.
    neutral = first.astype(float)
    bright = (neutral.min(2) > 182) & (neutral.max(2) - neutral.min(2) < 53)
    components = cv2.findContours(bright.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for component in components:
        if cv2.contourArea(component) > 90 and component[:, :, 1].min() < 120:
            cv2.drawContours(rob, [component], -1, 255, -1)
    rob = cv2.dilate(rob, np.ones((13, 13), np.uint8))
    # The plates at the back of the fingers are almost black. Fill their
    # enclosed footprint too, keeping the exposed blue table markings.
    c = cv2.findContours(rob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for cont in c:
        cv2.fillConvexPoly(rob, cv2.convexHull(cont), 255)
    b, g, r = np.moveaxis(first.astype(float), 2, 0)
    blue = (b - r > 40) & (g - r > 24) & (np.arange(224)[:, None] > 100)
    tape = cv2.dilate(blue.astype('uint8'), np.ones((3, 3), np.uint8)) > 0
    y, x = np.where(mask)
    yc = int(y.mean())
    xc = int(x.mean())
    erase = np.zeros_like(rob)
    cv2.ellipse(erase, (xc, yc + 9), (int((x.max() - x.min()) / 2 + 7), int((y.max() - y.min()) * 0.6 + 13)), 0, 0, 360, 255, -1)
    erase[tape] = 0
    clean = cv2.inpaint(first, erase, 6, cv2.INPAINT_TELEA)
    # Copy a neighboring strip of the same backdrop at equal height. Its
    # folds and the long seam continue through the region hidden by the arm.
    Y, X = np.mgrid[:224, :224]
    cx = CAM.project(items[1][1])[0]
    dx = 72 if cx < 112 else -72
    # Perspective makes the seam rise gently toward the right.
    ref_y = Y - 0.068 * dx * np.clip((102 - Y) / 43, 0, 1)
    ref = sample(clean, np.stack([X + dx, ref_y], axis=-1))
    bg = clean.copy()
    w = cv2.GaussianBlur(rob, (0, 0), 2.5) / 255.0
    w = np.maximum(w, rob / 255.0)
    w *= np.clip((119 - Y) / 13, 0, 1)
    if cx < 75:
        # Complete the whole corner, including the arm's old cast shadow.
        edge = np.clip((cx + 39 - X) / 14, 0, 1)
        w = np.maximum(w, edge * np.clip((115 - Y) / 12, 0, 1))
    bg = (ref * w[:, :, None] + bg * (1 - w[:, :, None])).astype('uint8')
    # The tabletop has a broad specular highlight below the housing. Estimate
    # the diffuse color from adjacent table pixels, retaining the blue tape.

    table = cv2.inpaint(clean, tape.astype('uint8') * 255, 7, cv2.INPAINT_TELEA)
    tx = np.clip(X + dx, 0, 223)
    ref = cv2.GaussianBlur(table, (0, 0), 4)[Y, tx]
    # Fit the smoothly varying diffuse table outside both the initial arm
    # reflection and the colored objects. This avoids importing highlights.
    xx = (X - 112) / 112
    yy = (Y - 162) / 62
    basis = np.stack([1 + 0 * xx, xx, yy, xx * xx, xx * yy, yy * yy], axis=2)
    use = (Y > 107) & (np.abs(X - cx) > 26) & (erase == 0) & ~tape & (rob == 0)
    if np.sum(use) > 300:
        A = basis[use]
        C = clean[use].astype(float)
        weights = np.ones((len(A), 1))
        for _ in range(4):
            coef = np.linalg.lstsq(A * weights, C * weights, rcond=None)[0]
            weights = 1 / np.sqrt(1 + (np.mean(np.abs(A @ coef - C), axis=1, keepdims=True) / 2.7) ** 2)
        ref = np.clip(basis @ coef, 0, 255)

    blend = np.exp(-0.5 * ((X - cx) / 27) ** 4) * np.clip((Y - 103) / 12, 0, 1)
    blend = np.maximum(blend, (rob > 0) * np.clip((Y - 103) / 12, 0, 1))
    blend[tape] = 0
    bg = (ref * blend[:, :, None] + bg * (1 - blend[:, :, None])).astype('uint8')
    bg[tape] = clean[tape]
    return bg

class View:
    def __init__(self, cam, scale, bg):
        self.c = Canvas(cam, scale)
        self.cam = cam
        self.scale = scale
        # Static background is a textured plane and a vertical curtain.
        y, x = np.mgrid[:224, :224]
        uv = np.stack([x, y], axis=-1)
        r = cam.rays(uv)
        with np.errstate(divide='ignore', invalid='ignore'):
            d = (GROUND - cam.pos[2]) / r[:, :, 2]
            dw = (1.0 - cam.pos[1]) / r[:, :, 1]
        self.floor = (d > 0) & ((dw <= 0) | (d < dw))
        hit = cam.pos + r * np.where(self.floor, d, dw)[:, :, None]
        self.hit = hit
        src = CAM.project(hit)
        self.bg = bg
        if cam is not CAM:
            # Continue the fabric texture outside the original field of view.
            # In the unseen part of the table continue only its bare material.
            self.bg = sample(bg, src, cv2.BORDER_REFLECT_101)
            outside = (src[:, :, 0] < 0) | (src[:, :, 0] > 223) | (src[:, :, 1] > 223)
            b, g, r = np.moveaxis(bg.astype(float), 2, 0)
            props = ((b - r > 22) & (g - r > 15)).astype('uint8')
            bare = cv2.inpaint(bg, cv2.dilate(props, np.ones((5, 5), np.uint8)), 7, cv2.INPAINT_TELEA)
            # Keep extrapolated floor texels on their own side of the back edge.
            floor_uv = src.copy()
            floor_uv[:, :, 1] = np.clip(src[:, :, 1], 108, 223)
            extrap = sample(bare, floor_uv, cv2.BORDER_REFLECT_101)
            diffuse = np.median(bare[:, 12:210], axis=1)[floor_uv[:, :, 1].astype(int)]
            distance = np.maximum(-src[:, :, 0], src[:, :, 0] - 223)
            blend = np.clip(distance / 20, 0, 1)[:, :, None]
            extrap = (extrap * (1 - blend) + diffuse * blend).astype(np.uint8)
            self.bg[outside & self.floor] = extrap[outside & self.floor]


    def table_color(self, items, block, hand, shadow):
        bg = self.bg.astype(float).copy()
        pos, rot = block
        tool = hand[0].mean(0)
        floor = self.floor
        x, y = (self.hit[:, :, 0] - tool[0], self.hit[:, :, 1] - tool[1])
        elev = max(0.0, hand[0][2, 2] - GROUND)
        # Area light above and to the front-left, shadowing the table behind the wrist.
        opacity = 0.47 * np.exp(-0.5 * ((x - 0.16 * elev) / (0.38 + 0.12 * elev)) ** 2 - 0.5 * ((y - 0.64 * elev) / (0.48 + 0.16 * elev)) ** 2)
        z = max(0, pos[2] - GROUND)
        x, y = (self.hit[:, :, 0] - pos[0], self.hit[:, :, 1] - pos[1])
        opacity += 0.36 * np.exp(-0.5 * ((x - 0.22 * z) / (0.16 + 0.19 * z)) ** 2 - 0.5 * ((y - 0.62 * z) / (0.16 + 0.2 * z)) ** 2) / (1 + z)
        bg *= 1 - (opacity * floor)[:, :, None]
        # Blurred reflections on the dark semigloss tabletop. Mirror the
        # geometry before projection so the reflected view has parallax.
        reflections = [
            ([10, 12, 13], 7 + 2 * elev, .18 / (1 + .4 * elev), [220, 222, 221]),
            ([1], 1.1 + 3 * z, .50 * (1 - .45 * shadow) * np.exp(-4 * max(0, z - .2)), [43, 61, 235]),
        ]
        for group, sigma, strength, tint in reflections:
            alpha = np.zeros((224, 224), np.float32)
            for mesh, origin, R, tag in items:
                if tag not in group:
                    continue
                v = mesh.v @ R.T + origin
                v[:, 2] = 2 * GROUND - v[:, 2]
                uv = self.cam.project(v)
                cv2.fillConvexPoly(alpha, cv2.convexHull(np.round(uv * 16).astype('int32')), 1.0, shift=4)
            alpha = cv2.GaussianBlur(alpha, (0, 0), sigma) * strength * floor
            if group == [1]:
                radial = (x / 0.22) ** 2 + (y / 0.35) ** 2
                alpha *= np.exp(-0.29 * radial)
            bg += (tint - bg) * alpha[:, :, None]
        return bg.astype(np.uint8)

class Appearance:
    def __init__(self, first, mask, items):
        self.first = first
        self.mask = mask
        self.ref = {tag: (pos, rot) for _, pos, rot, tag in items}
        self.bg = clean_background(first, mask, items)
        self.recorded = View(CAM, 2, self.bg)
        # Measure the illuminated side and cap colors in the input photograph.
        col = first[cv2.dilate(mask.astype('uint8'), np.ones((3, 3), np.uint8)) > 0].astype(float)
        col = col[(col[:, 2] > 200) & (col[:, 2] - col[:, 0] > 70)]
        if len(col):
            self.side = np.median(col[col[:, 1] <= np.median(col[:, 1])], axis=0)
            self.top = np.median(col[col[:, 1] >= np.percentile(col[:, 1], 83)], axis=0)
        else:
            self.side = np.array([43., 68., 249.])
            self.top = np.array([78, 148, 251])

    def render(self, view, items, block, hand):
        c = view.c
        c.clear()
        cam = c.cam
        pos, rot = block
        for mesh, origin, R, tag in items:
            c.draw(mesh, origin, R, tag)
        # The housing shades the cap while the fingers close around it.
        delta = pos - hand[0][2]
        shadow = np.exp(-0.5 * np.sum((delta[:2] / [0.43, 0.39]) ** 2)) * np.exp(-max(0.0, -delta[2] - 1.0) * 1.1)
        ids = c.id
        mask = ids == 1
        y, x = np.where(mask)
        normal = c.normal[y, x]
        local = c.local[y, x]
        is_top = (local[:, 2] > items[0][0].v[:, 2].max() - 0.0001) & (normal @ rot[:, 2] > 0.8)
        sidecols = np.tile(self.side, (len(y), 1))
        sidecols += (normal @ np.array([-0.8, 0.1, 0]) * 5)[:, None]
        sidecols += np.array([1.0, 2.0, -2.0]) * shadow
        # Project a small overhead softbox onto the cap through the opaque
        # housing. The front lip often catches light while the back is shaded.
        if np.any(is_top):
            world = local[is_top] @ rot.T + pos
            palm_R = hand[1][2]
            lp = (world - hand[0][2]) @ palm_R
            light = np.array([-0.24, -0.3, 1.0]) @ palm_R
            if light[2] > 0.02:
                rise = (-0.185 - lp[:, 2]) / light[2]
                cross = lp + rise[:, None] * light
                distance = np.minimum(0.47 - np.abs(cross[:, 0]), 0.198 - np.abs(cross[:, 1] - 0.05))
                shade = np.clip(0.5 + distance / np.maximum(0.045, 0.08 * rise), 0, 1) * np.exp(-0.22 * np.maximum(0, rise - 0.7)) * (rise > 0)
                shade = shade * shade * (3 - 2 * shade)
            else:
                shade = np.zeros(len(lp))
            sidecols[is_top] = self.top * (1 - shade[:, None]) + np.array([13, 24, 123]) * shade[:, None]
        side = ~is_top
        stripe = np.exp(-((local[side, 2] - items[0][0].v[:, 2].max()) / 0.09) ** 2) * shadow
        sidecols[side] += stripe[:, None] * [12, 23, 4]
        # Use the source surface appearance where the first camera observed
        # the same material. Limit texture projection to visible, red pixels.
        ref, RR = self.ref[1]
        uv0 = CAM.project(local @ RR.T + ref)
        tex = samples(self.first, uv0).astype(float) if len(y) else sidecols
        blend = 0.5 * (tex[:, 2] > 183) * (tex[:, 2] - tex[:, 0] > 82) * (1 - shadow) * np.clip(normal @ -CAM.matrix[2] * 3, 0, 1)
        sidecols += blend[:, None] * (tex - sidecols)
        c.color[y, x] = np.clip(sidecols, 0, 255)
        bg = view.table_color(items, block, hand, shadow)
        for _, origin, R, tag in items:
            if tag not in (10, 12, 13):
                continue
            iy, ix = np.where(ids == tag)
            lp = c.local[iy, ix]
            if not len(ix):
                continue
            ref, RR = self.ref[tag]
            uv = CAM.project(lp @ RR.T + ref)
            tx = samples(self.first, uv).astype(float)
            n = c.normal[iy, ix]
            base = c.color[iy, ix]
            if tag == 12:
                # Brushed metal with a specular vertical band.
                glint = np.exp(-((n[:, 0] + 0.14) / 0.22) ** 2)
                base = base * (0.88 + 0.3 * glint[:, None])
                amount = 0.84 * ((tx.min(1) > 90) & (tx.min(1) < 233))
            else:
                amount = 0.83 * (tx.min(1) > 179)
            amount *= np.clip((n @ -CAM.matrix[2] - 0.02) * 3, 0, 1) * (uv[:, 1] >= 0)
            final = base + amount[:, None] * (tx - base)
            if tag == 12:
                ring = np.exp(-0.5 * ((lp[:, 2] - 1.993) / 0.018) ** 2) * np.clip(-n[:, 1], 0, 1)
                final += ring[:, None] * ([247, 251, 248] - final)
            c.color[iy, ix] = np.clip(final, 0, 255)
        rgb = cv2.resize(bg, (ids.shape[1], ids.shape[0]), interpolation=cv2.INTER_LINEAR)
        rgb[ids > 0] = np.clip(c.color[ids > 0], 0, 255).astype(np.uint8)
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        # Model the lens PSF and coarser chroma sampling of the recording.
        blurred = cv2.GaussianBlur(rgb, (3, 3), 0.58)
        yuv = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
        ch = cv2.GaussianBlur(yuv[:, :, 1:], (3, 3), .64)
        small = cv2.resize(ch, (112, 112), interpolation=cv2.INTER_AREA)
        yuv[:, :, 1:] = cv2.resize(small, (224, 224), interpolation=cv2.INTER_NEAREST)
        im = cv2.cvtColor(yuv, cv2.COLOR_YCrCb2BGR)
        coverage = cv2.resize((ids > 0).astype(np.uint8), (224, 224), interpolation=cv2.INTER_AREA)
        distant = cv2.dilate(coverage, np.ones((7, 7), np.uint8)) == 0
        im[distant] = bg[distant]
        if view is self.recorded:
            im = self.source_residual(im, block, shadow, ids)
        return im

    def source_residual(self, image, block, shadow, ids):
        # Differential image formation near the object. Carry the photographed
        # optical detail (lens blur, albedo and contact reflection) in its local
        # frame. Large changes in light or surface direction invalidate it.
        pos, R = block
        start, R0 = self.ref[1]
        cam = CAM
        if not hasattr(self, 'residual'):
            region = cv2.dilate(self.mask.astype('uint8'), np.ones((9, 9), np.uint8)).astype(float)
            self.residual = (self.first.astype(float) - image) * region[:, :, None]
            self.residual = self.residual.astype('float32')
            self.initial_shadow = shadow
        angle = 1 - np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1)
        intensity = np.exp(-12 * angle - 18 * abs(pos[2] - start[2])) * max(0, 1 - 1.6 * abs(shadow - self.initial_shadow))
        if intensity < 0.001:
            return image
        view_normal = cam.matrix[2] @ R0 @ R.T
        cxy = cam.project(pos)
        u, v = np.rint(cxy).astype(int)
        x0, x1 = (max(0, u - 32), min(224, u + 33))
        y0, y1 = (max(0, v - 38), min(224, v + 39))
        if x1 <= x0 or y1 <= y0:
            return image
        sy, sx = np.mgrid[y0:y1, x0:x1]
        ray = cam.rays(np.stack([sx, sy], axis=-1))
        dist = (pos - cam.pos) @ view_normal / (ray @ view_normal)
        world = cam.pos + ray * dist[:, :, None]
        uv = cam.project((world - pos) @ R @ R0.T + start)
        residual = sample(self.residual, uv)
        # Clip to the current object's surroundings and respect occluding parts.
        ok = cv2.resize(((ids == 0) | (ids == 1)).astype('float32'), (224, 224), interpolation=cv2.INTER_AREA)
        sl = np.s_[y0:y1, x0:x1]
        image[sl] = np.clip(np.rint(image[sl] + residual * (ok[sl] * intensity)[:, :, None]), 0, 255)
        return image
