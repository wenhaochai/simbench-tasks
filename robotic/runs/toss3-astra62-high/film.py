import json
from pathlib import Path
import cv2
import numpy as np
from scene import CAM, Camera, FLOOR
NOVEL = Camera.look_at([-495, -681, 355], [0, -239, 84], 626)

def frame_novel(tracks, world, samples=5):
    # A fixed sensor crop covers the swept mechanism and both blocks for the
    # whole take, including throws that leave the field of the recorded camera.
    corners = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    bounds = []
    for (p, basis), mesh in zip(tracks, world.mesh):
        low, high = (mesh.p.min(axis=0), mesh.p.max(axis=0))
        box = (low + high) / 2 + corners * (high - low)
        swept = box @ basis[samples // 2::samples].transpose(0, 2, 1) + p[samples // 2::samples, None, :]
        bounds.append(swept.reshape(-1, 3))
    points = np.vstack(bounds)
    nearest = NOVEL.view(points)[:, 2].min()
    center = NOVEL.center - max(0.0, 140.0 - nearest) * NOVEL.axes[2]
    camera = Camera(center, NOVEL.axes, NOVEL.f)
    uv = camera.project(points)
    low, high = (uv.min(axis=0), uv.max(axis=0))
    scale = min(1.32, 568 / max(high[0] - low[0], 1), 418 / max(high[1] - low[1], 1))
    shift = ((low + high) / 2 - camera.principal) * scale
    return Camera(center, camera.axes, camera.f * scale, camera.principal - shift)

def background(image, red, black, robot_mask, groups, ground):
    h, w = image.shape[:2]
    row, col = np.indices((h, w))
    b, g, r = image.astype(float).transpose(2, 0, 1)
    # Estimate the wall/table seam in the portion away from the arm.
    chrom = cv2.GaussianBlur((r - b).astype('f'), (0, 0), 2.3)
    strength = chrom[283:326] - chrom[279:322]
    edge = np.argmax(strength, axis=0) + 281
    valid = (np.arange(w) > 190) & (strength.max(0) > 5)
    line = np.polyfit(np.arange(w)[valid], edge[valid], 1) if valid.sum() > 40 else [-0.026, 311]
    seam = np.polyval(line, np.arange(w))
    slope = line[0]
    colored = (r > 1.42 * g + 4) & (r > 1.3 * b + 4) | (b > 1.24 * r + 4) & (b > 1.19 * g + 3)
    blocks = red.copy()
    if black is not None:
        blocks |= black
    protected = cv2.dilate(blocks.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    panels = colored & ~protected
    near = cv2.dilate(robot_mask.astype(np.uint8), np.ones((29, 29), np.uint8)).astype(bool)
    dark = (image.max(2) < 78) & (row < seam[None, :] + 48) & ~protected
    # Dark motor housings and wiring adjoin the coloured printed parts. Use
    # this photographic evidence even if the first supplied joint pose changes.
    joined = cv2.morphologyEx((panels | dark).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, components = cv2.connectedComponents(joined)
    supported = np.bincount(components[panels], minlength=count) >= 4
    supported[0] = False
    arm = supported[components] | dark & near | robot_mask
    arm = cv2.dilate(arm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    ys, xs = np.where(arm)
    if len(xs):
        shadow = (col < xs.max() + 17) & (row > seam[None, :] - 1) & (row < seam[None, :] + 75)
        arm |= shadow
    erase = np.uint8(arm)
    obj = red.copy()
    if black is not None:
        obj |= black
    for points in groups[6:]:
        mirror = points.copy()
        mirror[:, 2] = 2 * ground - mirror[:, 2]
        shadow = np.c_[points[:, :2] - (points[:, 2:] - ground) * [-0.528, -0.216], np.full(len(points), ground)]
        patch = np.zeros_like(erase)
        for footprint in (mirror, shadow):
            uv = np.rint(np.clip(CAM.project(footprint), -3000, 3000)).astype(np.int32)
            cv2.fillConvexPoly(patch, cv2.convexHull(uv), 1)
        erase |= cv2.dilate(patch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 17)))
    erase |= cv2.dilate(obj.astype('B'), np.ones((9, 9), 'B'))
    # Reconstruct hidden background along scanlines parallel to the seam.
    Y = row + slope * (col - w / 2)
    X = col.astype('f')
    flat = cv2.remap(image, X, Y.astype('f'), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    holes = cv2.remap(erase, X, Y.astype('f'), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) > 0
    # Estimate illumination separately on the two surfaces. Smooth residuals of
    # a planar colour fit extend into missing regions at several spatial scales.
    smooth = cv2.medianBlur(flat, 11).astype(np.float32)
    valid = ~cv2.dilate(holes.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    seam0 = np.polyval(line, w / 2)
    table = np.tanh((row - seam0) / 3.0) * 0.5 + 0.5
    gx, gy = ((col - w / 2) / w, (row - seam0) / h)
    design = np.stack((np.ones_like(gx), gx, gy), axis=2)

    def continuation(known):
        sample = known[::7, ::7]
        mat = design[::7, ::7][sample]
        values = smooth[::7, ::7][sample]
        coeff = np.linalg.lstsq(mat, values, rcond=None)[0]
        err = np.linalg.norm(values - mat @ coeff, axis=1)
        ok = err < max(1.5, np.percentile(err, 85))
        coeff = np.linalg.lstsq(mat[ok], values[ok], rcond=None)[0]
        base = (design @ coeff).astype(np.float32)
        lo, hi = np.percentile(values, [2, 98], axis=0)
        base = np.clip(base, lo - 4, hi + 4).astype(np.float32)
        small = (w // 4, h // 4)
        weight = cv2.resize(known.astype(np.float32), small, interpolation=cv2.INTER_AREA)
        residual = cv2.resize((smooth - base) * known[..., None], small, interpolation=cv2.INTER_AREA)
        offset = np.zeros_like(residual)
        for sigma in (16.0, 5.0, 1.3):
            den = cv2.GaussianBlur(weight, (0, 0), sigma)
            num = cv2.GaussianBlur(residual, (0, 0), sigma)
            mix = np.clip(den * 3, 0, 1)[..., None]
            offset = offset * (1 - mix) + mix * num / np.maximum(den[..., None], 0.001)
        return base + cv2.resize(offset, (w, h), interpolation=cv2.INTER_CUBIC)
    wall_colour = continuation(valid & (row < seam0 - 9))
    table_colour = continuation(valid & (row > seam0 + 9))
    # Recover the width of the defocused corner from visible scanlines.
    for j in range(max(0, int(seam0) - 14), min(h, int(seam0) + 16)):
        direction = table_colour[j] - wall_colour[j]
        den = (direction * direction).sum(1)
        observed = ((smooth[j] - wall_colour[j]) * direction).sum(1) / np.maximum(1.0, den)
        keep = valid[j] & (den > 100)
        if keep.any():
            table[j] = np.clip(np.median(observed[keep]), 0, 1)
    table = cv2.GaussianBlur(table.astype(np.float32), (1, 7), 1.2)[..., None]
    fill = wall_colour * (1 - table) + table_colour * table
    restore = cv2.remap(np.clip(fill, 0, 255).astype('B'), X, (row - slope * (col - w / 2)).astype('f'), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Fill the occluded portions of the ink rings on the board. Their elliptical
    # outlines and reflectances were fitted in the fixed camera coordinates.
    offsets = (np.arange(3) + 0.5) / 3 - 0.5
    dx = np.tile(offsets, 3)
    dy = np.repeat(offsets, 3)
    for u, v, rx, ry, angle, amplitude, width in json.loads(Path(__file__).with_name('table.json').read_text()):
        x, y = (int(round(u)), int(round(v)))
        region = restore[y - 5:y + 6, x - 8:x + 9]
        if not np.any(erase[y - 5:y + 6, x - 8:x + 9]):
            continue
        yy, xx = np.mgrid[y - 5:y + 6, x - 8:x + 9]
        xx = xx[..., None] + dx - u
        yy = yy[..., None] + dy - v
        radial = np.sqrt((xx / rx) ** 2 + ((yy - angle * xx) / ry) ** 2)
        reduction = (amplitude * np.exp(-0.5 * ((radial - 1) / width) ** 2)).mean(2)
        region[:] = np.maximum(0, region - reduction[..., None])
    alpha = cv2.GaussianBlur(cv2.dilate(erase, np.ones((5, 5), 'B')).astype('f'), (0, 0), 1.0)[..., None]
    bg = (image * (1 - alpha) + restore * alpha).astype('B')
    return (bg, line)

def remap_room(bg, line, cam, height=FLOOR):
    row, col = np.indices((480, 640))
    uv = np.stack([col, row], axis=-1)
    rays = np.concatenate([(uv - cam.principal) / cam.f, np.ones((480, 640, 1))], axis=-1) @ cam.axes
    floor = np.array([0, 0, height])
    z = np.array([0, 0, 1])
    seam = np.array([[0, line[1]], [640, np.polyval(line, 640)]], float)
    ends = CAM.unproject(seam, floor, z)
    wall = ends[0]
    normal = np.cross(ends[1] - ends[0], z)
    normal = normal / np.linalg.norm(normal)

    def dist(p, n):
        denom = rays @ n
        return (p - cam.center) @ n / np.where(abs(denom) < 1e-09, 1e-09, denom)
    df = dist(floor, z)
    dw = dist(wall, normal)
    floor_hit = (df > 0) & ((dw <= 0) | (df < dw))
    p = cam.center + rays * np.where(floor_hit, df, dw)[..., None]
    src = CAM.project(p)
    x = np.clip(src[..., 0], 0, 639)
    sy = np.polyval(line, x)
    y = np.where(floor_hit, np.maximum(src[..., 1], sy + 15), np.minimum(src[..., 1], sy - 15))
    y = np.clip(y, 0, 479)
    warped = cv2.remap(bg, x.astype('f'), y.astype('f'), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Extend the slowly varying illumination of each plane beyond the input
    # field of view. Printed details are sampled only inside the source photo.
    grid_y, grid_x = np.mgrid[5:480:12, 5:640:12]
    photo = cv2.GaussianBlur(cv2.medianBlur(bg, 11), (0, 0), 10)
    u, v = src.transpose(2, 0, 1)

    def bounded(t, lo, hi, reach):
        return np.clip(t, lo, hi) + reach * np.tanh((t - np.clip(t, lo, hi)) / reach)

    def field(is_floor):
        side = (grid_y - np.polyval(line, grid_x)) * (1 if is_floor else -1) > 18
        gx = grid_x[side]
        gy = grid_y[side]
        values = photo[gy, gx].astype(float)
        design = np.column_stack((np.ones(len(gx)), (gx - 320) / 320, (gy - 300) / 240))
        coeff = np.linalg.lstsq(design, values, rcond=None)[0]
        for _ in range(2):
            distance = np.linalg.norm(values - design @ coeff, axis=1)
            keep = distance < max(2.0, np.percentile(distance, 83))
            coeff = np.linalg.lstsq(design[keep], values[keep], rcond=None)[0]
        xx = (bounded(u, 0, 639, 100) - 320) / 320
        yy = (bounded(v, 0, 479, 75) - 300) / 240
        return np.clip(coeff[0] + xx[..., None] * coeff[1] + yy[..., None] * coeff[2], np.percentile(values, 4, axis=0) - 4, np.percentile(values, 97, axis=0) + 4)
    smooth = np.where(floor_hit[..., None], field(True), field(False))
    border = np.minimum.reduce((u, 639 - u, v, 479 - v))
    front = CAM.view(p)[..., 2] > 0
    blend = np.clip(border / 48, 0, 1) * front
    blend = (blend * blend * (3 - 2 * blend))[..., None]
    combined = np.uint8(smooth * (1 - blend) + warped * blend)
    boundary = cv2.morphologyEx(floor_hit.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((9, 9), np.uint8))
    return np.where(boundary[..., None] > 0, cv2.GaussianBlur(combined, (9, 9), 1.7), combined)

def shadows(background, cam, groups, ground=FLOOR, reflected_colors=None):
    # Project each occluder onto the table along the fitted area-light direction.
    light = np.array([-0.528, -0.216])
    shadow = np.zeros((240, 320), dtype=np.float32)
    contact = np.zeros_like(shadow)
    layers = [np.zeros_like(shadow) for _ in range(3)]
    heights = [[] for _ in layers]
    scales = [[] for _ in layers]
    for k, points in enumerate(groups):
        z = np.maximum(0.0, points[:, 2] - ground)
        projected = np.c_[points[:, :2] - z[:, None] * light, np.full(len(points), ground)]
        uv = np.rint(np.clip(cam.project(projected) / 2, -3000, 3000)).astype(np.int32)
        layer = 2 if k < 5 else 1 if k == 5 else 0
        cv2.fillConvexPoly(layers[layer], cv2.convexHull(uv), 1.0)
        heights[layer].append(z.mean())
        scales[layer].append(cam.f / max(160.0, cam.view(projected.mean(0))[2]))
        if k == 5 and z.min() < 26:
            low = points[z < z.min() + 4].copy()
            low[:, 2] = ground
            footprint = cv2.convexHull(np.rint(np.clip(cam.project(low) / 2, -3000, 3000)).astype(np.int32))
            cv2.fillConvexPoly(contact, footprint, 0.18 * np.exp(-z.min() / 8))
    for layer, z, scale, opacity in zip(layers, heights, scales, [0.176, 0.255, 0.255]):
        sigma = max(0.65, (6.6 + 0.062 * np.mean(z)) * np.mean(scale) / 2.6)
        np.maximum(shadow, cv2.GaussianBlur(layer, (0, 0), sigma) * opacity, out=shadow)
    shadow += cv2.GaussianBlur(contact, (0, 0), 1.45)
    result = background * (1.0 - cv2.resize(shadow, (640, 480))[..., None])
    rows = np.arange(240)[:, None]
    for k, points in enumerate(groups[6:]):
        gap = max(0.0, points[:, 2].min() - ground)
        if gap > 140:
            continue
        mirror = points.copy()
        mirror[:, 2] = 2 * ground - mirror[:, 2]
        footprint = points.copy()
        footprint[:, 2] = ground
        ground_center = footprint.mean(axis=0)
        direction = cam.center - ground_center
        incidence = np.clip(direction[2] / np.linalg.norm(direction), 0.0, 1.0)
        fresnel = 0.04 + 0.96 * (1.0 - incidence) ** 5
        uv = np.rint(np.clip(cam.project(mirror) / 2, -3000, 3000)).astype(np.int32)
        reflection = np.zeros_like(shadow)
        cv2.fillConvexPoly(reflection, cv2.convexHull(uv), 1.0)
        scale = cam.f / max(160.0, cam.view(ground_center)[2])
        roughness = max(0.65, (4.99 + 0.18 * gap) * scale / 2)
        reflection = cv2.GaussianBlur(reflection, (0, 0), roughness)
        front_edge = cam.project(footprint)[:, 1].max() / 2
        depth = np.clip((rows - front_edge) / max(2.0, np.ptp(uv[:, 1]) * 0.55), 0.0, 1.5)
        strength = (0.089 + 0.674 * fresnel) * np.exp(-0.614 * depth - gap / 44)
        alpha = cv2.resize((reflection * strength).astype('f'), (640, 480))[..., None]
        color = reflected_colors[k] if reflected_colors is not None else [2, 3, 142] if k == 0 else [16, 18, 20]
        result = result * (1 - alpha) + color * alpha
    return np.uint8(result)
