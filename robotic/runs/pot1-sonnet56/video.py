"""camera.mp4 and novel.mp4. Only the first frame is used as texture; everything that moves is rendered."""
import numpy as np, cv2, imageio_ffmpeg
import scene as sc

SIZE, S = 448, 2


def write(path, frames):
    w = imageio_ffmpeg.write_frames(path, (SIZE, SIZE), fps=5, quality=8, macro_block_size=1)
    w.send(None)
    for f in frames:
        w.send(np.ascontiguousarray(f))
    w.close()


def pot_colors(first, mask):
    pix = first[mask].astype(float)
    if len(pix) < 30:
        return sc.POT_COLORS
    warm = pix[:, 0] - pix[:, 2]
    body, band = pix[warm < -10], pix[warm > 10]
    c = dict(sc.POT_COLORS)
    if len(body) > 10:
        c['body'] = tuple(np.median(body, 0) * 0.98)
    if len(band) > 10:
        c['band'] = tuple(np.median(band, 0))
    # the renderer shades surfaces to about 0.85 of their base colour
    return {k: tuple(np.minimum(np.array(v, float) * 1.12, 255)) for k, v in c.items()}


def clean_plate(first, mask, state, rot, off, cam):
    """The first frame with the pot and the hand painted out.
    A hidden pixel gets the colour that the same model surface has where the photo shows it."""
    r = sc.Raster(cam, 1)
    r.add(sc.gripper_mesh(state[0, :3], rot, off, arm=False))
    hole = ((r.ids > 0) | mask).astype(np.uint8)
    hole = cv2.dilate(hole, np.ones((5, 5), np.uint8)) > 0
    model = sc.Raster(cam, 1)
    model.add(sc.static_mesh())
    key = np.round(model.col).astype(int) @ np.array([1000000, 1000, 1])
    out = cv2.inpaint(first, hole.astype(np.uint8), 4, cv2.INPAINT_TELEA)
    for k in np.unique(key[hole]):
        same = (key == k) & ~hole
        same = cv2.erode(same.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if same.sum() > 25:
            near = hole & (key == k)
            dist = cv2.distanceTransform((~near).astype(np.uint8), cv2.DIST_L2, 3)
            local = same & (dist < 18)
            out[near] = np.median(first[local if local.sum() > 25 else same], 0)
    soft = cv2.GaussianBlur(out, (3, 3), 0.8)
    out[hole] = soft[hole]
    return out


def shadow(img, cam, pos):
    """Soft contact shadow on whatever lies below the pot."""
    x0, x1, y0, y1 = sc.SINK
    inside = x0 < pos[0] < x1 and y0 < pos[1] < y1
    z = sc.H_SINK if inside else sc.H_COUNTER
    height = pos[2] - z
    if height < -0.05:
        return img
    pts = sc.ring(sc.POT['rt'] * 1.05, 0.0, 40) + [pos[0] + 0.12, pos[1] + 0.08, z]
    uv = cam.project(pts)[0] * SIZE / 224
    m = np.zeros((SIZE, SIZE), np.float32)
    cv2.fillConvexPoly(m, uv.astype(np.int32), 1.0, cv2.LINE_AA)
    if inside:
        o = np.zeros_like(m)
        x = cam.project(np.array([[x0, y0, sc.H_COUNTER], [x1, y0, sc.H_COUNTER], [x1, y1, sc.H_COUNTER], [x0, y1, sc.H_COUNTER]]))[0]
        cv2.fillConvexPoly(o, (x * SIZE / 224).astype(np.int32), 1.0)
        m *= o
    m = cv2.GaussianBlur(m, (0, 0), 4) * 0.3 / (1 + 0.5 * max(height, 0))
    return img * (1 - m[..., None])


def composite(base, static, dynamic):
    r = static.copy()
    r.add(dynamic)
    moving = r.ids != sc.ID_STATIC
    moving &= r.ids > 0
    out = base.copy()
    col = cv2.resize(np.clip(r.col * moving[..., None], 0, 255), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    a = cv2.resize(moving.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)[..., None]
    return np.clip(out * (1 - a) + col, 0, 255).astype(np.uint8)


def textured_static(view, rec, plate):
    """The kitchen from a new viewpoint, textured by projecting the first frame onto the geometry."""
    mesh = sc.static_mesh()
    rv = sc.Raster(view, S)
    rv.add(mesh)
    ro = sc.Raster(rec, 4)
    ro.add(mesh)
    n = 224 * S
    vv, uu = np.nonzero(rv.ids)
    z = 1.0 / rv.iz[vv, uu]
    q = np.stack([((uu + 0.5) / S - 112) / view.f * z, ((vv + 0.5) / S - 112) / view.f * z, z], 1)
    X = (q - view.t) @ view.R
    uv, zo = rec.project(X)
    ui, vi = np.floor(uv[:, 0] * 4).astype(int), np.floor(uv[:, 1] * 4).astype(int)
    ok = (ui >= 0) & (ui < 896) & (vi >= 0) & (vi < 896) & (zo > 0)
    ok[ok] = 1.0 / np.maximum(ro.iz[vi[ok], ui[ok]], 1e-9) > zo[ok] - 0.12
    ok &= X[:, 2] > sc.H_COUNTER - 4.7                     # the floor keeps its flat colour
    ok &= ~((X[:, 1] > 4.4) & (np.abs(X[:, 0] - 4) > 6))
    big = cv2.resize(plate, (896, 896), interpolation=cv2.INTER_CUBIC)
    col = rv.col.copy()
    col[vv[ok], uu[ok]] = big[vi[ok], ui[ok]]
    col[rv.ids == 0] = (44, 55, 62)
    base = cv2.resize(col, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    assert rv.col.shape[0] == n
    return rv, base


def render(inp, outdir, state, poses, finger_off):
    first = cv2.imread(f'{inp}/first.png')[:, :, ::-1].copy()
    mask = cv2.imread(f'{inp}/mask_pot.png', 0) > 127
    rec = sc.Camera.recorded()
    rots = sc.gripper_rotations(state)
    colors = pot_colors(first, mask)
    plate = clean_plate(first, mask, state, rots[0], finger_off(state[0, 6]), rec)

    centre = np.array([3.5, 2.5, 1.2])
    az, el = np.radians(30), np.radians(40)
    eye = centre + 13.0 * np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    novel = sc.Camera.look_at(eye, centre, 370)

    static_rec = sc.Raster(rec, S)
    static_rec.add(sc.static_mesh())
    base_rec = cv2.resize(plate, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    static_nov, base_nov = textured_static(novel, rec, plate)

    for cam, static, base, name in ((rec, static_rec, base_rec, 'camera'), (novel, static_nov, base_nov, 'novel')):
        frames = []
        for i, (p, rot) in enumerate(poses):
            dyn = sc.pot_mesh(p, rot.as_matrix(), colors) + sc.gripper_mesh(state[i, :3], rots[i], finger_off(state[i, 6]))
            frames.append(composite(shadow(base, cam, p), static, dyn))
        write(f'{outdir}/{name}.mp4', frames)
