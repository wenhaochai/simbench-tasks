"""python sim.py IN OUT [--render]   -- see NOTES.md"""
import os, sys, time
T0 = time.monotonic()
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from params import P, RINGS
from scene import Camera, raster
from start import fit_cube, find_black, cube_verts
from physics import simulate
from masks import cube_masks
cv2.setNumThreads(1)


def camera(p): return Camera(cv2.Rodrigues(np.array(p['rvec'], float))[0], p['tvec'], p['f'], p['k1'])


def robot_mask(cam, p, L, size=(480, 640)):
    from shapes import robot_parts
    ids = np.zeros(size, np.uint8); zb = np.zeros(size)
    for ln, V, F, _ in robot_parts(p['vis_w'], p['vis_z']):
        R, T = L[ln]; uv, z = cam.project(V @ R[0].T + T[0])
        if z.min() > .03: raster(uv, z, F, zb, ids, 1)
    return ids > 0


def start_state(cam, p, first, mask, rob):
    """Poses of the cubes in the first frame (standing on the table)."""
    from physics import Motion
    rm = robot_mask(cam, p, Motion(rob, p)(np.asarray(rob['t'][:1], float) - p['lag']))
    red, _ = fit_cube(cam, mask, [p['red']] * 3, p['table'], cv2.dilate(rm.astype(np.uint8), np.ones((5, 5))) > 0)
    bm = find_black(first, rm); black = None if bm is None else fit_cube(cam, bm, p['black'], p['table'], cv2.dilate(mask.astype(np.uint8), np.ones((5, 5))) > 0)[0]
    return red, black, rm, bm


def video(path, frames):
    import imageio_ffmpeg
    w = None
    for f in frames:
        if w is None:
            w = imageio_ffmpeg.write_frames(path, (f.shape[1], f.shape[0]), pix_fmt_in='bgr24', fps=30, codec='libx264', quality=None, output_params=['-crf', '16', '-preset', 'veryfast', '-threads', '1'], macro_block_size=8); w.send(None)
        w.send(np.ascontiguousarray(f))
    w.close()


def frames(sc, cam, bg, n, J, until):
    """All frames of one view. If the computer is too slow to be ready at `until` (s), fewer sub-steps are drawn per frame."""
    ks = list(range(len(J))); t = time.monotonic(); done = 0
    for i in range(n):
        yield sc.frame(cam, bg, i, J, ks); done += 1; now = time.monotonic()
        if done >= 5 and len(ks) > 1 and now - T0 + (now - t) / done * (n - i - 1) > until: ks = ks[1::3]; t = now; done = 0


def main(inp, out, render):
    os.makedirs(out, exist_ok=True); p = dict(P); cam = camera(p)
    rob = {k: v for k, v in np.load(os.path.join(inp, 'robot.npz')).items()}
    first = cv2.imread(os.path.join(inp, 'first.png')); mask = cv2.imread(os.path.join(inp, 'mask_cube.png'), 0) > 127
    red, black, rm, bm = start_state(cam, p, first, mask, rob)
    sub = 9 if render else 1
    res = simulate(rob, p, red, black, 1); np.savez_compressed(os.path.join(out, 'masks.npz'), cube=cube_masks(cam, res, p))
    if not render: return
    from render import Scene, plate, novel_background
    res = simulate(rob, p, red, black, sub); n = len(res['t']); sc = Scene(p, res); h = p['table']; J = np.array([[(k * 4 % 9 + .5) / 9 - .5, (k * 7 % 9 + .5) / 9 - .5] for k in range(sub)]) * .9   # sub pixel offsets: smooth edges
    rings = cam.on_plane(np.array(RINGS, float), h)[:, :2]; pl = plate(first, rm, [m for m in (mask, bm) if m is not None], cam, rings, h)
    video(os.path.join(out, 'camera.mp4'), frames(sc, cam, pl, n, J, 230))
    nc = Camera.look(p['novel_eye'], p['novel_at'], p['novel_f']); bg = novel_background(nc, cam, pl, rings, h, sc.wall())
    video(os.path.join(out, 'novel.mp4'), frames(sc, nc, bg, n, J, 450))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], '--render' in sys.argv[3:])
