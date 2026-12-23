"""python sim.py IN OUT [--render]"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(v, '1')
import sys, numpy as np, cv2
cv2.setNumThreads(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import PAR, camera, start_pose, simulate
import render

def write(path, frames, fps=5):
    import imageio_ffmpeg
    h, w = frames[0].shape[:2]
    g = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec='libx264', macro_block_size=1, output_params=['-crf', '14', '-threads', '1'])
    g.send(None)
    for f in frames: g.send(np.ascontiguousarray(f[..., ::-1]))
    g.close()

def main(src, dst, movie):
    os.makedirs(dst, exist_ok=True)
    first = cv2.imread(os.path.join(src, 'first.png')); near = cv2.imread(os.path.join(src, 'mask_block.png'), 0)
    r = np.load(os.path.join(src, 'robot.npz')); t, state = r['t'].astype(float), r['state'].astype(float)
    cam = camera(PAR); run = simulate(t, state, start_pose(first, near), PAR)
    np.savez_compressed(os.path.join(dst, 'masks.npz'), block=np.array([render.block_mask(cam, PAR, p) for p in run]))
    if movie:
        st = render.Stage(first, near, cam, PAR, run[0])
        for name, c in (('camera', cam), ('novel', render.novel_camera(cam))):
            bg = st.background(c, 2*c['size']); write(os.path.join(dst, name+'.mp4'), [st.frame(c, p, 2, bg) for p in run])

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; main(a[0], a[1], '--render' in sys.argv)
