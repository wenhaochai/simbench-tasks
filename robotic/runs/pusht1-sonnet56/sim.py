"""python sim.py IN OUT [--render]"""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '1')
sys.dont_write_bytecode = True
import numpy as np, cv2
cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import scene
from physics import simulate

# parameter and initial-pose spread of the small ensemble (hedges against near-miss contacts)
SPREAD = dict(c=.002, mu=.0125, r=.00015, ox=.0004, oy=.0004, com=.0005, lag=.003, comx=.0005)
MEMBERS = 32

def block_motion(pose0, tip, dt):
    """Median trajectory of an ensemble of quasi-static simulations; member 0 is the nominal one."""
    rng = np.random.default_rng(0); runs = []
    for i in range(MEMBERS):
        k = float(i > 0)
        p = {key: val + k*SPREAD[key]*rng.normal() for key, val in scene.PARAMS.items()}
        p0 = pose0 + k*rng.normal(0, 1, 3)*[.0004, .0004, .002]
        runs.append(simulate(p0, tip, p, scene.GEOM, dt=dt))
    runs = np.array(runs)
    pose = np.median(runs, 0)
    # angles: median of the deviation from the circular mean
    mean = np.angle(np.exp(1j*runs[..., 2]).mean(0))
    pose[:, 2] = mean + np.median(np.angle(np.exp(1j*(runs[..., 2] - mean))), 0)
    pose[0] = pose0
    return pose

def write_video(path, frames, size):
    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(path, size, fps=10, pix_fmt_in='bgr24', macro_block_size=1,
                                    output_params=['-threads', '1', '-crf', '18'], ffmpeg_log_level='error')
    w.send(None)
    for f in frames: w.send(np.ascontiguousarray(f))
    w.close()

def render_videos(out, first, mask_T, tip, poses):
    import render as R
    from robot import joint_path, robot_faces
    qs = joint_path(tip)
    faces = [robot_faces(q, xy) for q, xy in zip(qs, tip)]
    cam = R.View(scene.CAM, (320, 240))
    # recorded view: background from the first frame, robot and block removed
    m = np.zeros((720, 960), np.uint8)
    for P, _, _ in faces[0]: cam.poly(m, P, 255)
    m = (cv2.resize(m, (320, 240), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)*255
    plate = cv2.imread(os.path.join(HERE, 'plate.png'))
    bg = R.clean_background(first, mask_T, m, plate)
    nc, size = R.novel_camera(); novel = R.View(nc, size)
    env = R.environment(novel)
    def frames(view, base, size):
        for F, pose in zip(faces, poses):
            img = R.shadows(base.copy(), view, F, pose)
            view.paint(img, F, R.block_faces(pose))
            yield R.downscale(img, size)
    write_video(os.path.join(out, 'camera.mp4'), frames(cam, R.upscale(bg), (320, 240)), (320, 240))
    write_video(os.path.join(out, 'novel.mp4'), frames(novel, env, size), size)

def main():
    args = [a for a in sys.argv[1:] if a != '--render']
    inp, out = args
    os.makedirs(out, exist_ok=True)
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mask_T = cv2.imread(os.path.join(inp, 'mask_T.png'), 0)
    robot = np.load(os.path.join(inp, 'robot.npz'))
    t, tip = robot['t'].astype(float), robot['tip'].astype(float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.1
    pose0 = scene.initial_pose(mask_T, first)
    poses = block_motion(pose0, tip, dt)
    T = np.array([scene.coverage(p) > 0.5 for p in poses])
    np.savez_compressed(os.path.join(out, 'masks.npz'), T=T)
    if '--render' in sys.argv:
        render_videos(out, first, mask_T, tip, poses)

if __name__ == '__main__':
    main()
