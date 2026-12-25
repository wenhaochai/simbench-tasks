"""python sim.py IN OUT [--render]

IN:  first.png, mask_door.png, robot.npz        OUT: masks.npz (and camera.mp4, novel.mp4)

1. the box is placed on the table from the first frame           (init_state.py)
2. MuJoCo simulates the whole motion once, from the first frame  (core.py)
3. the states of that one run are drawn                          (world.py, video.py)
The fitted constants of the scene are in model.json.
"""
import os, sys, json, time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
sys.dont_write_bytecode = True
import numpy as np, cv2
cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from render import Cam
from core import rollout
from init_state import fit_pose
from world import base_shapes
import video


def main():
    args = [a for a in sys.argv[1:] if a != '--render']
    render = '--render' in sys.argv[1:]
    if len(args) != 2:
        sys.exit(__doc__)
    inp, out = args
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    with open(os.path.join(HERE, 'model.json')) as f:
        M = json.load(f)
    calib, geo, P = M['calib'], M['geo'], M['params']
    traj = dict(np.load(os.path.join(inp, 'robot.npz')))
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_door.png'), cv2.IMREAD_GRAYSCALE) > 127
    cam = Cam(calib['f'], calib['rv'], calib['tv'], calib['k1'])

    box_q, info = fit_pose(cam, geo, M['nominal_pose'], first, mask)
    print('box pose (x, y, yaw) %s, edge error %.1f px, door IoU %.3f' % (
        np.round(info['pose'], 3).tolist(), info['edge_error_px'], info['door_iou']))
    o = rollout(calib, geo, P, box_q, traj)
    if o['warnings']:
        print('warning: MuJoCo reported %d solver warnings' % o['warnings'])
    base = base_shapes(calib)
    N = len(traj['t'])
    masks = np.stack([video.door_mask(cam, M, o, k, base) for k in range(N)])
    np.savez_compressed(os.path.join(out, 'masks.npz'), door=masks)
    print('masks done, %.1f s; largest door angle %.0f deg' % (time.time() - t0, np.degrees(o['theta'].max())))
    if not render:
        return
    R = video.Renderer(M, o, first, base, ss=2)
    # smooth edges by supersampling, unless this machine is too slow to finish both videos in time
    if R.seconds_per_frame() * N * 1.9 > 420 - (time.time() - t0):
        R.set_supersampling(1)
    video.write_video(os.path.join(out, 'camera.mp4'), (R.camera_frame(k) for k in range(N)))
    print('camera.mp4 done, %.1f s' % (time.time() - t0))
    V = video.Novel(R)
    video.write_video(os.path.join(out, 'novel.mp4'), (V.frame(k) for k in range(N)))
    print('novel.mp4 done, %.1f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
