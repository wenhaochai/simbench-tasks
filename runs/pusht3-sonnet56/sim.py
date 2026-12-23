"""python sim.py IN OUT [--render]"""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geom, physics
cv2.setNumThreads(1)

def main(src, out, do_render):
    here = os.path.dirname(os.path.abspath(__file__))
    P = json.load(open(os.path.join(here, 'params.json')))
    cam = geom.Camera(P['camera'][:3], P['camera'][3:6], P['camera'][6])
    dim, table_z, phys = np.array(P['dim']), P['table_z'], P['physics']
    r = np.load(os.path.join(src, 'robot.npz'))
    t, tip = r['t'].astype(float), r['tip'].astype(float)
    mask = cv2.imread(os.path.join(src, 'mask_T.png'), cv2.IMREAD_GRAYSCALE) > 127
    pose0 = geom.fit_pose(cam, dim, mask, table_z)          # start state from the first frame
    path = physics.resample(t, tip)[1]
    poses = physics.simulate(dim, [phys], [pose0], [path], [t])[0]
    masks = np.array([geom.silhouette(cam, dim, q, table_z) >= 0.5 for q in poses])
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, 'masks.npz'), T=masks)
    if do_render:
        import render
        first = cv2.imread(os.path.join(src, 'first.png'))[..., ::-1]
        render.render(out, cam, dim, table_z, tip, poses, first)

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--render']
    main(args[0], args[1], '--render' in sys.argv[1:])
