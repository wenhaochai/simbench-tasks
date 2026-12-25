"""python sim.py IN OUT [--render]   Rope / SO-100 scene simulator. See NOTES.md."""
import os, sys
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time
import numpy as np, cv2
cv2.setNumThreads(1)
from geom import HERE, joint_angles, H, W
import ropefit, physics, masks

def main():
    t0 = time.time(); a = [x for x in sys.argv[1:] if not x.startswith('--')]; src, out = a[0], a[1]; os.makedirs(out, exist_ok=True)
    G = json.load(open(os.path.join(HERE, 'rope.json'))); P = json.load(open(os.path.join(HERE, 'params.json')))
    first = cv2.imread(os.path.join(src, 'first.png')); mask = cv2.imread(os.path.join(src, 'mask_rope.png'), 0)
    rob = np.load(os.path.join(src, 'robot.npz')); t = rob['t'] - rob['t'][0]; q = joint_angles(rob['joints'], rob['gripper'])
    # 1. start state: rope pose from the first picture
    p, err, O = ropefit.fit(first, mask, G); print(f'start pose fitted, {err:.2f} px, {time.time() - t0:.0f} s', flush=True)
    p, e0, e1 = ropefit.refine(p, G, P, q[0], O); print(f'at rest on the table {e0:.2f} -> {e1:.2f} px, {time.time() - t0:.0f} s', flush=True)
    X, g = ropefit.chain(p, G, P.get('nseg', physics.DEF['nseg'])); c, B = ropefit.bead_pose(p, G)
    # 2. one forward simulation of the whole recording
    states = physics.Sim(X, g, P, c, B, t, q).run(); print(f'simulated, {time.time() - t0:.0f} s', flush=True)
    # 3. what the camera sees
    M = np.stack([masks.frame_mask(*s, G) for s in states]); assert M.shape == (len(t), H, W)
    np.savez_compressed(os.path.join(out, 'masks.npz'), rope=M); print(f'masks written, {time.time() - t0:.0f} s', flush=True)
    if '--render' in sys.argv:
        import render
        render.render_all(out, first, mask, states, G); print(f'videos written, {time.time() - t0:.0f} s', flush=True)

if __name__ == '__main__': main()
