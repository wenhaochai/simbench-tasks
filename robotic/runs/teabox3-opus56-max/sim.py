"""python sim.py IN OUT [--render] : simulate the tea box scene from the first frame and the recorded robot motion."""
import os, sys
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
cv2.setNumThreads(1)
import scene, physics

def main():
    src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    first = cv2.imread(os.path.join(src, 'first.png')); mask = cv2.imread(os.path.join(src, 'mask_door.png'), 0); r = np.load(os.path.join(src, 'robot.npz'))
    t, J, G = r['t'].astype(float), r['joints'].astype(float), r['gripper'].astype(float)
    pose, err = scene.fit_pose(first, mask)                       # only the start state comes from the image
    run = physics.simulate(t, J, G, pose)                         # one run of the contact simulation
    Jq, Gq = scene.interp_joints(t, J, G, t); arm = scene.arm_frames(Jq, Gq); cam = scene.Camera.real()
    np.savez_compressed(os.path.join(out, 'masks.npz'), door=np.array([scene.door_mask(cam, run, f, arm) for f in range(len(t))]))
    print('box start pose', np.round(pose, 4), 'fit error', round(float(err), 3), 'final door angle', round(float(np.degrees(run['phi'][-1])), 1), 'deg')
    if '--render' in sys.argv:
        import draw; draw.render(first, mask, run, arm, t, out)

if __name__ == '__main__': main()
