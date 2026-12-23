"""python sim.py IN OUT [--render]"""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import physics, render

cv2.setNumThreads(1)
P = json.load(open(os.path.join(HERE, 'params.json')))

def simulate(P, inp):
    robot = dict(np.load(os.path.join(inp, 'robot.npz')))
    mask = cv2.imread(os.path.join(inp, 'mask_cups.png'), 0) > 127
    cups = render.fit_cups(P, mask)
    states = physics.run(P, cups, robot)
    return robot, states

def main():
    inp, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    robot, states = simulate(P, inp)
    masks = np.stack([render.cup_mask(P, q, s) for q, s in zip(robot['joints'], states)])
    np.savez_compressed(os.path.join(out, 'masks.npz'), cups=masks)
    if '--render' in sys.argv:
        import video
        video.write(P, inp, out, robot, states)

if __name__ == '__main__':
    main()
