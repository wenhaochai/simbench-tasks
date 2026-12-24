"""python sim.py IN OUT [--render]  -  see NOTES.md"""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
sys.dont_write_bytecode=True
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,cv2
cv2.setNumThreads(1)
import scene,render
def main():
    a=[x for x in sys.argv[1:] if not x.startswith('--')]; IN,OUT=a[:2]; os.makedirs(OUT,exist_ok=True)
    img=cv2.imread(f'{IN}/first.png'); mask=cv2.imread(f'{IN}/mask_ball.png',0); rob=dict(np.load(f'{IN}/robot.npz'))
    o=scene.simulate(rob,scene.find_ball(mask),scene.find_racket(img))      # one run, first frame to last
    np.savez_compressed(f'{OUT}/masks.npz',ball=render.masks(o))
    if '--render' in sys.argv:
        import video
        video.camera_video(f'{OUT}/camera.mp4',o,img); video.novel_video(f'{OUT}/novel.mp4',o,img)
if __name__=='__main__': main()
