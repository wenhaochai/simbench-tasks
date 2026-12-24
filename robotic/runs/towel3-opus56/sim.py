"""python sim.py IN OUT [--render]"""
import sys,os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,cv2;cv2.setNumThreads(1)
from model import simulate,CAM
from render import view_mask,Renderer,novel_cam
def main():
    IN,OUT=[a for a in sys.argv[1:] if not a.startswith('--')][:2];os.makedirs(OUT,exist_ok=True)
    first=cv2.imread(IN+'/first.png');mask=cv2.imread(IN+'/mask_towel.png',0);rob=dict(np.load(IN+'/robot.npz'))
    x=simulate(rob,mask)                                  # one run, first frame to last
    m=np.array([view_mask(CAM,x[k],rob,k) for k in range(len(x))])
    np.savez_compressed(OUT+'/masks.npz',towel=m)
    if '--render' in sys.argv:
        import imageio_ffmpeg
        R=Renderer(first,mask,rob,x)
        for name,cam in (('camera',CAM),('novel',novel_cam())):
            w=imageio_ffmpeg.write_frames(f'{OUT}/{name}.mp4',(640,480),pix_fmt_in='bgr24',fps=10,codec='libx264',quality=8,macro_block_size=16);w.send(None)
            for k in range(len(x)):w.send(np.ascontiguousarray(R.frame(cam,x[k],k)).tobytes())
            w.close()
if __name__=='__main__':main()
