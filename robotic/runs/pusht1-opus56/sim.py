import os
for k in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(k,'1')
import sys,json,numpy as np,cv2
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);cv2.setNumThreads(1)
from geom import mask,fit_pose
from push import simulate
def main():
    a=[x for x in sys.argv[1:] if not x.startswith('--')];IN,OUT=a[:2];os.makedirs(OUT,exist_ok=True)
    P=json.load(open(os.path.join(HERE,'params.json')));c=np.array(P['camera']);s=np.array(P['block'])
    r=np.load(os.path.join(IN,'robot.npz'));t=r['t'].astype(float);tip=r['tip'].astype(float)
    m=cv2.imread(os.path.join(IN,'mask_T.png'),0)>127
    p0=fit_pose(c,s,m);O=simulate(s,p0,t,tip,P['push'],20)
    M=np.array([mask(c,s,p) for p in O],bool)
    np.savez_compressed(os.path.join(OUT,'masks.npz'),T=M)
    if '--render' not in sys.argv:return
    import imageio_ffmpeg
    from render import plate,block_colour,CameraView,NovelView
    f=cv2.imread(os.path.join(IN,'first.png'))[...,::-1];pl=plate(f,m,c,s,p0,tip[0]);col=block_colour(f,m)
    for name,V in(('camera',CameraView),('novel',NovelView)):
        v=V(pl,c,s,col)
        w=imageio_ffmpeg.write_frames(os.path.join(OUT,name+'.mp4'),(320,240),fps=10,codec='libx264',macro_block_size=1,output_params=['-crf','14','-threads','1'],pix_fmt_out='yuv420p');w.send(None)
        for q,p in zip(tip,O):w.send(np.ascontiguousarray(np.round(v(q,p)).astype(np.uint8)))
        w.close()
main()
