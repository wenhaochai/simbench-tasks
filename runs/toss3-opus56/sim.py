"""python sim.py IN OUT [--render]   Physics: MuJoCo. Drawing: geom.py / draw.py (software rasteriser, CPU)."""
import sys, os, json
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MUJOCO_GL','disable')
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);sys.dont_write_bytecode=True
import numpy as np, cv2, mujoco
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot
import geom as G

DIRS=np.linspace(0,2*np.pi,32,endpoint=False);DIRS=np.stack([np.cos(DIRS),np.sin(DIRS)],1)
C8=np.array([[a,b,c] for a in(-1,1) for b in(-1,1) for c in(-1,1)])/2.
CF=np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])

def load_params(): return json.load(open(HERE+'/params.json'))
def camera(P):
    x=P['cam'];return G.Cam(Rot.from_rotvec(x[1:4]).as_matrix(),np.array(x[4:7]),x[0]*1000)

# ---------- start state from the first frame ----------
def cube_pts(s,z0,p):
    c,n=np.cos(p[2]),np.sin(p[2]);X=C8*s
    return np.stack([p[0]+c*X[:,0]-n*X[:,1],p[1]+n*X[:,0]+c*X[:,1],z0+s/2+X[:,2]],1)
def to_table(cam,uv,z):
    d=cam.M.T@np.array([(uv[0]-cam.W/2)/cam.f,(uv[1]-cam.H/2)/cam.f,1.]);o=-cam.M.T@cam.t
    return o+d*(z-o[2])/d[2]
def fit_cube(cam,mask,s,z0):
    """pose (x,y,yaw) of a cube of side s lying on the table whose outline matches the mask"""
    ys,xs=np.nonzero(mask);q=np.stack([xs,ys],1).astype(float);sp=(q@DIRS.T).max(0);w=np.ones(32)
    H,W=mask.shape
    if xs.max()>=W-2: w*=DIRS[:,0]<.1
    if xs.min()<=1: w*=DIRS[:,0]>-.1
    if ys.max()>=H-2: w*=DIRS[:,1]<.1
    c=to_table(cam,q.mean(0),z0+s/2);best=None
    for y in np.arange(4)*np.pi/8:
        r=least_squares(lambda p:((cam.px(cube_pts(s,z0,p))[:,:2]@DIRS.T).max(0)-sp)*w,[c[0],c[1],y],x_scale=[.01,.01,.3])
        if best is None or r.cost<best.cost: best=r
    return best.x,best.cost
def find_black(img,cam):
    """dark compact blob on the table = the black cube, or None"""
    m=(img.max(2)<75).astype(np.uint8);m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5)))
    n,l,st,_=cv2.connectedComponentsWithStats(m);best=None
    for i in range(1,n):
        x,y,w,h,a=st[i]
        if a<250 or y+h<330 or w>140 or h>140 or a<.55*w*h or x<170: continue
        if best is None or a>best[0]: best=(a,l==i)
    return None if best is None else best[1]

# ---------- physics ----------
def model_xml(P,red,black):
    zc,dx,dy,hw=[v/1000 for v in P['geom']];z0=P['z0'];s=P['s'];f=lambda *v:' '.join('%.6g'%a for a in v)
    q=lambda M:(lambda r:f(r[3],r[0],r[1],r[2]))(Rot.from_matrix(M).as_quat())
    fr=P['mu_f'];cf=f'friction="{fr} {P["tors"]} {P["roll"]}" solref="{P["tcf"]} 1" solimp="0.95 0.99 0.0005" condim="6" priority="2"'
    def bar(a,b,th,side,h=hw,z=zc):   # box whose contact face runs a->b (x,y in m); body lies on "side" (+1/-1 in x)
        a,b=np.array(a),np.array(b);d=b-a;L=np.linalg.norm(d);d/=L;n=np.array([-d[1],d[0]]);n*=np.sign(n[0])*side
        c=(a+b)/2+n*th/2;ang=np.arctan2(n[1],n[0])
        return f'<geom type="box" size="{f(th/2,L/2,h)}" pos="{f(c[0],c[1],z)}" euler="0 0 {ang:.6g}" {cf}/>'
    pad=P['pad'];p2=P['pad2']
    fixed=bar((.005+dx-pad,-.036+dy),(.0055+dx-pad,-.070+dy),.009,1)+bar((.0055+dx-pad,-.070+dy),(.0050+dx-pad,-.0995+dy),.006,1)+bar((.0050+dx-pad,-.0995+dy),(.0080+dx-pad,-.1030+dy),.004,1)+\
          f'<geom type="box" size=".016 .014 .015" pos="{f(-.015+dx,-.022+dy,zc)}" {cf}/>'
    mov=bar((.004+p2,-.024),(.004+p2,-.062),.012,-1)+bar((.0045+p2,-.062),(.0060+p2,-.0805),.006,-1)+bar((.0060+p2,-.0805),(.0030+p2,-.0830),.004,-1)
    body='';end=''
    for i,(o,q0,a) in enumerate(G.CH):
        body+=f'<body pos="{f(*o)}" quat="{q(q0)}"><inertial pos="0 0 0" mass=".1" diaginertia="1e-4 1e-4 1e-4"/><joint name="j{i}" axis="{f(*a)}" armature="1000"/>';end+='</body>'
    body+=fixed+f'<body pos="{f(*G.PIV)}"><inertial pos="0 -.03 0" mass=".03" diaginertia="2e-5 2e-5 2e-5"/><joint name="jaw" axis="0 0 -1" armature=".0008"/>{mov}</body>'+end
    ct=f'friction="{P["mu_t"]} {P["tors"]} {P["roll"]}" solref="{P["tc"]} {P["dr"]}" solimp="0.95 0.99 0.0005"'
    cube=lambda n,p,sz,m:f'<body name="{n}" pos="{f(p[0],p[1],z0+sz/2)}" euler="0 0 {p[2]:.6g}"><freejoint/><geom type="box" size="{f(sz/2,sz/2,sz/2)}" mass="{m}" condim="4" {ct}/></body>'
    return f'''<mujoco><compiler angle="radian"/><option timestep="0.001" integrator="implicitfast" cone="elliptic" impratio="10" iterations="60" noslip_iterations="4"/>
<worldbody><geom type="plane" size="3 3 .1" pos="0 0 {z0}" condim="4" {ct}/>{body}
{cube('red',red,s,P['mass'])}{'' if black is None else cube('black',black,P['sb'],P['mass']*(P['sb']/s)**3)}</worldbody></mujoco>'''
def robot_track(P,t,joints,grip):
    """continuous robot motion from the recorded samples"""
    Q=np.radians(joints)*G.SIGN+np.array(P['off']);g=P['ja']*grip+P['jb']
    Y=np.column_stack([Q,g])
    if P['smooth']>0: Y=gaussian_filter1d(Y,P['smooth'],axis=0,mode='nearest')
    f=PchipInterpolator(t,Y,axis=0);d=f.derivative();lo,hi=t[0],t[-1]
    return (lambda s:f(np.clip(s,lo,hi))),(lambda s:d(s) if lo<s<hi else np.zeros(6))
def simulate(P,t,joints,grip,red,black,sub=1):
    """one forward run; returns poses at sub samples per frame: jaw angles, red (p,R), black (p,R), robot Q"""
    m=mujoco.MjModel.from_xml_string(model_xml(P,red,black));d=mujoco.MjData(m)
    m.geom_contype[:]=1;m.geom_conaffinity[:]=1
    f,df=robot_track(P,t,joints,grip);h=m.opt.timestep;ir=m.body('red').id;ib=None if black is None else m.body('black').id
    T=(t[:,None]+(np.arange(sub)/sub/30.)[None]).ravel()+P['lag'];T=np.maximum(T,T[0]);n0=T[0]
    N=int(np.ceil((T[-1]-n0)/h))+2;ts=n0+np.arange(N+1)*h
    lo,hi=t[0],t[-1];tc=np.clip(ts,lo,hi);F=np.array(f(tc));DF=np.gradient(F,h,axis=0)
    d.qpos[:6]=F[0];d.qpos[5]=max(F[0,5],-.12);mujoco.mj_forward(m,d)
    out=[];k=0
    for i in range(N+1):
        while k<len(T) and ts[i]>=T[k]-h/2:
            out.append((F[i,:5].copy(),d.qpos[5],d.xpos[ir].copy(),d.xmat[ir].reshape(3,3).copy(),None if ib is None else (d.xpos[ib].copy(),d.xmat[ib].reshape(3,3).copy())));k+=1
        if k>=len(T): break
        # arm: prescribed joint motion.  jaw: servo = spring-damper towards the recorded angle minus a constant squeeze
        d.qpos[:5]=F[i,:5];d.qvel[:5]=DF[i,:5]
        u=P['kp']*(F[i,5]-P['sq']-d.qpos[5])+P['kd']*(DF[i,5]-d.qvel[5]);d.qfrc_applied[5]=np.clip(u,-P['fmax'],P['fmax'])
        d.qfrc_applied[:5]=0
        mujoco.mj_step(m,d)
    while len(out)<len(T): out.append(out[-1])
    return out

# ---------- masks ----------
def robot_items(P,PT,Q,jaw):
    o=G.fk(Q,jaw);return [(c,V@o[b][0].T+o[b][1],F,1) for b,c,V,F in PT]
def cube_item(p,R,s,i,col=(0,0,200)): return (col,(C8*s)@R.T+p,CF,i)
def mask(P,cam,PT,st):
    it=robot_items(P,PT,st[0],st[1])+[cube_item(st[2],st[3],P['s'],2)]
    if st[4] is not None: it.append(cube_item(*st[4],P['sb'],3))
    return G.raster(cam,it,shade=False)[1]==2
def start_state(P,cam,img,mk):
    red,_=fit_cube(cam,mk,P['s'],P['z0']);b=find_black(img,cam)
    return red,(None if b is None else fit_cube(cam,b,P['sb'],P['z0'])[0])
def main():
    I,O=sys.argv[1:3];os.makedirs(O,exist_ok=True);P=load_params();cam=camera(P);PT=G.parts(*P['geom'])
    img=cv2.imread(I+'/first.png');mk=cv2.imread(I+'/mask_cube.png',0)>127;z=np.load(I+'/robot.npz');t=z['t']
    red,black=start_state(P,cam,img,mk);SUB=8
    run=simulate(P,t,z['joints'],z['gripper'],red,black,SUB)
    np.savez_compressed(O+'/masks.npz',cube=np.array([mask(P,cam,PT,s) for s in run[::SUB]]))
    if '--render' in sys.argv:
        import draw;draw.render(P,cam,PT,img,mk,run,SUB,O)
if __name__=='__main__': main()
