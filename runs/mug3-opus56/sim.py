"""python sim.py IN OUT [--render]   -- see NOTES.md"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,time,numpy as np,cv2,mujoco
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import geom as G, raster
from start import mug_start,tree_start
from scipy.interpolate import PchipInterpolator
cv2.setNumThreads(1)
P=dict(mug_mass=.10,mu_finger=1.2,mu_mat=.6,mu_tree=.25,k_finger=3000.,d_finger=60.,f_max=40.,dt=.0005,pad_t=.006,pad_hw=.010,center=.0085,cy=-.009,tilt=.06,glag=1.,solref=.004)

def quat(R): q=np.zeros(4);mujoco.mju_mat2Quat(q,np.asarray(R,float).ravel());return q
S=lambda v:' '.join(f'{x:.7g}' for x in np.ravel(v))
def model(mug,tree,p):
    m=G.MUG;t=G.TREE;geoms=[]
    # mug: shell of thin boxes, floor disc, handle bars
    N=24;w=m['wall'];tilt=np.arctan2(m['Rt']-m['Rb'],m['H']);dens=[]
    mg='class="mug"'
    for i in range(N):
        a=2*np.pi*i/N;r=(m['Rt']+m['Rb'])/2-w/2;Rz=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
        Ry=np.array([[np.cos(tilt),0,np.sin(tilt)],[0,1,0],[-np.sin(tilt),0,np.cos(tilt)]])
        geoms.append(f'<geom {mg} type="box" size="{w/2} {r*np.tan(np.pi/N)*1.02} {m["H"]/2-.001}" pos="{S(Rz@[r,0,m["H"]/2+.001])}" quat="{S(quat(Rz@Ry))}"/>')
    geoms.append(f'<geom {mg} type="cylinder" size="{m["Rb"]-.004} .0015" pos="0 0 .0015"/>')
    for a,b,th in G.mug_handle()[0]:
        a=np.array(a);b=np.array(b);d=(b-a)/np.linalg.norm(b-a);c=(a+b)/2
        R=np.array([[d[0],0,-d[1]],[0,1,0],[d[1],0,d[0]]])
        geoms.append(f'<geom {mg} type="box" size="{np.linalg.norm(b-a)/2+.0005} {m["w"]/2} {th/2}" pos="{c[0]} 0 {c[1]}" quat="{S(quat(R))}"/>')
    tg=f'<geom class="tree" type="box" size="{t["a"]/2} {t["a"]/2} {t["th"]/2}" pos="0 0 {t["th"]/2}"/><geom class="tree" type="box" size="{t["tw"]/2} {t["tw"]/2} {t["top"]/2}" pos="0 0 {t["top"]/2}"/>'
    for a,b in G.branches(): tg+=f'<geom class="tree" type="capsule" size="{t["r"]}" fromto="{S(a)} {S(b-(b-a)/np.linalg.norm(b-a)*t["r"]*.7)}"/>'
    arm='';end=''
    al=0;a=0;d=0
    for i,(ai,di,ali) in enumerate(G.DH):
        R=np.array([[1,0,0],[0,np.cos(al),-np.sin(al)],[0,np.sin(al),np.cos(al)]])
        # DH: T = Rz(q) Tz(d) Tx(a) Rx(alpha); the next joint body sits at (a,0,d) turned by alpha
        arm+=f'<body name="a{i+1}" pos="{a} 0 {d}" quat="{S(quat(R))}" gravcomp="1"><joint name="j{i+1}" axis="0 0 1" armature="1000"/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>';end+='</body>'
        a,d,al=ai,di,ali
    f=G.FINGER;hand=f'<body name="hand" pos="0 0 {d}" gravcomp="1"><geom class="arm" type="box" pos="{S((np.array(G.BODY["lo"])+G.BODY["hi"])/2)}" size="{S((np.array(G.BODY["hi"])-G.BODY["lo"])/2)}"/>'
    z0,z1=f['prof'][0][1],f['prof'][1][1];pt=p['pad_t'];tl=p['tilt'];wx=[x for x,z in f['prof']]
    mesh=''
    for n,s in (('f1',1),('f2',-1)):
        mesh+=f'<mesh name="{n}" vertex="{S([[s*x+tl*(z-.2),y,z] for x,z in f["prof"][2:]+[(.002,z0),(.002,z1)] for y in (-f["hw"],f["hw"])])}"/>'
        mesh+=f'<mesh name="w{n}" vertex="{S([[s*max(x,.002),y,z] for x,z in G.WHITE["prof"] for y in (-G.WHITE["hw"],G.WHITE["hw"])])}"/>'
        hand+=f'''<body name="{n}" gravcomp="1"><joint name="{n}" type="slide" axis="{s} 0 0" ref="{-s*p['center']}" armature=".05"/><inertial pos="0 0 .15" mass=".1" diaginertia=".001 .001 .001"/>
        <geom class="finger" type="box" size="{pt/2} {p['pad_hw']} {(z1-z0)/2}" pos="{s*pt/2+tl*((z0+z1)/2-.2)} {p['cy']} {(z0+z1)/2}" quat="{np.cos(tl/2)} 0 {np.sin(tl/2)} 0"/><geom class="finger" type="mesh" mesh="{n}"/><geom class="arm" type="mesh" mesh="w{n}"/></body>'''
    x=f'''<mujoco><compiler angle="radian" autolimits="true" inertiafromgeom="auto"/><option timestep="{p['dt']}" cone="elliptic" impratio="10" integrator="implicitfast" noslip_iterations="3" iterations="30"/>
<size memory="64M"/>
<default><geom solref="{p['solref']} 1" solimp=".95 .99 .0005"/>
<default class="mug"><geom contype="1" conaffinity="0" density="0" priority="0" friction=".3 .002 .00005" condim="4"/></default>
<default class="tree"><geom contype="0" conaffinity="1" friction="{p['mu_tree']} .001 .00005" priority="1" condim="4"/></default>
<default class="finger"><geom contype="0" conaffinity="1" friction="{p['mu_finger']} .005 .0001" priority="2" condim="4"/></default>
<default class="arm"><geom contype="0" conaffinity="1" friction=".3 .001 .0001" condim="3"/></default></default>
<asset>{mesh}</asset>
<worldbody><geom name="mat" type="plane" size="3 3 .1" pos="0 0 {G.Z0}" contype="0" conaffinity="1" friction="{p['mu_mat']} .003 .0001" priority="1" condim="4"/>
<body name="tree" pos="{tree[0]} {tree[1]} {G.Z0}" quat="{np.cos(tree[2]/2)} 0 0 {np.sin(tree[2]/2)}">{tg}</body>
{arm}{hand}</body>{end}
<body name="mug" pos="{mug[0]} {mug[1]} {G.Z0}" quat="{np.cos(mug[2]/2)} 0 0 {np.sin(mug[2]/2)}"><freejoint name="mug"/>
<inertial pos=".004 0 .042" mass="{p['mug_mass']}" diaginertia="{S(np.array([1.25,1.4,1.4])*1e-3*p['mug_mass'])}"/>{''.join(geoms)}</body>
</worldbody></mujoco>'''
    return mujoco.MjModel.from_xml_string(x)

def simulate(rob,mug,tree,p=P,log=None):
    """One forward run. The recorded joints drive the arm; the fingers are pulled to the recorded opening by a force-limited
    spring-damper; the mug is a free body that only feels gravity and contact. Returns body poses at the video times."""
    M=model(mug,tree,p);D=mujoco.MjData(M)
    t=rob['t'].astype(float);n=len(t);q=PchipInterpolator(t,rob['joints']);dq=q.derivative();g=PchipInterpolator(t,rob['gripper']/2);dg=g.derivative()
    lag=-G.LAG*np.median(np.diff(t));shot=t-lag
    qa=[M.joint(f'j{i+1}').qposadr[0] for i in range(6)];va=[M.joint(f'j{i+1}').dofadr[0] for i in range(6)]
    fq=[M.joint(k).qposadr[0] for k in ('f1','f2')];fv=[M.joint(k).dofadr[0] for k in ('f1','f2')]
    bodies=[M.body(i).name for i in range(1,M.nbody)];out=[]
    def grab():
        out.append({b:(D.xmat[M.body(b).id].reshape(3,3).copy(),D.xpos[M.body(b).id].copy()) for b in bodies})
    D.qpos[qa]=q(t[0]);D.qpos[fq]=g(t[0]);mujoco.mj_forward(M,D)
    T=t[0];dt=p['dt'];i=0
    steps=int(round((shot[-1]-t[0])/dt))
    ts=t[0]+np.arange(steps+2)*dt;tg=np.maximum(ts-p['glag']*np.median(np.diff(t)),t[0]);Q,DQ,GG,DG=q(ts),dq(ts),g(tg),dg(tg)
    while i<n and shot[i]<=t[0]: grab();i+=1
    for s in range(steps+1):
        D.qpos[qa]=Q[s];D.qvel[va]=DQ[s]
        f=p['k_finger']*(GG[s]-D.qpos[fq])+p['d_finger']*(DG[s]-D.qvel[fv])
        D.qfrc_applied[fv]=np.clip(f,-p['f_max'],p['f_max'])
        mujoco.mj_step(M,D)
        while i<n and shot[i]<=ts[s+1]+1e-9:
            D2=out;grab();i+=1
    while i<n: grab();i+=1
    return out

def world(L,pose):
    for b,name,V,T,c in L: R,p=pose[b];yield name,V@R.T+p,T,c
def mug_mask(L,pose):
    cam=raster.Cam(G.R_CAM,G.T_CAM,G.F);W=list(world(L,pose));z=np.zeros((360,640));ids=np.zeros((360,640),np.uint8)
    V=np.concatenate([v for n,v,_,_ in W if n in('mug','fill')]);Y=cam.cam(V);out=np.zeros((360,640),bool)
    if (Y[:,2]<.06).any(): return out
    q=cam.pix(Y);lo=np.floor(q.min(0)).astype(int)-1;hi=np.ceil(q.max(0)).astype(int)+2
    win=(max(lo[0],0),max(lo[1],0),min(hi[0],640),min(hi[1],360))
    if win[0]>=win[2] or win[1]>=win[3]: return out
    # branches in front of the mug and the handle opening are counted as mug, as in the given masks
    raster.draw(cam,[(v,t,c,1 if n in('mug','fill') else 2) for n,v,t,c in W if n in('mug','fill','arm','trunk')],z,ids,window=win)
    return ids==1

def main():
    t0=time.time();IN,OUT=sys.argv[1:3];os.makedirs(OUT,exist_ok=True)
    img=cv2.imread(IN+'/first.png');mask=cv2.imread(IN+'/mask_mug.png',0);r=np.load(IN+'/robot.npz');rob={k:r[k] for k in ('t','joints','gripper')}
    mug,c1=mug_start(mask);tree,c2,_=tree_start(img,mask);print('mug',mug.round(4),round(c1,2),'tree',tree.round(4),round(c2,2),f'{time.time()-t0:.1f}s')
    poses=simulate(rob,mug,tree);print(f'physics {time.time()-t0:.1f}s')
    L=G.drawables();np.savez_compressed(OUT+'/masks.npz',mug=np.array([mug_mask(L,p) for p in poses]));print(f'masks {time.time()-t0:.1f}s',flush=True)
    if '--render' in sys.argv:
        from render import render
        render(L,poses,img,mask,OUT,1/np.median(np.diff(rob['t'])));print(f'video {time.time()-t0:.1f}s')
if __name__=='__main__': main()
