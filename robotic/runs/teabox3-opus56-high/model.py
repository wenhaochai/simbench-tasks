"""Scene model: calibrated camera, arm kinematics (joint angles -> MuJoCo joint positions) and the MJCF of the scene."""
import json, os
import numpy as np, mujoco
HERE = os.path.dirname(os.path.abspath(__file__)); D = np.pi/180
CAL = json.load(open(os.path.join(HERE, 'calib.json')))
PHYS = json.load(open(os.path.join(HERE, 'phys.json')))

def rx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def quat(R): q=np.zeros(4); mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel()); return q
def fs(v): return ' '.join(f'{x:.7g}' for x in np.ravel(v))

class Calib:
    """Everything is in metres. 'arm frame' = frame of the calibration, 'world' = table plane z=0, z up."""
    def __init__(s, ph=PHYS):
        p=s.p=CAL['arm']; s.h=CAL['hand']; b=CAL['box']; lam=s.lam=ph['lam']
        fw=np.array([np.cos(p['el'])*np.cos(p['az']),np.cos(p['el'])*np.sin(p['az']),np.sin(p['el'])])
        r=np.array([np.sin(p['az']),-np.cos(p['az']),0]); d=np.cross(fw,r); c,q=np.cos(p['ro']),np.sin(p['ro'])
        Rc=np.array([[c,-q,0],[q,c,0],[0,0,1]])@np.stack([r,d,fw]); cc=np.array([p['cx'],p['cy'],p['cz']])
        n=np.array([b['nx'],b['ny'],1.]); n/=np.linalg.norm(n)
        o=cc+lam*(np.array([0,0,b['zt']])-cc); o=o+n*0
        o=np.array([0,0,o@n/n[2]])                      # table point on the arm's z axis
        e=np.array([1.,0,0]); e-=n*(e@n); e/=np.linalg.norm(e)
        s.Rw=np.stack([e,np.cross(n,e),n]); s.o=o       # x_world = Rw (x_arm - o)
        s.cam_R=Rc@s.Rw.T; s.cam_c=s.Rw@(cc-o); s.f=p['f']; s.k1=p['k1']; s.cc_arm=cc
        s.dim={k:b[k]*lam for k in('W','H','t','vd1','vd2','vp','np','fn','l0','l1','td','ga','gb','blue_n','tb')}
    def project(s, X, R=None, c=None, f=None, dist=True):
        R=s.cam_R if R is None else R; c=s.cam_c if c is None else c; f=f or s.f
        q=(np.asarray(X)-c)@R.T; z=q[...,2]; x=q[...,:2]/np.maximum(z,1e-4)[...,None]
        if dist: x=x*(1+s.k1*np.minimum((x**2).sum(-1,keepdims=True),.6))
        return np.concatenate([x*f+np.array([320,240.]), z[...,None]], -1)
    def old_pose(s, st):
        """box pose fitted at unit scale in the arm frame -> x, y, yaw in the world"""
        b=CAL['box']; o=np.array([st[0],st[1],b['zt']-(b['nx']*st[0]+b['ny']*st[1])]); o=s.cc_arm+s.lam*(o-s.cc_arm)
        w=s.Rw@(o-s.o); u=s.Rw@np.array([np.cos(st[2]),np.sin(st[2]),0]); return w[0],w[1],np.arctan2(u[1],u[0])
    def joints(s, J, G):
        """recorded degrees -> hinge angles (rad) of the MuJoCo chain; the sine terms are encoder non-linearity"""
        p,h=s.p,s.h; J=np.asarray(J,float); a=J*D
        q0=J[:,0]*p['sp']+p['A0']*np.sin(a[:,0])+p['B0']*np.cos(a[:,0])
        q1=90+(J[:,1]-90)*p['s1']+p['A1']*np.sin(a[:,1])+p['B1']*np.cos(a[:,1])
        q2=J[:,2]*p['s2']+p['A2']*np.sin(a[:,2])+p['B2']*np.cos(a[:,2])
        t0=p['spz']*q0*D+p['pan0']; a1=-(q1*D-p['o1']); a1=a1+p['sag1']*np.sin(a1); a2=a1+q2*D-p['o2']; a2=a2+p['sag2']*np.sin(a2)
        q3=J[:,3]+p['A3']*np.sin(a[:,3])+p['B3']*np.cos(a[:,3]); q4=J[:,4]+p['A4']*np.sin(a[:,4])+p['B4']*(np.cos(a[:,4])-1)
        return np.stack([t0,a1,a2-a1,q3*D-h['o4'],h['s5']*(q4*D-h['o5']),h['kg']*np.asarray(G)*D],1)

def box_R(yaw):
    u=np.array([np.cos(yaw),np.sin(yaw),0]); v=np.array([0,0,1.]); return np.stack([u,v,np.cross(u,v)],1)

# finger hulls in the hand / jaw frame (mm), fitted to their silhouettes in the videos; x = closing direction, z = along the finger
_F=json.load(open(os.path.join(HERE,'fingers.json'))); F_POLY,M_POLY=_F['F'],_F['M']
def hull_pts(P): return np.array(P)/1000.

def strap_mesh(cal, ph):
    """rest shape of the strap loop in the door frame (u, l along the door, n outward): teardrop, both ends in the door top"""
    n1,n2=ph['s_n'],ph['s_m']; L,h=ph['s_len'],ph['s_h']; Ld=cal.dim['l1']; fn=cal.dim['fn']
    t=np.linspace(0,1,400); x=L*np.sin(np.pi*t)**.9; 
    y=h/2*np.sin(2*np.pi*t)*(np.sin(np.pi*t))**.6*1.15
    P=np.stack([x,y],1); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; q=np.linspace(0,s[-1],n1)
    P=np.stack([np.interp(q,s,P[:,0]),np.interp(q,s,P[:,1])],1)
    c,sn=np.cos(ph['s_droop']),np.sin(ph['s_droop']); w=np.linspace(-1,1,n1)
    n=P[:,0]*c+P[:,1]*sn; l=-P[:,0]*sn+P[:,1]*c
    l=l+Ld-.0020-.0010*w; n=n+fn+.0008
    uc=cal.dim['W']/2+ph['s_u']; us=np.linspace(-ph['s_w']/2,ph['s_w']/2,n2)
    V=np.array([(uc+u,l[i],n[i]) for i in range(n1) for u in us])
    E=[]
    for i in range(n1-1):
        for j in range(n2-1):
            a=i*n2+j; b=a+1; c_=a+n2; d=c_+1
            E+= [(a,c_,b),(b,c_,d)] if (i+j)%2 else [(a,c_,d),(a,d,b)]
    pin=[j for j in range(2*n2)]+[(n1-2)*n2+j for j in range(2*n2)]      # both ends are clamped in the door
    return V,np.array(E),pin

def mjcf(cal, pose, ph=PHYS):
    d=cal.dim; W,H,t=d['W'],d['H'],d['t']; DB=ph['depth']; p,h=cal.p,cal.h
    x,y,yaw=pose[:3]; Rb=box_R(yaw)
    def bx(c,s,rgba='.7 .55 .4 1',extra=''): return f'<geom class="obj" type="box" pos="{fs(c)}" size="{fs(np.array(s)/2)}" {extra}/>'
    r=t
    box=[bx((W/2,H-t/2,-DB/2),(W,t,DB)),bx((t/2,H/2,-DB/2),(t,H-2*t,DB)),bx((W-t/2,H/2,-DB/2),(t,H-2*t,DB)),
         bx((W/2,(d['vd1']+d['vd2'])/2,-DB/2),(W-2*t,d['vd2']-d['vd1'],DB)),bx((W/2,(t+d['vd1'])/2,-.006),(W-2*t,d['vd1']-t,.006))]
    foot=[f'<geom class="foot" type="sphere" size=".003" pos="{fs((u,.003,n))}"/>' for u in(.004,W-.004) for n in(-.004,-DB+.004)]
    mb=ph['m_box']; Ib=[mb*(H*H+DB*DB)/12*1.2,mb*(W*W+DB*DB)/12*1.2,mb*(W*W+H*H)/12*1.2]
    md=ph['m_door']; Ld,td=d['l1']-d['l0'],d['td']; Id=[md*(Ld*Ld+ph['door_b']**2*2)/12*1.2,md*W*W/12,md*(W*W+Ld*Ld)/12]
    V,E,pin=strap_mesh(cal,ph)
    mn=ph['s_mass']/len(V); nodes=[]; names=' '.join(f's{i}' for i in range(len(V)))
    for i,q in enumerate(V):       # strap nodes: free point masses with a small contact sphere; the clamped rows are part of the door
        if i in pin: nodes.append(f'<body name="s{i}" pos="{fs(q)}"/>')
        else: nodes.append(f'<body name="s{i}" pos="{fs(q)}"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/><geom class="strap" type="sphere" size="{ph["s_rad"]}" mass="{mn:.6g}"/></body>')
    base=cal.Rw@(np.array([p['bx'],p['by'],0])-cal.o); Rbase=cal.Rw@rx(p['tx'])@ry(p['ty'])
    def J(n,ax,pos=(0,0,0)): return f'<joint name="{n}" type="hinge" axis="{fs(ax)}" pos="{fs(pos)}" armature="{ph["armature"]}" limited="false"/>'
    ine='<inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>'
    hv=lambda q:fs(hull_pts(q))
    return f'''<mujoco><compiler angle="radian" autolimits="false" boundmass="1e-7" boundinertia="1e-10"/>
<option timestep="{ph['dt']}" integrator="discrete" solver="Newton" iterations="{ph['iters']}" tolerance="1e-9" cone="elliptic" impratio="{ph['impratio']}"/>
<size memory="200M"/>
<default><default class="obj"><geom contype="2" conaffinity="5" mass="0" friction="{ph['mu_obj']} .003 .0001" solref=".006 1"/></default>
<default class="foot"><geom contype="8" conaffinity="8" mass="0" friction="{ph['mu_table']} .002 .0001" condim="4" solref=".006 1" solimp="{ph['f_imp']}"/></default>
<default class="strap"><geom contype="4" conaffinity="3" friction="{ph['mu_grip']} .003 .0001" solref="{ph['c_ref']} 1" solimp="{ph['c_imp']}" condim="4"/></default>
<default class="hand"><geom contype="1" conaffinity="6" mass="0" friction="{ph['mu_grip']} .003 .0001" solref="{ph['c_ref']} 1" solimp="{ph['c_imp']}" condim="4" priority="1"/></default></default>
<asset><mesh name="fF" vertex="{hv(F_POLY)}"/><mesh name="fM" vertex="{hv(M_POLY)}"/></asset>
<worldbody>
<geom name="table" type="plane" size="2 2 .1" contype="8" conaffinity="8" friction="{ph['mu_table']} .002 .0001" condim="4" solref=".006 1" solimp="{ph['f_imp']}"/>
<body name="base" pos="{fs(base)}" quat="{fs(quat(Rbase))}">
 <body name="pan" gravcomp="1">{ine}{J('j0',(0,0,1))}
  <body name="upper" gravcomp="1" pos="{fs((p['a0'],0,p['h']))}">{ine}{J('j1',(0,1,0))}
   <body name="fore" gravcomp="1" pos="{fs((0,0,p['L1']))}">{ine}{J('j2',(0,1,0))}
    <body name="wrist" gravcomp="1" pos="{fs((0,0,p['L2']))}">{ine}{J('j3',(0,1,0))}
     <body name="hand" gravcomp="1" pos="{fs(rx(h['ox'])@np.array([h['hx'],h['hy'],0]))}" quat="{fs(quat(rx(h['ox'])))}">{ine}{J('j4',(0,0,1))}
      <geom class="hand" type="mesh" mesh="fF" name="gF"/>
      <body name="jaw" gravcomp="1">{ine}{J('j5',h['ax'],h['P'])}<geom class="hand" type="mesh" mesh="fM" name="gM"/></body>
     </body></body></body></body></body></body>
<body name="box" pos="{fs((x,y,0))}" quat="{fs(quat(Rb))}"><freejoint name="boxfree"/>
 <inertial pos="{fs((W/2+ph['com_u'],ph['com_v'],-ph['com_n']))}" mass="{mb}" diaginertia="{fs(Ib)}"/>
 {''.join(box)}{''.join(foot)}
 <body name="door" pos="{fs((0,d['vp'],d['np']))}"><joint name="hinge" type="hinge" axis="1 0 0" range="0 {ph['th_max']}" limited="true" damping="{ph['h_damp']}" frictionloss="{ph['h_fric']}" solreflimit=".01 {ph['stop_damp']}" solreffriction=".004 1" solimpfriction=".9995 .9999 .001 .5 2"/>
  <inertial pos="{fs((W/2,ph['door_l'],-ph['door_b']))}" mass="{md}" diaginertia="{fs(Id)}"/>
  {bx(((W+d['ga']-d['gb'])/2,(d['l0']+d['l1'])/2,d['fn']-td/2),(W-2*t-d['ga']-d['gb'],Ld,td))}
  {''.join(nodes)}
 </body></body>
</worldbody>
<deformable><flex name="strap" dim="2" radius=".0005" body="{names}" element="{' '.join(str(i) for i in E.ravel())}">
 <elasticity young="{ph['s_E']}" poisson=".3" thickness="{ph['s_th']}" elastic2d="bend" damping="{ph['s_damp']}"/>
 <contact contype="0" conaffinity="0" selfcollide="none"/></flex></deformable>
<equality><flex flex="strap" solref=".003 1" solimp=".99 .9999 .001 .5 2"/></equality>
</mujoco>'''
