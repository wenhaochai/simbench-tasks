"""Scene description (MJCF): xArm7 look, LEAP hand with torque-limited joints, table, cardboard box."""
import numpy as np
from scipy.spatial.transform import Rotation as R
ARM=[((0,0,.267),(0,0,0)),((0,0,0),(-90,0,0)),((0,-.293,0),(90,0,0)),((.0525,0,0),(90,0,0)),((.0775,-.3425,0),(90,0,0)),((0,0,0),(90,0,0)),((.076,.097,0),(-90,0,0))]
BASE_Z=.12
h=np.pi/2
def E(r,p,y): return R.from_euler('xyz',[r,p,y])
def quat(r): q=r.as_quat(); return '%.8f %.8f %.8f %.8f'%(q[3],q[0],q[1],q[2])
def v(a): return ' '.join('%.6f'%x for x in np.atleast_1d(a))
FB=[(-.007,.023,-.0187),(-.0071,-.0224,-.0187),(-.00709,-.0678,-.0187)]
def finger(b): return [(b,E(h,h,0)),((-.0122,.0381,.0145),E(-h,0,h)),((.015,.0143,-.013),E(h,-h,0)),((0,-.0361,.0002),E(0,0,0))]
THUMB=[((-.0693,-.0012,-.0216),E(0,h,0)),((0,.0143,-.013),E(h,-h,0)),((0,.0145,-.017),E(-h,0,0)),((0,.0466,.0002),E(0,0,np.pi))]
CHAIN=[finger(b) for b in FB]+[THUMB]
# column of `fingers` that drives each joint in chain order (mcp flexion, mcp side, pip, dip)
COL=[[1,0,2,3],[5,4,6,7],[9,8,10,11],[12,13,14,15]]
RANGE=[[(-.314,2.23),(-1.047,1.047),(-.506,1.885),(-.366,2.042)]]*3+[[(-.349,2.094),(-.349,2.094),(-.47,2.443),(-1.34,1.88)]]
def mount_rot(P): return R.from_rotvec(P['mount'][3:6])*R.from_matrix(np.diag([1.,-1,-1]))

def link_geoms(P,f,j):
    """(type,size,pos,extra,material,friction) of link j of finger f in its joint frame"""
    b='type="box" size="%s" pos="%s"'
    if f<3:
        if j==0: return [(b%(v([.0135,.021,.017]),v([-.004,.018,.0145])),'mblack')]
        if j==1: return [(b%(v([.012,.017,.0115]),v([.004,.0,-.0135])),'mblack')]
        if j==2: return [(b%(v([.011,.0195,.0165]),v([0,-.0175,.0145])),'mblack'),(b%(v([.0115,.007,.0125]),v([0,-.034,.0145])),'mgrey')]
        L=P['tip_len']; r=P['tip_r']
        return [(b%(v([.0105,.008,.0125]),v([0,-.006,.0145])),'mblack'),('type="capsule" size="%.4f" fromto="0 -.014 .0145 0 %.4f .0145"'%(r,-L),'mtip')]
    if j==0: return [(b%(v([.011,.012,.016]),v([0,.008,-.013])),'mblack')]
    if j==1: return [(b%(v([.012,.015,.0115]),v([0,.004,-.0125])),'mblack')]
    if j==2: return [(b%(v([.011,.024,.0165]),v([0,.023,-.0145])),'mblack')]
    L=P['thumb_len']; r=P['tip_r']
    return [(b%(v([.0105,.012,.0125]),v([0,-.010,-.0145])),'mblack'),('type="capsule" size="%.4f" fromto="0 -.022 -.0145 0 %.4f -.0145"'%(r,-L),'mtip')]

def hand_xml(P,phys):
    s='<geom type="box" size=".049 .058 .017" pos="-.052 -.022 -.019" material="mblack" class="hand"/>'
    s+='<geom type="box" size=".04 .05 .012" pos="-.062 -.024 .006" material="mdark" class="hand"/>'
    s+='<geom type="box" size=".018 .016 .016" pos="-.078 .034 -.016" material="mdark" class="hand"/>'
    for f in range(4):
        t=''
        for j in range(4):
            p,r=CHAIN[f][j]
            s+=f'<body name="l{f}{j}" pos="{v(p)}" quat="{quat(r)}"><inertial pos="0 0 0" mass=".035" diaginertia="2e-5 2e-5 2e-5"/>'
            s+=f'<joint name="j{f}{j}" axis="0 0 -1" range="{RANGE[f][j][0]} {RANGE[f][j][1]}" class="hj"/>'
            for g,m in link_geoms(P,f,j): s+=f'<geom {g} material="{m}" class="{"tip" if m=="mtip" else "hand"}"/>'
        s+='</body>'*4
    return s

def arm_xml():
    """visual arm: simple solids around the joint frames"""
    c=lambda a,b,r,m='mwhite':f'<geom type="capsule" fromto="{v(a)} {v(b)}" size="{r}" material="{m}" class="vis"/>'
    y=lambda a,b,r,m='mwhite':f'<geom type="cylinder" fromto="{v(a)} {v(b)}" size="{r}" material="{m}" class="vis"/>'
    G=[ # geoms by link; each joint housing sits beside the axis of the link before it
     y((0,0,-.10),(0,0,-.055),.050,'msilver')+c((0,0,-.06),(0,0,0),.049)+c((0,0,0),(0,.02,0),.049)+y((0,.02,0),(0,.05,0),.049)+y((0,.05,0),(0,.058,0),.0475,'msilver'),
     y((0,0,.058),(0,0,.075),.049)+c((0,0,.07),(0,0,.085),.049)+c((0,0,.085),(0,-.07,.08),.047)+c((0,-.07,.08),(0,-.13,.03),.046)+c((0,-.13,.03),(0,-.165,0),.046)+y((0,-.165,0),(0,-.205,0),.046)+y((0,-.205,0),(0,-.232,0),.0475,'msilver'),
     y((0,0,-.061),(0,0,-.03),.048)+c((0,0,-.03),(0,0,0),.048)+c((0,0,0),(.0525,0,0),.049)+y((.0525,0,0),(.0525,-.05,0),.049)+y((.0525,-.05,0),(.0525,-.058,0),.0475,'msilver'),
     y((0,0,.058),(0,0,.075),.049)+c((0,0,.07),(0,0,.085),.049)+c((0,0,.085),(.055,-.02,.06),.047)+c((.055,-.02,.06),(.0775,-.05,0),.046)+y((.0775,-.05,0),(.0775,-.082,0),.046)+y((.0775,-.082,0),(.0775,-.108,0),.0465,'msilver'),
     y((0,0,-.234),(0,0,-.19),.045)+c((0,0,-.2),(0,.035,-.15),.044)+c((0,.035,-.15),(0,.075,-.09),.043)+c((0,.075,-.09),(0,.085,0),.045)+y((0,.09,0),(0,.058,0),.046)+y((0,.058,0),(0,.050,0),.0445,'msilver'),
     y((0,0,-.05),(0,0,0),.046)+c((0,0,0),(0,0,.005),.046)+c((0,0,0),(.05,-.005,0),.045)+c((.05,-.005,0),(.076,.01,0),.0445)+y((.076,.01,0),(.076,.044,0),.0445),
     y((0,0,-.053),(0,0,-.027),.0457,'msilver')+y((0,0,-.0265),(0,0,0),.0445,'msilver')+f'<geom type="box" size=".012 .014 .008" pos="0.0 .05 -.015" material="msilver" class="vis"/>']
    s=f'<body name="base" pos="0 0 {BASE_Z}"><geom type="cylinder" fromto="0 0 0 0 0 .165" size=".051" material="msilver" class="vis"/><geom type="cylinder" fromto="0 0 0 0 0 .03" size=".062" material="msilver" class="vis"/><geom type="box" size=".075 .078 .005" pos="0 0 -.004" material="mplate" class="vis"/>'
    for i,(p,e) in enumerate(ARM):
        s+=f'<body name="a{i}" pos="{v(p)}" quat="{quat(R.from_euler("xyz",e,degrees=True))}"><joint name="q{i}" axis="0 0 1"/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>{G[i]}'
    return s,'</body>'*8

HEAD='''<mujoco><compiler angle="radian" autolimits="true"/>
<option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="{impr}" iterations="60" noslip_iterations="4"/>
<size memory="64M"/>
<statistic extent="1.1" center=".35 0 .3"/><visual><global offwidth="640" offheight="480"/><quality shadowsize="4096" offsamples="4"/><map znear="0.02" zfar="12"/><headlight ambient=".42 .42 .42" diffuse=".28 .28 .28" specular="0 0 0"/></visual>
<default><default class="hj"><joint damping="{jdamp}" armature="{armature}" frictionloss="{jfric}"/></default>
<default class="vis"><geom contype="0" conaffinity="0" group="1"/></default>
<default class="hand"><geom contype="2" conaffinity="1" friction="{mu_hand} .003 .0001" solref="{tc} 1" condim="4" group="1"/></default>
<default class="tip"><geom contype="2" conaffinity="1" friction="{mu_tip} .008 .0001" solref="{tc} 1" condim="4" group="1" priority="1"/></default></default>
<asset><material name="mwhite" rgba=".93 .93 .94 1" specular=".25" shininess=".4"/><material name="mtip" rgba=".95 .93 .88 1" specular=".1"/><material name="mblack" rgba=".10 .10 .11 1" specular=".35" shininess=".4"/><material name="mdark" rgba=".13 .13 .14 1" specular=".2"/><material name="mplate" rgba=".34 .34 .36 1" specular=".3"/><material name="mgrey" rgba=".16 .16 .17 1"/><material name="msilver" rgba=".66 .67 .69 1" specular=".5" shininess=".6"/>{assets}</asset>'''

def build(P,visual=False,assets='',world='',boxgeom=None):
    M=mount_rot(P); d=np.array(P['dims'])/2
    a={k:P[k] for k in ('dt','jdamp','armature','mu_hand','mu_tip')}; a.update(impr=P.get('impratio',10),tc=P['boxtc'],jfric=P.get('jfric',0.),assets=assets)
    s=HEAD.format(**a)+'<worldbody>'
    zt=P['table_z']; tz=.02
    if not visual:
        s+=f'<geom name="table" type="box" size="1.2 1.2 {tz}" pos="0 0 {zt-tz}" friction="{P["mu_table"]} .005 .0001" solref="{P["boxtc"]} 1" condim="4" contype="1" conaffinity="1"/>'
        s+=f'<body name="target" mocap="true"/>'
        s+=f'<body name="palm"><freejoint/><inertial pos="0 0 0" mass="20" diaginertia=".2 .2 .2"/>'
        s+=f'<body name="palmf" pos="{v(P["mount"][:3])}" quat="{quat(M)}">'+hand_xml(P,True)+'</body></body>'
    else:
        x,e=arm_xml(); s+=x+f'<body name="palmf" pos="{v(P["mount"][:3])}" quat="{quat(M)}">'+hand_xml(P,False)+'</body>'+e+world
    m=P['mass']; I=m/3*np.array([d[1]**2+d[2]**2,d[0]**2+d[2]**2,d[0]**2+d[1]**2])*P.get('inertia_k',1.35) # hollow shell: larger than solid
    s+=f'<body name="box"><freejoint/><inertial pos="{v(np.array(P["com"]))}" mass="{m}" diaginertia="{v(I)}"/>'
    s+=(boxgeom or f'<geom name="box" type="box" size="{v(d)}" friction="{P["mu_box"] if "mu_box" in P else min(P["mu_hand"],P["mu_table"])} .003 .0001" solref="{P["boxtc"]} 1" condim="4" contype="1" conaffinity="3" rgba=".62 .49 .38 1"/>')+'</body></worldbody>'
    if not visual:
        s+=f'<equality><weld body1="palm" body2="target" solref=".004 1" solimp=".99 .999 .001"/></equality><actuator>'
        for f in range(4):
            for j in range(4): s+=f'<position joint="j{f}{j}" kp="{P["kp"]}" kv="{P["kv"]}" forcerange="-{P["fmax"]} {P["fmax"]}"/>'
        s+='</actuator><contact>'
        s+='</contact>'
    return s+'</mujoco>'
