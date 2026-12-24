"""MuJoCo scene: prescribed arm, force-limited jaw, rope chain, loose hex nut, table."""
import numpy as np,mujoco
from scene import C,P,ZT,curve,nut_frame,knots,KC,R
F=lambda a:' '.join(f'{v:.6g}' for v in np.ravel(a))
CH=[('Rotation',(0,-.0452,.0165),(.707105,.707108,0,0),(0,1,0)),('Pitch',(0,.1025,.0306),(.707108,.707105,0,0),(1,0,0)),
('Elbow',(0,.11257,.028),(.707108,-.707105,0,0),(1,0,0)),('Wrist_Pitch',(0,.0052,.1349),(.707108,-.707105,0,0),(1,0,0)),('Wrist_Roll',(0,-.0601,0),(.707108,0,.707105,0),(0,1,0))]
W='.93 .92 .89 1';K='.05 .05 .055 1';G='.36 .52 .13 1'
def prism(poly,z0,z1):  # polygon in xy, z range may differ per vertex
    z0=np.broadcast_to(z0,len(poly));z1=np.broadcast_to(z1,len(poly))
    return F(np.r_[np.c_[poly,z0],np.c_[poly,z1]])
def box(c,h,col,cls='vis',extra=''): return f'<geom class="{cls}" type="box" pos="{F(c)}" size="{F(h)}" rgba="{col}" {extra}/>'
def cyl(a,b,r,col,cls='vis'): return f'<geom class="{cls}" type="cylinder" fromto="{F(a)} {F(b)}" size="{r}" rgba="{col}"/>'
# finger outlines in jaw coordinates (from the calibrated green stickers)
# fixed jaw: inner side has the larger... see NOTES; tip at y=-.112
def fingers(p):
    w=p['finger_w']
    b=p.get('pad',.0035);e=p.get('tip',.001);h=p.get('hook',0.)  # finger pads stand proud of the stickers
    FIX=np.array([[.0173-b+h,-.050],[.0119-b-h,-.104],[.0116-b-h,-.1100-e],[.0135-b/2,-.1125-e],[.0165,-.108],[.0318,-.056]])
    FIXD=np.array([[.0168,-.0545],[.0121,-.1065],[.0312,-.0592]])
    MOV=np.array([[-.0106-b+h,-.027],[-.0190-b-h,-.077],[-.0190-b-h,-.0830-e],[-.0190,-.0855-e],[-.0165,-.082],[.0045,-.030]])
    MOVD=np.array([[-.0110,-.0308],[-.0192,-.0789],[.0019,-.0335]])
    return w,FIX,FIXD,MOV,MOVD
def visuals():
    V=[[] for _ in range(6)]
    V[0]+=[box((0,.045,.0),(.022,.03,.026),W),cyl((-.03,.1025,.0306),(.03,.1025,.0306),.017,W),box((0,.085,.02),(.016,.018,.02),K)]
    V[1]+=[box((-.021,.056,.012),(.004,.066,.016),W),box((.021,.056,.012),(.004,.066,.016),W),box((0,.045,.012),(.017,.05,.012),W),cyl((-.026,.11257,.028),(.026,.11257,.028),.014,W),box((0,.105,.024),(.0165,.016,.018),K)]
    V[2]+=[box((-.021,.003,.066),(.004,.017,.072),W),box((.021,.003,.066),(.004,.017,.072),W),box((0,.003,.06),(.017,.014,.05),W),box((0,.004,.122),(.0165,.013,.02),K)]
    V[3]+=[box((0,-.026,0),(.0165,.0215,.013),K),box((0,-.022,.0165),(.021,.028,.0025),W),box((0,-.022,-.0165),(.021,.028,.0025),W),cyl((0,-.047,0),(0,-.0585,0),.017,W)]
    return V
def xml(q,p,tex=None,vis=True):
    w,FIX,FIXD,MOV,MOVD=fingers(p);tw=np.array([1.3,.8,.7,.7,.8,1.3]);wb=p.get('wback',0.);ks=p.get('kscale',1.);s,X=curve(q,p,p['N']);n=p['N'];l=p['L']/n;V=visuals()
    h='';t=''
    for i,(nm,pos,qt,ax) in enumerate(CH):
        h+=f'<body name="{nm}" pos="{F(pos)}" quat="{F(qt)}"><joint name="{nm}" axis="{F(ax)}" armature="1000" damping="0"/><inertial pos="0 0 0" mass=".1" diaginertia="1e-4 1e-4 1e-4"/>'+(''.join(V[i]) if i<4 else '')
        t+='</body>'
    # fixed jaw housing (visual) and finger (contact)
    h+=box((.020,-.026,0),(.0125,.026,.017),W)+box((-.004,-.004,0),(.0235,.004,.017),W)+box((-.010,-.022,0),(.019,.0135,.0125),K)
    cb=[(-.006,-.022,-.0125),(.001,-.008,-.0195),(.005,.012,-.0205),(.002,.034,-.0165)]
    h+=''.join(f'<geom class="vis" group="4" type="capsule" fromto="{F(a)} {F(b)}" size=".0017" rgba="{c}"/>' for o,c in ((0,'.40 .08 .09 1'),(.0028,'.10 .07 .08 1')) for a,b in zip(np.array(cb)+[o,0,0],np.array(cb[1:])+[o,0,0]))
    h+=''.join(cyl((x,y,-.0171),(x,y,-.0174),.0016,'.35 .28 .24 1').replace('class="vis"','class="vis" group="4"') for x,y in ((.024,-.012),(.026,-.040)))
    h+='<geom name="fix" class="fing" type="mesh" mesh="mfix"/>'+f'<geom class="vis" type="mesh" mesh="dfix" rgba="{G}"/>'
    h+=f'<body name="jaw" pos="-.0202 -.0244 0" quat="0 0 1 0"><inertial pos="0 -.03 0" mass=".03" diaginertia="2e-5 2e-5 2e-5"/><joint name="jaw" axis="0 0 1" armature="2e-4" damping="{p["jaw_kp"]*.03}"/>'
    h+=box((-.0015,-.012,.0145),(.0105,.020,.002),W)+box((-.0015,-.012,-.0145),(.0105,.020,.002),W)+box((-.001,-.028,0),(.0095,.005,.0145),W)
    h+=''.join(cyl((x,y,.0164),(x,y,.0169),.0017,'.35 .28 .24 1').replace('class="vis"','class="vis" group="4"') for x,y in ((-.0065,.001),(.0035,.001),(-.0065,-.009),(.0035,-.009)))
    h+='<geom name="mov" class="fing" type="mesh" mesh="mmov"/>'+f'<geom class="vis" type="mesh" mesh="dmov" rgba="{G}"/></body>'
    # rope chain
    lin=p['m_rope']/n;Y='.79 .76 .55 1'
    rb='';re='';prev=np.eye(3);kn=[(int(np.clip(c//l,0,n-1)),c,r*ks) for c,r in knots(p)]
    kj=lambda u:p.get('kends',1.) if min(abs(u-c)-r for _,c,r in kn)<.0045 else 1.  # a knot is much stiffer than the plain cord
    # ball joints at nodes; body i spans node i..i+1, tree rooted at end A
    for i in range(n):
        d=X[i+1]-X[i];d/=np.linalg.norm(d);yv=np.cross([0,0,1],d);yv/=np.linalg.norm(yv);M=np.array([d,yv,np.cross(d,yv)]).T
        rel=R.from_matrix(prev.T@M).as_quat()[[3,0,1,2]];prev=M
        r=p['rt'] if (i+.5)*l<.012 or (i+.5)*l>p['L']-.012 else p['r']
        if i==0: rb+=f'<body name="s0" pos="{F(X[0])}" quat="{F(rel)}"><freejoint name="rope"/>'
        else: rb+=f'<body name="s{i}" pos="{l:.6g} 0 0" quat="{F(rel)}"><joint name="b{i}" type="ball" stiffness="{p["k"]*kj(i*l):.6g}" damping="{p["c"]*kj(i*l):.6g}" armature="1e-7"/>'
        rb+=f'<geom name="g{i}" class="rope" type="capsule" fromto="0 0 0 {l:.6g} 0 0" size="{r}" mass="{lin:.6g}" rgba="{Y}"/>'
        for j,c,rr in kn:
            if j==i: rb+=f'<geom name="k{c:.4f}" class="rope" type="ellipsoid" pos="{c-i*l:.6g} 0 0" size="{rr*1.0:.6g} {rr} {rr*.92:.6g}" mass="{p["m_knot"]}" rgba="{Y}"/>'
        re+='</body>'
    c,M=nut_frame(s,X,q[2+KC]);c=c.copy();c[2]=max(c[2],ZT+p['nut_o']+1e-4)
    nb=f'<body name="nut" pos="{F(c)}" quat="{F(R.from_matrix(M).as_quat()[[3,0,1,2]])}"><freejoint name="nut"/>'
    ri,ro,hh=p['nut_i'],p['nut_o'],p['nut_h'];me=''
    for j in range(6):
        a0,a1=j*np.pi/3+np.pi/6,(j+1)*np.pi/3+np.pi/6;co=1/np.cos(np.pi/6)
        v=[[x,rr*np.sin(a),rr*np.cos(a)] for x in(-hh,hh) for rr in(ri*co,ro*co) for a in(a0,a1)]
        me+=f'<mesh name="n{j}" vertex="{F(v)}"/>';nb+=f'<geom name="n{j}" class="nut" type="mesh" mesh="n{j}" mass="{p["m_nut"]/6}"/>'
    nb+='</body>'
    me+=f'<mesh name="mfix" vertex="{prism(FIX,-w*tw,(w+wb)*tw)}"/><mesh name="mmov" vertex="{prism(MOV,-(w+wb)*tw,w*tw)}"/>'
    zf=np.array([-1.25*w,-.8*w,-1.25*w]);me+=f'<mesh name="dfix" vertex="{prism(FIXD,zf-.0006,zf+.001)}"/><mesh name="dmov" vertex="{prism(MOVD,-zf-.001,-zf+.0006)}"/>'
    tt=tex or {}
    ex=''.join(f'<exclude body1="s{i}" body2="s{i+k}"/>' for i in range(n) for k in (1,2) if i+k<n)
    return f'''<mujoco><compiler angle="radian" inertiafromgeom="auto" boundmass="1e-7" boundinertia="1e-10"/>
<option timestep="{p['dt']}" integrator="implicitfast" cone="elliptic" impratio="{p.get('impratio',5)}" iterations="{p.get('iters',30)}" tolerance="1e-8"/>
<size memory="64M"/><visual><global offwidth="1400" offheight="1100"/><quality shadowsize="2048" offsamples="0"/><map znear=".05" zfar="20" shadowclip=".6"/><headlight ambient=".45 .45 .45" diffuse=".25 .25 .25" specular=".05 .05 .05"/></visual>
<default><default class="vis"><geom contype="0" conaffinity="0" group="1" mass="0"/></default>
<default class="fing"><geom contype="2" conaffinity="1" group="1" mass="0" friction="{p['mu_grip']} {p.get('mu_tor',.003)} {p.get('mu_tor',.003)*.2}" condim="6" priority="2" solref="{p['grip_tc']} 1" solimp=".7 .95 .002" rgba="{W}"/></default>
<default class="rope"><geom contype="1" conaffinity="1" group="0" condim="6" friction="{p['mu_table']} .001 {p['mu_roll']}" solref=".005 1" solimp=".8 .97 .001"/></default>
<default class="nut"><geom contype="1" conaffinity="1" group="0" condim="4" friction="{p.get('mu_nut',.3)} .002 .0003" solref=".004 1" rgba=".13 .13 .13 1"/></default></default>
<asset>{me}{tt.get('asset','')}</asset>
<worldbody><light pos="-.1 -.5 1.6" dir=".05 .15 -1" directional="false" diffuse=".5 .5 .48" specular=".1 .1 .1" castshadow="true" cutoff="60"/>
<geom name="table" type="plane" pos="0 -.2 {ZT}" size="2 2 .1" conaffinity="1" contype="0" condim="6" friction="{p['mu_table']} .001 {p['mu_roll']}" solref=".005 1" group="2" {tt.get('table','')}/>
{tt.get('world','')}
{h}{t}{rb}{re}{nb}</worldbody>
<contact>{ex}<exclude body1="Wrist_Roll" body2="jaw"/></contact>
<actuator><position name="jaw" joint="jaw" kp="{p['jaw_kp']}" forcerange="-{p['jaw_f']} {p['jaw_f']}"/></actuator></mujoco>'''
SG=np.array([-1,-1,1,1,1.])
class Sim:
    def __init__(s,q,rob,p=P):
        s.p=p;s.q=q;s.xml=xml(q,p);s.m=mujoco.MjModel.from_xml_string(s.xml);s.d=mujoco.MjData(s.m);m=s.m
        off=np.array(C['joint_off'])
        A=np.radians(rob['joints']*SG+off[:5]);g=np.asarray(rob['gripper'],float)
        jaw=np.radians(C['jaw_scale']*g+off[5]);cmd=np.radians(C['jaw_scale']*(g-p['squeeze'])+off[5])
        t=np.asarray(rob['t'],float);t=t-t[0];s.t=t
        A=np.c_[A,jaw,cmd]
        from scipy.interpolate import PchipInterpolator
        # recorded sample -> camera time: lag measured in the calibration
        te=np.r_[-1.,t,t[-1]+1];s.f=PchipInterpolator(te,np.r_[A[:1],A,A[-1:]]);s.df=s.f.derivative();s.lag=C['lag']*np.median(np.diff(t))
        s.jq=[m.joint(n[0]).qposadr[0] for n in CH];s.jv=[m.joint(n[0]).dofadr[0] for n in CH];s.jaw=m.joint('jaw')
        # part of the initial bend is the rope's own set
        for i in range(1,p['N']):
            a=m.joint(f'b{i}').qposadr[0];s.d.qpos[a:a+4]
            j=m.joint(f'b{i}').id;b=m.jnt_bodyid[j];rel=R.from_quat(m.body_quat[b][[1,2,3,0]])
            m.qpos_spring[a:a+4]=R.from_rotvec(-(1-p['rest'])*rel.as_rotvec()).as_quat()[[3,0,1,2]]
        y=s.f(s.lag);s.d.qpos[s.jq]=y[:5];s.d.qpos[s.jaw.qposadr[0]]=y[5]
        mujoco.mj_forward(m,s.d)
    def drive(s,t):
        y=s.f(np.clip(t,-1,s.t[-1]+.9));v=s.df(np.clip(t,-1,s.t[-1]+.9));s.d.qpos[s.jq]=y[:5];s.d.qvel[s.jv]=v[:5];s.d.ctrl[0]=y[6]
    def run(s,settle=.4,stop=None):
        out=[];m,d=s.m,s.d;dt=m.opt.timestep;T=-settle
        ts=np.arange(-settle,s.t[-1]+dt,dt)+s.lag;ts=np.clip(ts,-1,s.t[-1]+.9);Y=s.f(ts);V=s.df(ts);jq,jv=np.array(s.jq),np.array(s.jv);k=0
        fr=np.round((s.t+settle)/dt).astype(int)
        for i in range(len(ts)):
            d.qpos[jq]=Y[i,:5];d.qvel[jv]=V[i,:5];d.ctrl[0]=Y[i,6]
            if k<len(fr) and i==fr[k]:
                mujoco.mj_forward(m,d);out.append((d.geom_xpos.copy(),d.geom_xmat.copy(),d.qpos.copy()));k+=1
                if stop and k>=stop:break
            mujoco.mj_step(m,d)
        while len(out)<(stop or len(s.t)):out.append(out[-1])
        return out
