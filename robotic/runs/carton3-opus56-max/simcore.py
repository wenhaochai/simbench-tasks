"""Physics of the scene: MuJoCo rigid bodies. The robot follows robot.npz; the box is a free body that only feels contact, friction and gravity."""
import numpy as np, mujoco
H=np.pi/2
def rpy(r,p,y):
    cr,sr,cp,sp,cy,sy=np.cos(r),np.sin(r),np.cos(p),np.sin(p),np.cos(y),np.sin(y)
    return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],[sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])
def rodr(v):
    a=np.linalg.norm(v)
    if a<1e-12: return np.eye(3)
    k=np.asarray(v)/a; K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
def quat(R): q=np.zeros(4); mujoco.mju_mat2Quat(q,np.asarray(R,float).ravel()); return q
def s(v): return ' '.join(f'{x:.6g}' for x in np.ravel(v))
# public LEAP right hand (palm frame): joint origins, axis = -z
FING=[((-.00700952,None,-.0187224),(H,H,0)),((-.0122,.0381,.0145),(-H,0,H)),((.015,.0143,-.013),(H,-H,0)),((0,-.0361,.0002),(0,0,0))]
FY=[.0230579,-.0223779,-.0678421]
THUM=[((-.0693952,-.00124224,-.0216224),(0,H,0)),((0,.0143,-.013),(H,-H,0)),((0,.0145,-.017),(-H,0,0)),((0,.0466,.0002),(0,0,np.pi))]
RNG_F=[(-.6,2.23),(-1.4,1.4),(-.6,1.9),(-.4,2.1)]  # joint stops: mcp, side, pip, dip
def stops(P): s_=P.get('lim_side',1.4); return [RNG_F[0],(-s_,s_),(P.get('lim_pip',-.6),RNG_F[2][1]),(RNG_F[3][0],P.get('lim_dip',2.1))]
def hand_xml(P):
    RNG=stops(P)
    fr=s([P['mu_f'],.005,.0002]); fp=s([P.get('mu_p',P['mu_f']),.005,.0002]); sol=f'solref="{P["sr_f"]} 1" solimp="{P["si0"]} .97 {P["siw"]}"'; col=f'friction="{fr}" {sol} contype="2" conaffinity="1" density="400"'; colp=col.replace(f'friction="{fr}"',f'friction="{fp}"'); colt=col.replace(f'friction="{fr}"',f'friction="{s([P.get("mu_th",P["mu_f"]),.005,.0002])}"')
    if P.get('tors') is not None:  # soft tips touch over a patch: they also resist twisting (torsional friction, given as a length in m)
        cd=f'condim="4" '; col=cd+col.replace(f'friction="{fr}"',f'friction="{s([P["mu_f"],P["tors"],.0002])}"'); colt=cd+colt.replace(f'friction="{s([P.get("mu_th",P["mu_f"]),.005,.0002])}"',f'friction="{s([P.get("mu_th",P["mu_f"]),P.get("tors_th",P["tors"]),.0002])}"')
    rt,rb=P['r_tip'],P['r_tip_th']; pad=P['pad']; o=[]
    pc=P['palm']; o.append(f'<geom name="palm" class="blk" type="box" pos="{s(pc[:3])}" size="{s(pc[3:6])}" {colp}/>')
    act=[]
    def joint(n,rng,f): act.append((n,f)); return f'<joint name="{n}" type="hinge" axis="0 0 -1" range="{rng[0]} {rng[1]}" limited="true" damping="{P["damp"]}" armature="{P["arm"]}" frictionloss="0.01"/>'
    for f,(nm,y) in enumerate(zip('imr',FY)):
        for j,(p,r) in enumerate(FING):
            p=(p[0],y,p[2]) if j==0 else p; o.append(f'<body name="{nm}{j}" pos="{s(p)}" quat="{s(quat(rpy(*r)))}">'+joint(f'{nm}j{j}',RNG[j],f))
            if j==0: o.append(f'<geom class="blk" type="box" pos="-.004 .022 .0145" size=".0125 .018 .0135" {colp}/>')
            if j==1: o.append(f'<geom class="blk" type="box" pos=".010 0 -.011" size=".017 .0135 {.0135+pad}" {colp}/>')
            if j==2: o.append(f'<geom class="blk" type="box" pos="0 -.016 .0145" size="{.0125+pad} .019 .0135" {colp}/>')
            if j==3: o.append(f'<geom name="{nm}tip" class="tip" type="capsule" fromto="0 -.010 .0145 0 {-(P["l_tip"]-rt)} .0145" size="{rt}" {col}/>')
        o.append('</body>'*4)
    B0=rpy(*THUM[0][1]); R0=rodr(P['th_rot'])@B0; p0=np.array(THUM[0][0])+P['th_pos']
    for j,(p,r) in enumerate(THUM):
        q=quat(R0) if j==0 else quat(rpy(*r)); p=p0 if j==0 else p; o.append(f'<body name="t{j}" pos="{s(p)}" quat="{s(q)}">'+joint(f'tj{j}',(-3,3),3))
        if j==0: o.append(f'<geom class="blk" type="box" pos="0 .006 -.010" size=".012 .013 .013" {colp}/>')
        if j==1: o.append(f'<geom class="blk" type="box" pos="0 .004 -.010" size=".0125 .0135 .015" {colp}/>')
        if j==2: o.append(f'<geom class="blk" type="box" pos="0 .022 -.0145" size=".0125 .023 .0135" {colp}/>')
        if j==3: o.append(f'<geom name="ttip" class="tip" type="capsule" fromto="0 -.010 -.0145 0 {-(P["l_tip_th"]-rb)} -.0145" size="{rb}" {colt}/>')
    o.append('</body>'*4)
    return '\n'.join(o),act
def scene_xml(P,box_pos,box_yaw,Rb=np.eye(3)):
    hx,act=hand_xml(P); L,W,Hh=P['box']; Rm=rodr(P['m_rot'])@np.diag([1,-1,-1.]); zt=P['zt']; bq=quat(rodr([0,0,box_yaw])@Rb); hz=float(np.abs(Rb[2])@np.array(P['box'])/2)
    a='\n'.join(f'<position name="a_{n}" joint="{n}" kp="{P["kp"]}" kv="{P["kv"]}" forcerange="{-P["tau"] if f<3 else -P["tau_th"]} {P["tau"] if f<3 else P["tau_th"]}"/>' for n,f in act)
    bm=P['mass']; I=[bm/12*P['ik']*(W*W+Hh*Hh),bm/12*P['ik']*(L*L+Hh*Hh),bm/12*P['ik']*(L*L+W*W)]
    return f'''<mujoco><compiler angle="radian" autolimits="true"/><option timestep="{P['dt']}" integrator="implicitfast" cone="elliptic" impratio="{P['impratio']}" iterations="50" noslip_iterations="{P['noslip']}" gravity="0 0 -9.81"><flag autoreset="disable"/></option>
<default><default class="blk"><geom rgba=".08 .08 .09 1"/></default><default class="tip"><geom rgba=".93 .92 .86 1"/></default></default>
<worldbody><geom name="table" type="box" pos=".5 0 {zt-.05}" size=".6 .6 .05" friction="{s([P['mu_t'],.005,.0002])}" contype="1" conaffinity="1" solref="{P['sr_t']} {P['dr_t']}" solimp=".9 .97 .001"/>
<body name="box" pos="{s([box_pos[0],box_pos[1],zt+hz+.0003])}" quat="{s(bq)}"><freejoint name="boxj"/><inertial pos="{s(P['com'])}" mass="{bm}" diaginertia="{s(I)}"/><geom name="box" type="box" size="{s([L/2,W/2,Hh/2])}" friction="{s([.1,.0005,.0002])}" contype="1" conaffinity="3" solref="{P['sr_t']} {P['dr_t']}" solimp=".9 .97 .001" rgba=".6 .48 .35 1"/></body>
<body name="flange" pos="0 0 1" gravcomp="1"><freejoint name="fj"/><inertial pos="0 0 0" mass="2000" diaginertia="200 200 200"/>
<body name="hand" pos="{s(P['m_pos'])}" quat="{s(quat(Rm))}" gravcomp="1">{hx}</body></body></worldbody><actuator>{a}</actuator></mujoco>'''
def clean_start(d):
    """The log repeats a stale first pose for some rows and then jumps; use the first live pose instead (arm only; the finger log is live from the start)."""
    J=d['joints']; same=np.abs(np.diff(J,axis=0)).max(1)<1e-9; k=0
    while k<len(same) and same[k]: k+=1
    out={n:np.array(d[n]) for n in d}
    if k>=3 and k<len(same) and np.abs(J[k+1]-J[k]).max()>.05:
        for n in ('joints','hand','hand_rot'): out[n][:k+1]=out[n][k+1]
        out['fingers'][:2,12:]=0; out['fingers'][2,12:]*=.5  # before its first command the thumb is still stretched out (home pose)
    return out
def slerp(R0,R1,w):
    q0,q1=quat(R0),quat(R1)
    if q0@q1<0: q1=-q1
    q=q0*(1-w)+q1*w
    c=np.clip(q0@q1,-1,1); t=np.arccos(c)
    if t>1e-6: q=(np.sin((1-w)*t)*q0+np.sin(w*t)*q1)/np.sin(t)
    return q/np.linalg.norm(q)
def targets(P,f):
    """recorded finger readings (rows,16) -> joint targets in model order (i0..i3,m..,r..,t..)"""
    g=np.empty_like(f)
    for k in range(3): g[:,4*k]=f[:,4*k+1]+P['off_mcp'][k]; g[:,4*k+1]=f[:,4*k]+P['off_side'][k]; g[:,4*k+2]=f[:,4*k+2]+P['off_pip']; g[:,4*k+3]=f[:,4*k+3]+P['off_dip']
    g[:,12:]=f[:,12:]+P['off_th']; g[:,[0,4,8]]+=P.get('sq_f',0); g[:,[12,14]]+=P.get('sq_th',0)
    RNG=stops(P); lo=np.array([r[0] for r in RNG]*3+[-3]*4); hi=np.array([r[1] for r in RNG]*3+[3]*4); m=P['over']; return np.clip(g,lo-m,hi+m)
def wrist(fl):
    q=fl[3:]; R=np.zeros(9); mujoco.mju_quat2Mat(R,q); R=R.reshape(3,3); return (5,fl[:3]-R[:,2]*.06,R,np.array([.04,.05,0]))
def simulate(P,rob,box_pos,box_yaw,Rb=np.eye(3),hook=None):
    d=clean_start(rob); t=np.asarray(d['t'],float)-float(d['t'][0]); n=len(t); m=mujoco.MjModel.from_xml_string(scene_xml(P,box_pos,box_yaw,Rb)); D=mujoco.MjData(m); dt=m.opt.timestep
    jq=lambda nm:m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,nm)]; jv=lambda nm:m.jnt_dofadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,nm)]
    fq,fv,bq=jq('fj'),jv('fj'),jq('boxj'); names=[f'{a}j{i}' for a in 'imrt' for i in range(4)]; hq=np.array([jq(x) for x in names]); G=targets(P,d['fingers'])
    pos=np.asarray(d['hand'],float); rot=np.asarray(d['hand_rot'],float); lag=P['lag']
    Q=np.array([quat(R) for R in rot])
    for i in range(1,n):
        if Q[i]@Q[i-1]<0: Q[i]=-Q[i]
    def path(x):
        x=np.clip(np.atleast_1d(x),0,t[-1]); i=np.minimum(np.searchsorted(t,x,'right')-1,n-2); w=((x-t[i])/(t[i+1]-t[i]))[:,None]; q0,q1=Q[i],Q[i+1]; th=np.arccos(np.clip((q0*q1).sum(1),-1,1))[:,None]; sn=np.where(th>1e-6,np.sin(th),1.)
        q=np.where(th>1e-6,(np.sin((1-w)*th)*q0+np.sin(w*th)*q1)/sn,q0*(1-w)+q1*w); y=np.maximum(x-P.get('lag_f',0.),0); j=np.minimum(np.searchsorted(t,y,'right')-1,n-2); u=((y-t[j])/(t[j+1]-t[j]))[:,None]; return pos[i]*(1-w)+pos[i+1]*w,q/np.linalg.norm(q,axis=1)[:,None],G[j]*(1-u)+G[j+1]*u
    ji=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,x) for x in names]; lo,hi=m.jnt_range[ji].T; bi=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'box'); bv=jv('boxj')
    out=np.zeros((n,7)); gx=np.zeros((n,m.ngeom,3)); gm=np.zeros((n,m.ngeom,9)); hj=np.zeros((n,16)); fl=np.zeros((n,7))
    # robot path on the time grid of the simulation, with the velocity of the flange (world linear, local angular)
    X=np.arange(-lag-.1,t[-1]-lag+2*dt,dt); N=len(X); PP,QQ,GG=path(X); V=np.zeros((N,6)); V[:-1,:3]=np.diff(PP,axis=0)/dt; qc=QQ[:-1]*[1,-1,-1,-1]; q2=QQ[1:]
    dw=np.stack([qc[:,0]*q2[:,0]-qc[:,1]*q2[:,1]-qc[:,2]*q2[:,2]-qc[:,3]*q2[:,3],qc[:,0]*q2[:,1]+qc[:,1]*q2[:,0]+qc[:,2]*q2[:,3]-qc[:,3]*q2[:,2],qc[:,0]*q2[:,2]-qc[:,1]*q2[:,3]+qc[:,2]*q2[:,0]+qc[:,3]*q2[:,1],qc[:,0]*q2[:,3]+qc[:,1]*q2[:,2]-qc[:,2]*q2[:,1]+qc[:,3]*q2[:,0]],1); V[:-1,3:]=2*dw[:,1:]*np.sign(dw[:,:1])/dt
    def place(E,p,q,g): E.qpos[fq:fq+3]=p; E.qpos[fq+3:fq+7]=q; E.qpos[hq]=np.clip(g,lo,hi); E.ctrl[:]=g
    p,q,g=path(t-lag); E=mujoco.MjData(m); HG=np.zeros((n,m.ngeom-bi-1,3))  # where the robot is in every frame (kinematics only)
    for k in range(n): place(E,p[k],q[k],g[k]); mujoco.mj_kinematics(m,E); HG[k]=E.geom_xpos[bi+1:]
    # A box at rest with the robot out of reach (now and for the next 0.4 s) sleeps: nothing can act on it, so only the robot is drawn. Otherwise every step is simulated.
    awake=False; still=0; step=0; place(D,p[0],q[0],g[0]); mujoco.mj_forward(m,D); good=D.qpos.copy()
    for k in range(n):
        near=np.linalg.norm(HG[k:k+5]-D.qpos[bq:bq+3],axis=2).min()<.17
        if near and not awake: awake=True; step=int(np.searchsorted(X,t[k]-lag-.1)); place(D,PP[step],QQ[step],GG[step]); D.qvel[:]=0; mujoco.mj_forward(m,D)
        if awake:
            while step<N and X[step]<t[k]-lag-dt/2:
                D.qpos[fq:fq+3]=PP[step]; D.qpos[fq+3:fq+7]=QQ[step]; D.qvel[fv:fv+6]=V[step]; D.ctrl[:]=GG[step]; mujoco.mj_step(m,D); step+=1
                if hook: hook(m,D,X[step-1])
            still=still+1 if np.abs(D.qvel[bv:bv+3]).max()<.003 and np.abs(D.qvel[bv+3:bv+6]).max()<.03 else 0
            if still>=3 and not near: awake=False; still=0
        else: place(D,p[k],q[k],g[k])
        if np.isfinite(D.qpos).all() and np.isfinite(D.qvel).all(): good=D.qpos.copy()
        else: D.qpos[:]=good; D.qvel[:]=0; D.qacc_warmstart[:]=0  # solver blew up (never seen): go on from the last good state at rest
        mujoco.mj_kinematics(m,D); out[k]=D.qpos[bq:bq+7]; hj[k]=D.qpos[hq]; fl[k]=D.qpos[fq:fq+7]; gx[k]=D.geom_xpos; gm[k]=D.geom_xmat
    return dict(box=out,hj=hj,fl=fl,gx=gx,gm=gm,type=m.geom_type.copy(),size=m.geom_size.copy(),name=[m.geom(i).name for i in range(m.ngeom)],dt=dt)
