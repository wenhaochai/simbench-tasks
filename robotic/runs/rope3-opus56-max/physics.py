"""Rope + bead + arm in MuJoCo. The arm joints follow the recording; the rope and the bead are free
bodies that only feel gravity, contact, friction and their own elasticity."""
import numpy as np, mujoco
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scene import CHAIN,Rwb,twb,C,joint_angles,project,on_plane
# ---- fitted parameters (one set for all videos) ----
PAR=dict(tuft=0.0140380102,link=0.03,mid=0.103,r_rope=0.0029,r_knot=0.0066,r_tuft=0.005,rho=1027.8223,bead_rho=1027.98617,
 knot_rho=1000,EI=0.000473620334,yield_=0.00161487614,visc=1e-06,set=1,arm=1e-07,mu_table=0.622034802,mu_jaw=0.9058435,
 mu_bead=0.873169333,tors=0.00872734592,roll=0.0002,pad=0.000587789938,wide=0.00522264815,tip=0.0075,ytw=1,dz=0,
 pf=0.00095062366,sj=0.00690691274,up=0,zpiv=0.0083,gap=0.00864563483,dt=0.001,hole=0.0058,bead_ro=0.0108,
 bead_w=0.0046,noslip=4,solref=0.003,kEI=1.38060377,ky=0.843134316,kl=2,yl=2.45181692,kt=1.41919235,yt=1.02780548,km=1,
 ym=1,v_rope=0.0029,v_knot=0.0074,v_tuft=0.0062,v_bead=1)
FIX_F=np.array([[.0077,-.1085],[.0133,-.052],[.0120,-.1090],[.0335,-.054]]); MOV_F=np.array([[-.0123,-.0835],[-.0083,-.028],[-.0080,-.084],[.0085,-.028]])
HW=(.0045,.0095)
def finger(F,pad,wide=0.,tip=0.,dz=0.):
    s=np.sign(F[0,0]-F[2,0]); v=[]            # inner side direction
    for (x,y),w,o in ((F[0],HW[0],1),(F[2],HW[0],0),(F[3],HW[1],0),(F[1],HW[1],1)):
        y=y-tip*(w==HW[0]); v+=[[x+s*pad*o,y,dz-w-wide],[x+s*pad*o,y,dz+w+wide]]
    return np.array(v)
def sections(P):
    """segment lengths, contact radii, knot flags from end A to end B"""
    a=[('t',P['tuft']-.005,2),('k',.010,1),('l',P['link']-.010,3),('k',.010,1),('m',P['mid']-.010,13),('k',.010,1),('l',P['link']-.010,3),('k',.010,1),('t',P['tuft']-.005,2)]
    L=[];K=[]
    for k,l,n in a: L+=[l/n]*n; K+=[k]*n
    return np.array(L),K
# stiffness and yield factors: middle rope, middle-knot joint, short link between the two knots, tuft
JF=dict(m=('km','ym'),k=('kEI','ky'),l=('kl','yl'),t=('kt','yt'))
def joint_kind(K,i,j):
    a={K[i],K[j]}; return 't' if 't' in a else 'l' if 'l' in a else 'k' if 'k' in a else 'm'
def mat2quat(R):
    q=np.zeros(4); mujoco.mju_mat2Quat(q,np.asarray(R,float).ravel()); return q
def qmul(a,b):
    r=np.zeros(4); mujoco.mju_mulQuat(r,a,b); return r
def qconj(a): return a*np.array([1,-1,-1,-1])
def vec(a): return ' '.join(f'{x:.6g}' for x in np.ravel(a))
def build(P,L=None):
    K=sections(P)[1]; L=sections(P)[0] if L is None else L; n=len(L); mid=n//2; rr={'t':P['r_tuft'],'k':P['r_knot'],'l':P['r_rope'],'m':P['r_rope']}
    def seg(i,sgn):
        # local x points from node i to node i+1 when sgn=1, reversed when sgn=-1
        k=K[i]; r=rr[k]; a,b=0,sgn*L[i]
        rho=P['knot_rho'] if k=='k' else P['rho']*(.5 if k=='t' else 1)
        e=.0046 if k=='k' else 0
        g=f'<geom name="r{i}" type="capsule" fromto="{a+sgn*e:.6g} 0 0 {b-sgn*e:.6g} 0 0" size="{r:.6g}" density="{rho}" contype="1" conaffinity="0" friction="{P["mu_table"]} {P["tors"]} {P["roll"]}" rgba=".86 .82 .5 1"/>'
        # table contact: one sphere per segment (same radius), no extra mass
        return g+f'<geom name="t{i}" type="sphere" pos="{(a+b)/2:.6g} 0 0" size="{r:.6g}" mass="0" contype="4" conaffinity="0" condim="3" friction="{P["mu_table"]} {P["tors"]} {P["roll"]}"/>'
    def chain(i,sgn):
        if i<0 or i>=n: return ''
        prev=i-sgn; ds=(L[i]+L[prev])/2; st=P['EI']/ds*P[JF[joint_kind(K,i,prev)][0]]; x=0 if prev==mid and sgn<0 else sgn*L[prev]
        return (f'<body name="s{i}" pos="{x:.6g} 0 0"><joint name="j{i}" type="ball" stiffness="{st:.6g}" damping="{P["visc"]/ds*.006:.6g}" armature="{P["arm"]}"/>'
                +seg(i,sgn)+chain(i+sgn,sgn)+'</body>')
    rope=f'<body name="s{mid}" pos="0 0 .1"><freejoint name="rope"/>'+seg(mid,1)+chain(mid+1,1)+chain(mid-1,-1)+'</body>'
    ra=(P['hole']+P['bead_ro'])/2; h=(P['bead_ro']-P['hole'])/2; bead=''
    for k in range(6):
        t=k*np.pi/3; bead+=f'<geom name="b{k}" type="box" pos="0 {ra*np.cos(t):.6g} {ra*np.sin(t):.6g}" euler="{t:.6g} 0 0" size="{P["bead_w"]:.6g} {h:.6g} {ra*np.tan(np.pi/6)*1.0:.6g}" density="{P["bead_rho"]}" contype="2" conaffinity="1" friction="{P["mu_bead"]} .001 .0001" rgba=".13 .13 .13 1"/>'
    arm='';end=''
    ax={0:'1 0 0',1:'0 1 0',2:'0 0 1'}
    for name,pos,q,a in CHAIN:
        arm+=f'<body name="{name}" pos="{vec(pos)}" quat="{vec(q)}" gravcomp="1"><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/><joint name="q_{name}" axis="{ax[a]}" armature="1e4"/>'; end+='</body>'
        if name=='Fixed_Jaw': arm+=f'<geom name="fj" type="mesh" mesh="fj" contype="0" conaffinity="3" friction="{P["mu_jaw"]} {P["tors"]} .0002" priority="1" solref="{P["sj"]} 1"/><geom name="fj2" type="box" pos=".012 -.027 0" size=".022 .026 .014" contype="0" conaffinity="3"/>'
        if name=='Moving_Jaw': arm+=f'<geom name="mj" type="mesh" mesh="mj" contype="0" conaffinity="3" friction="{P["mu_jaw"]} {P["tors"]} .0002" priority="1" solref="{P["sj"]} 1"/>'
    return f'''<mujoco><compiler angle="radian" inertiafromgeom="auto"/><option timestep="{P['dt']}" integrator="implicitfast" cone="elliptic" impratio="10" iterations="30" noslip_iterations="{P['noslip']}"/>
<size memory="64M"/><default><geom condim="4" solref="{P['solref']} 1" solimp=".95 .99 .001"/></default>
<asset><mesh name="fj" vertex="{vec(finger(FIX_F,P['pad']+P['pf'],P['wide'],P['tip'],P['dz']))}"/><mesh name="mj" vertex="{vec(finger(MOV_F,P['pad'],P['wide'],P['tip'],-P['dz']))}"/></asset>
<worldbody><geom name="table" type="plane" size="2 2 .1" contype="0" conaffinity="6" friction="{P['mu_table']} {P['tors']} {P['roll']}"/>
<body name="base" pos="{vec(twb)}" quat="{vec(mat2quat(Rwb))}">{arm+end}</body>
{rope}<body name="bead" pos="0 0 .2"><freejoint name="bead"/>{bead}</body></worldbody></mujoco>'''
class Sim:
    def __init__(s,P,rob,L=None):
        s.P=P; s.m=m=mujoco.MjModel.from_xml_string(build(P,L)); s.d=mujoco.MjData(m); s.K=sections(P)[1]; s.L=sections(P)[0] if L is None else np.asarray(L); s.n=len(s.L); s.mid=s.n//2
        Q=joint_angles(rob); t=rob['t']+C['lag']; s.t=rob['t']; s.q=PchipInterpolator(np.r_[-10,t,t[-1]+10],np.vstack([Q[:1],Q,Q[-1:]])); s.dq=s.q.derivative()
        s.ra=[m.jnt_qposadr[m.joint('q_'+c[0]).id] for c in CHAIN]; s.rv=[m.jnt_dofadr[m.joint('q_'+c[0]).id] for c in CHAIN]
        s.sb=np.array([m.body(f's{i}').id for i in range(s.n)]); s.bb=m.body('bead').id; s.index_joints()
    def set_rope(s,X,sb):
        """X: (n+1,3) node positions; sb: bead arc length"""
        m,d=s.m,s.d; T=np.diff(X,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]; F=[]
        for i in range(s.n):
            z=np.array([0,0,1.])-T[i]*T[i,2]; z/=np.linalg.norm(z); F.append(mat2quat(np.array([T[i],np.cross(z,T[i]),z]).T))
        a=m.jnt_qposadr[m.joint('rope').id]; d.qpos[a:a+3]=X[s.mid]; d.qpos[a+3:a+7]=F[s.mid]
        for i in range(s.n):
            if i==s.mid: continue
            p=i-1 if i>s.mid else i+1; q=qmul(qconj(F[p]),F[i]); a=m.jnt_qposadr[m.joint(f'j{i}').id]; d.qpos[a:a+4]=q
            # permanent set: rest shape between straight and the start shape
            ax=np.zeros(3); mujoco.mju_quat2Vel(ax,q,1.); r=np.zeros(4); an=np.linalg.norm(ax); mujoco.mju_axisAngle2Quat(r,ax/an if an>1e-9 else np.array([1.,0,0]),an*s.P['set']); m.qpos_spring[a:a+4]=r
        S=np.r_[0,np.cumsum(s.L)]; c=np.array([np.interp(sb,S,X[:,k]) for k in range(3)]); i=int(np.clip(np.searchsorted(S,sb)-1,0,s.n-1)); a=m.jnt_qposadr[m.joint('bead').id]; d.qpos[a:a+3]=c; d.qpos[a+3:a+7]=F[i]; d.qvel[:]=0
    def index_joints(s):
        m=s.m; J=[m.joint(f'j{i}').id for i in range(s.n) if i!=s.mid]; s.ja=np.array([m.jnt_qposadr[j] for j in J])[:,None]+np.arange(4); s.jk=m.jnt_stiffness[J].copy()
        s.jy=s.P['yield_']*np.array([s.P[JF[joint_kind(s.K,i,i-1 if i>s.mid else i+1)][1]] for i in range(s.n) if i!=s.mid])
    def yield_step(s):
        """elastic - perfectly plastic bending: the rest shape follows once the elastic moment passes the yield moment"""
        q=s.d.qpos[s.ja]; r=s.m.qpos_spring[s.ja]; w=(q*r).sum(1); v=r[:,:1]*q[:,1:]-q[:,:1]*r[:,1:]-np.cross(r[:,1:],q[:,1:])
        sg=np.where(w<0,-1.,1.); w=np.abs(w); v=v*sg[:,None]; n=np.linalg.norm(v,axis=1); a=2*np.arctan2(n,w)
        f=np.sqrt((v[:,0]/s.P['ytw'])**2+v[:,1]**2+v[:,2]**2)/np.maximum(n,1e-12)      # twist about the rope axis yields later than bending
        lim=s.jy/s.jk/np.maximum(f,1e-6); y=a>lim
        if y.any():
            e=v[y]/n[y][:,None]; h=(a[y]-lim[y])/2; c,k=np.cos(h),np.sin(h); r=r[y]; dv=e*k[:,None]
            s.m.qpos_spring[s.ja[y]]=np.c_[r[:,0]*c-(r[:,1:]*dv).sum(1),r[:,:1]*dv+c[:,None]*r[:,1:]+np.cross(r[:,1:],dv)]
    def robot(s,t):
        s.d.qpos[s.ra]=s.q(t); s.d.qvel[s.rv]=s.dq(t)
    def nodes(s):
        d=s.d; X=np.zeros((s.n+1,3)); R=d.xmat[s.sb].reshape(-1,3,3)[:,:,0]; x=d.xpos[s.sb]
        for i in range(s.n):
            if i>=s.mid: X[i]=x[i]; e=x[i]+R[i]*s.L[i]
            else: X[i]=x[i]-R[i]*s.L[i]
        X[s.n]=e; return X
    def settle(s,T=.6):
        q=s.q(s.t[0]); s.d.qpos[s.ra]=q
        for k in range(int(T/s.P['dt'])):
            s.d.qpos[s.ra]=q; s.d.qvel[s.rv]=0; mujoco.mj_step(s.m,s.d)
            if k%4==0: s.yield_step()
            if k<T/s.P['dt']*.7: s.d.qvel[6:]*=.98
        s.d.qvel[:]=0
    def start(s,X,sb,T=.35):
        """rest on the counter; shift the guess until the settled rope lies where the first frame shows it"""
        Y=X.copy(); u=project(X)[0]; best=None; m,d=s.m,s.d
        for k in range(5):
            s.set_rope(Y,sb); s.settle(T); Z=s.nodes(); err=np.linalg.norm(project(Z)[0]-u,axis=1).mean()
            if best is None or err<best[0]: best=(err,d.qpos.copy(),m.qpos_spring.copy(),Z)
            e=gaussian_filter1d(on_plane(u,Z[:,2])[:,:2]-Z[:,:2],1.5,axis=0,mode='nearest'); Y=Z.copy(); Y[:,:2]+=np.clip(e,-.012,.012)
            for it in range(30):                       # keep the segment lengths
                D=np.diff(Y,axis=0); l=np.linalg.norm(D,axis=1); c=(D*((l-s.L)/l*.5)[:,None]); Y[:-1]+=c; Y[1:]-=c
        s.err,d.qpos[:],m.qpos_spring[:],Z=best; d.qvel[:]=0; mujoco.mj_forward(m,d)
        return Z
    def run(s,rec=None):
        """one pass from the first to the last frame; returns rope nodes, bead pose, joint angles per frame"""
        dt=s.P['dt']; N=len(s.t); X=np.zeros((N,s.n+1,3)); B=np.zeros((N,7)); t=s.t[0]; k=0
        nst=int(round((s.t[-1]-s.t[0])/dt)); fr=np.round((s.t-s.t[0])/dt).astype(int)
        T=t+np.arange(nst+1)*dt; Q=s.q(T); V=s.dq(T); a=m=None; ra=np.array(s.ra); rv=np.array(s.rv); d=s.d; m=s.m
        for i in range(nst+1):
            d.qpos[ra]=Q[i]; d.qvel[rv]=V[i]
            if k<N and i==fr[k]:
                mujoco.mj_kinematics(m,d); X[k]=s.nodes(); B[k]=np.r_[d.xpos[s.bb],d.xquat[s.bb]]
                if rec: rec(k,s)
                k+=1
            if i%4==0: s.yield_step()
            mujoco.mj_step(m,d)
        s.bad=any(d.warning[w].number>0 for w in (mujoco.mjtWarning.mjWARN_BADQPOS,mujoco.mjtWarning.mjWARN_BADQVEL,mujoco.mjtWarning.mjWARN_BADQACC)) or not np.isfinite(X).all()
        return X,B,s.q(s.t)
