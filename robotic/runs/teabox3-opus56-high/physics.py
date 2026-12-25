"""Forward simulation. The recorded joint angles drive the arm joints only; box, door and strap move by contact forces."""
import numpy as np, mujoco
from scipy.interpolate import PchipInterpolator
from model import *

def simulate(cal, pose, t, J, G, ph=PHYS, settle=0.3, skip=0, probe=None):
    """returns list of (xpos, xmat, flex vertices, door angle, n finger contacts) per frame"""
    m=mujoco.MjModel.from_xml_string(mjcf(cal,pose,ph)); d=mujoco.MjData(m)
    Q=cal.joints(J,G); t=np.asarray(t,float); t=t-t[0]; lag=ph['lag']        # the video shows the arm a little later than the record
    if len(t)>1: f=PchipInterpolator(t,Q,axis=0); df=f.derivative()
    else: f=lambda s:Q[0]; df=lambda s:Q[0]*0
    def arm(s):
        s=s-lag
        if s<=t[0] or s>=t[-1]: return Q[0 if s<=t[0] else -1],np.zeros(6)
        return f(s),df(s)
    dt=ph['dt']; out=[]; nq=6; hinge=m.jnt_qposadr[m.joint('hinge').id]; hd=m.jnt_dofadr[m.joint('hinge').id]
    fr0,fr1,fa,fw=ph['h_fric'],ph['h_stick'],ph['h_sta'],ph['h_stw']     # door rubs in its frame: more hinge friction near the closed position
    K=np.array(ph['arm_k'],float); I=np.full(6,float(ph['armature'])); m.dof_armature[:nq]=I; D=2*np.sqrt(K*I)
    # the arm bends a little under load: each joint follows its recorded angle through a stiff, critically damped spring
    def step(s):
        q,v=arm(s); d.qfrc_applied[:nq]=K*(q-d.qpos[:nq])+D*(v-d.qvel[:nq]); m.dof_frictionloss[hd]=fr0+fr1*np.exp(-((d.qpos[hinge]-fa)/fw)**2); mujoco.mj_step(m,d)
    d.qpos[:nq]=Q[0]
    for i in range(int(settle/dt)): step(t[0]-1)          # strap sags to rest under gravity
    k=int(round(t[skip]/dt)); d.qpos[:nq],d.qvel[:nq]=arm(t[skip])
    for fr in range(len(t)):
        n=int(round(t[fr]/dt))
        while k<n:
            step(k*dt); k+=1
            if probe: probe(m,d,k*dt,fr)
        mujoco.mj_kinematics(m,d); mujoco.mj_flex(m,d)
        out.append((d.xpos.copy(),d.xmat.reshape(-1,3,3).copy(),d.flexvert_xpos.copy(),float(d.qpos[hinge]),d.ncon))
    return m,out
