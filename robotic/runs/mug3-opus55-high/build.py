"""Builds the MuJoCo model (MJCF string) of the scene."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import mugmodel as mm
import scene as sc

def q2s(R):
    q = Rot.from_matrix(R).as_quat()  # x y z w
    return f"{q[3]:.9f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f}"

def v2s(v):
    return " ".join(f"{x:.9f}" for x in v)

def tree_geoms(TP, pose, zt):
    """static geoms of the mug tree in world: list of dict(type,pos,R,size)"""
    R = Rot.from_euler('z', pose[2]).as_matrix(); o = np.array([pose[0], pose[1], zt])
    G = []
    G.append(dict(type='box', pos=o + R @ [0, 0, TP['tb'] / 2], R=R, size=[TP['sb'] / 2, TP['sb'] / 2, TP['tb'] / 2]))
    G.append(dict(type='box', pos=o + R @ [0, 0, TP['hp'] / 2], R=R, size=[TP['sp'] / 2, TP['sp'] / 2, TP['hp'] / 2]))
    if 'branches' in TP:
        BR = TP['branches']
    else:
        BR = [(h, ph, TP['beta'], TP['L']) for h, ph in zip(TP['bh'], TP['bphi'])]
    for h, ph, be, L in BR:
        d = np.array([np.cos(ph) * np.cos(be), np.sin(ph) * np.cos(be), np.sin(be)])
        p0 = np.array([0, 0, h]); p1 = p0 + L * d
        G.append(dict(type='capsule', p0=o + R @ p0, p1=o + R @ p1, size=[TP['rb']]))
    return G

def geom_xml(g, extra=""):
    if g['type'] == 'capsule':
        return f'<geom type="capsule" fromto="{v2s(g["p0"])} {v2s(g["p1"])}" size="{g["size"][0]:.6f}" {extra}/>'
    return f'<geom type="{g["type"]}" pos="{v2s(g["pos"])}" quat="{q2s(np.asarray(g["R"]))}" size="{v2s(g["size"])}" {extra}/>'

def build(P, mug_pose, tree_pose, q0, g0):
    """P: params dict. mug_pose: (R,p) world. tree_pose: (x,y,yaw). q0 initial joints, g0 initial opening."""
    S = P['sim']; RP = P['robot']; MP = P['mug']; TP = P['tree']; zt = P['zt']
    xml = []
    xml.append(f'''<mujoco model="mugtree">
<compiler angle="radian" autolimits="true"/>
<option timestep="{S['dt']}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="{S['impratio']}" noslip_iterations="{S.get('noslip',0)}"/>
<default>
  <geom solref="{S['solref'][0]} {S['solref'][1]}" solimp="{S['solimp'][0]} {S['solimp'][1]} {S['solimp'][2]}" condim="{S['condim']}" contype="0" conaffinity="1" friction="{S['fr_env']} 0.005 0.0001"/>
  <joint armature="0.0"/>
</default>
<asset>
''')
    for s, nm in ((-1, 'fl'), (1, 'fr')):
        V = sc.finger_local(RP, s)
        xml.append(f'<mesh name="m_{nm}" vertex="{v2s(V.ravel())}"/>')
    xml.append('</asset>\n<worldbody>')
    xml.append(f'<geom name="table" type="plane" pos="0 0 {zt:.6f}" size="3 3 0.1" friction="{S["fr_table"]} 0.005 0.0001"/>')
    for g in tree_geoms(TP, tree_pose, zt):
        xml.append(geom_xml(g, f'friction="{S["fr_tree"]} {S.get("tors_tree", 0.005)} {S.get("roll_tree", 0.0001)}"'))
    # arm chain (DH): body i frame = T_{i-1} Rz(q_i)
    ind = ""
    for i in range(6):
        if i == 0:
            pos = "0 0 0"; quat = "1 0 0 0"
        else:
            pos = f"{sc.DH_A[i-1]:.6f} 0 {sc.DH_D[i-1]:.6f}"
            quat = q2s(Rot.from_euler('x', sc.DH_AL[i-1]).as_matrix())
        xml.append(f'<body name="L{i+1}" pos="{pos}" quat="{quat}"><joint name="j{i+1}" type="hinge" axis="0 0 1" armature="{S["arm_armature"]}" damping="0"/>'
                   f'<inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>')
    # flange frame = T_5 Rz(q6) Tz(d6): add hand body
    gy = RP.get('gyaw', 0.0)
    xml.append(f'<body name="hand" pos="0 0 {sc.DH_D[5]:.6f}" quat="{np.cos(gy/2):.9f} 0 0 {np.sin(gy/2):.9f}">')
    xml.append(f'<inertial pos="0 0 0.08" mass="1.0" diaginertia="0.01 0.01 0.01"/>')
    for c, h in sc.gripper_local(RP):
        xml.append(f'<geom type="box" pos="{v2s(c)}" size="{v2s(h)}" friction="{S["fr_finger"]} 0.005 0.0001"/>')
    fsol = ''
    if 'finger_solref' in S:
        fsol += f'solref="{S["finger_solref"][0]} {S["finger_solref"][1]}" '
    if 'finger_solimp' in S:
        fsol += 'solimp="' + ' '.join(str(v) for v in S['finger_solimp']) + '" '
    ck = S.get('comp_k', 0.0)
    zp = S.get('comp_z', 0.21)
    if ck > 0:
        # lumped compliance of the soft (fin-ray) fingers: the finger pair can rotate about the pinch point
        xml.append(f'<body name="comp" pos="0 0 {zp:.6f}">'
                   f'<joint name="cx" type="hinge" axis="1 0 0" stiffness="{ck}" damping="{S.get("comp_d", 0.01)}" range="-0.6 0.6"/>'
                   f'<joint name="cy" type="hinge" axis="0 1 0" stiffness="{ck * S.get("comp_ky", 1.0)}" damping="{S.get("comp_d", 0.01)}" range="-0.6 0.6"/>'
                   f'<inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>')
        fz = -zp
    else:
        fz = 0.0
    for s, nm in ((-1, 'fl'), (1, 'fr')):
        x0 = s * (g0 / 2 + RP['fc'])
        xml.append(f'<body name="{nm}" pos="{x0:.6f} {RP.get('fy', 0.0):.6f} {fz:.6f}"><joint name="{nm}" type="slide" axis="1 0 0" damping="{S["finger_damping"]}" range="-0.08 0.08"/>'
                   f'<inertial pos="0 0 {RP["fz1"]-0.03:.4f}" mass="{S["finger_mass"]}" diaginertia="1e-5 1e-5 1e-5"/>'
                   f'<geom type="mesh" mesh="m_{nm}" friction="{S["fr_finger"]} {S["fr_tors"]} 0.0001" {fsol}/>')
        mc, mh = sc.mount_local(RP, s)
        xml.append(f'<geom type="box" pos="{v2s(mc)}" size="{v2s(mh)}" friction="{S["fr_finger"]} 0.005 0.0001"/></body>')
    if ck > 0:
        xml.append('</body>')
    xml.append('</body>')
    xml.append('</body>' * 6)
    # mug
    Rm, pm = mug_pose
    xml.append(f'<body name="mug" pos="{v2s(pm)}" quat="{q2s(Rm)}"><freejoint name="mug"/>')
    for g in mm.collision_geoms(MP, n=S['mug_seg']):
        xml.append(geom_xml(g, f'contype="1" conaffinity="1" density="{S["mug_density"]}" friction="{S["fr_mug"]} {S["fr_tors"]} 0.0001"'))
    xml.append('</body>')
    xml.append('</worldbody>')
    xml.append(f'''<actuator>
<position name="a_fl" joint="fl" kp="{S['finger_kp']}" forcerange="-{S['finger_force']} {S['finger_force']}" ctrlrange="-0.1 0.1"/>
<position name="a_fr" joint="fr" kp="{S['finger_kp']}" forcerange="-{S['finger_force']} {S['finger_force']}" ctrlrange="-0.1 0.1"/>
</actuator>
</mujoco>''')
    return "\n".join(xml)
