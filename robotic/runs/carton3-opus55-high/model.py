"""Builds the MuJoCo scene: xArm7 (kinematic chain from the public model), LEAP hand
(approximate geometry, position-controlled, torque-limited fingers), table and box."""
import numpy as np

H = np.pi / 2
Z0 = 0.12  # base frame of robot.npz is 0.12 m below link_base of the public model


def rpy2mat(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def mat2quat(R):
    R = np.asarray(R, float)
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2]); y = np.copysign(y, R[0, 2] - R[2, 0]); z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z]); return q / np.linalg.norm(q)


def fq(v):
    return ' '.join(f'{x:.6g}' for x in v)


# ---------------- xArm7 ----------------
ARM_JOINTS = [((0, 0, 0.267), (0, 0, 0)), ((0, 0, 0), (-H, 0, 0)), ((0, -0.293, 0), (H, 0, 0)),
              ((0.0525, 0, 0), (H, 0, 0)), ((0.0775, -0.3425, 0), (H, 0, 0)), ((0, 0, 0), (H, 0, 0)),
              ((0.076, 0.097, 0), (-H, 0, 0))]
# capsules (fromto in link frame, radius) per link (index 0..6 = link1..link7)
ARM_GEOMS = {
    0: [((0, 0, -0.11), (0, 0, 0.0), 0.06)],
    1: [((0, 0, -0.07), (0, 0, 0.07), 0.06), ((0, 0, 0), (0, -0.293, 0), 0.05)],
    2: [((0, 0, -0.06), (0, 0, 0.06), 0.05)],
    3: [((0, 0, -0.06), (0, 0, 0.06), 0.05), ((0, 0, 0), (0.0775, -0.3425, 0), 0.045)],
    4: [((0, 0, -0.05), (0, 0, 0.05), 0.045)],
    5: [((0, 0, -0.05), (0, 0, 0.05), 0.045), ((0, 0, 0), (0.076, 0.097, 0), 0.042)],
    6: [((0, 0, -0.05), (0, 0, -0.005), 0.042)],
}

VIS_HOUSING = {0: (0.062, 0.07), 1: (0.062, 0.075), 2: (0.055, 0.065), 3: (0.055, 0.065), 4: (0.05, 0.06), 5: (0.05, 0.06), 6: (0.045, 0.03)}

# ---------------- LEAP hand (right), palm frame: x toward fingers, y toward index/thumb, -z palm side --------
FINGER_CHAIN = [((-0.0122, 0.0381, 0.0145), (-H, 0, H)), ((0.0150, 0.0143, -0.0130), (H, -H, 0)),
                ((0, -0.0361, 0.0002), (0, 0, 0))]
FINGER_BASE = {'if': (-0.0070, 0.0230, -0.0187), 'mf': (-0.0071, -0.0224, -0.0187), 'rf': (-0.00709, -0.0678, -0.0187)}
THUMB_CHAIN = [((-0.0693, -0.0012, -0.0216), (0, H, 0)), ((0, 0.0143, -0.0130), (H, -H, 0)),
               ((0, 0.0145, -0.017), (-H, 0, 0)), ((0, 0.0466, 0.0002), (0, 0, np.pi))]
# joint limits in the order of the kinematic chain
FINGER_LIM = [(-0.314, 2.23), (-1.047, 1.047), (-0.506, 1.885), (-0.366, 2.042)]
THUMB_LIM = [(-0.349, 2.094), (-0.47, 2.443), (-1.20, 1.90), (-1.34, 1.88)]

DEFAULTS = dict(
    mount_d=0.03,            # adapter thickness: palm back is mount_d below the flange
    mount_cx=-0.05, mount_cy=-0.022,  # point of the palm (palm frame) under the flange centre
    mount_yaw=0.0,           # extra rotation of palm about flange z
    box_dims=(0.2, 0.15, 0.12), box_mass=0.15,
    table_z=0.0,
    mu_hand=1.0, mu_table=0.5,
    kp=3.0, kv=0.05, fmax=0.6, thumb_fmax=0.6,
)


def hand_xml(P):
    cls = 'class="hand"'
    out = []
    sc = P.get('hand_scale', 1.0)
    def S(v):
        return fq(np.asarray(v, float) * sc)
    import re
    def G(txt):
        # scale pos=, size=, fromto= attributes of a geom string
        return re.sub(r'(pos|size|fromto)="([^"]*)"', lambda mm: f'{mm.group(1)}="' + S([float(t) for t in mm.group(2).split()]) + '"', txt)
    # palm geometry
    md = max(P["mount_d"], 0.004) / sc
    out.append(G(f'<geom {cls} type="box" pos="-0.05 -0.022 -0.012" size="0.055 0.06 0.014" rgba=".12 .12 .12 1"/>'))
    out.append(G(f'<geom {cls} type="cylinder" pos="{P["mount_cx"]/sc} {P["mount_cy"]/sc} {md/2}" size="0.035 {md/2}" rgba=".6 .6 .62 1"/>'))
    jn = []
    for f, base in FINGER_BASE.items():
        base = (base[0], -0.0224 + (base[1] + 0.0224) * P.get('spread', 1.0), base[2])
        s = f'<body name="{f}_bs" pos="{S(base)}" quat="{fq(mat2quat(rpy2mat(H, H, 0)))}">'
        s += f'<joint name="{f}_mcp" axis="0 0 -1" range="{FINGER_LIM[0][0]} {FINGER_LIM[0][1]}"/>'
        s += G(f'<geom {cls} type="box" pos="-0.006 0.02 0.007" size="0.012 0.022 0.016" rgba=".12 .12 .12 1"/>')
        names = ['rot', 'pip', 'dip']
        for k, (xyz, r) in enumerate(FINGER_CHAIN):
            lo, hi = FINGER_LIM[k + 1]
            s += f'<body name="{f}_{names[k]}" pos="{S(xyz)}" quat="{fq(mat2quat(rpy2mat(*r)))}">'
            s += f'<joint name="{f}_{names[k]}" axis="0 0 -1" range="{lo} {hi}"/>'
            if k == 0:
                s += G(f'<geom {cls} type="box" pos="0.008 0.008 -0.006" size="0.012 0.012 0.012" rgba=".12 .12 .12 1"/>')
            elif k == 1:
                s += G(f'<geom {cls} type="box" pos="0 -0.018 0.0" size="0.012 0.022 0.016" rgba=".12 .12 .12 1"/>')
            else:
                s += G(f'<geom {cls} type="box" pos="0 -0.018 0.012" size="0.011 0.02 0.012" rgba=".12 .12 .12 1"/>')
                s += G(f'<geom {cls} type="capsule" fromto="0 -0.03 0.014 0 -0.042 0.014" size="0.012" rgba=".95 .95 .95 1"/>')
        s += '</body>' * 4
        out.append(s)
        jn += [f'{f}_mcp', f'{f}_rot', f'{f}_pip', f'{f}_dip']
    # thumb
    s = ''
    names = ['th_cmc', 'th_axl', 'th_mcp', 'th_ipl']
    for k, (xyz, r) in enumerate(THUMB_CHAIN):
        lo, hi = THUMB_LIM[k]
        s += f'<body name="{names[k]}" pos="{S(xyz)}" quat="{fq(mat2quat(rpy2mat(*r)))}">'
        s += f'<joint name="{names[k]}" axis="0 0 -1" range="{lo} {hi}"/>'
        if k == 0:
            s += G(f'<geom {cls} type="box" pos="0 0.007 -0.007" size="0.012 0.012 0.012" rgba=".12 .12 .12 1"/>')
        elif k == 1:
            s += G(f'<geom {cls} type="box" pos="0 0.008 -0.008" size="0.012 0.012 0.012" rgba=".12 .12 .12 1"/>')
        elif k == 2:
            s += G(f'<geom {cls} type="box" pos="0 0.023 0" size="0.012 0.023 0.016" rgba=".12 .12 .12 1"/>')
        else:
            s += G(f'<geom {cls} type="box" pos="0 -0.02 -0.01" size="0.011 0.022 0.012" rgba=".12 .12 .12 1"/>')
            s += G(f'<geom {cls} type="capsule" fromto="0 -0.035 -0.013 0 -0.05 -0.013" size="0.012" rgba=".95 .95 .95 1"/>')
    s += '</body>' * 4
    out.append(s)
    jn += names
    return '\n'.join(out), jn


def build_xml(P):
    P = {**DEFAULTS, **P}
    hx, hand_joints = hand_xml(P)
    # mount: palm back (+z) against the flange; fingers along flange x, palm side faces along flange z
    Rm = np.array(P['mount_R'], float) if 'mount_R' in P else np.stack([[1, 0, 0], [0, -1, 0], [0, 0, -1]], 1).astype(float)
    c, s = np.cos(P['mount_yaw']), np.sin(P['mount_yaw'])
    Rm = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ Rm
    cp_, sp_ = np.cos(P.get('mount_pitch', 0.0)), np.sin(P.get('mount_pitch', 0.0))
    Rm = np.array([[cp_, 0, sp_], [0, 1, 0], [-sp_, 0, cp_]]) @ Rm
    # palm origin such that the point (mount_cx, mount_cy, mount_d) of the palm frame sits on the flange centre
    mpos = -Rm @ np.array([P['mount_cx'], P['mount_cy'], P['mount_d']])
    arm = ''
    for k, (xyz, r) in enumerate(ARM_JOINTS):
        pos = np.array(xyz) + (np.array([0, 0, Z0]) if k == 0 else 0)
        arm += f'<body name="link{k+1}" pos="{fq(pos)}" quat="{fq(mat2quat(rpy2mat(*r)))}">'
        arm += f'<joint name="j{k+1}" axis="0 0 1" armature="1" damping="0"/>'
        arm += '<inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>'
        for a, b, rad in ARM_GEOMS[k]:
            arm += f'<geom class="arm" type="capsule" fromto="{fq(a)} {fq(b)}" size="{rad}"/>'
        # visual-only joint housing (the real links are bulkier than the collision capsules)
        hr, hl = VIS_HOUSING[k]
        arm += f'<geom type="cylinder" size="{hr} {hl}" contype="0" conaffinity="0" group="1" rgba=".95 .95 .95 1"/>'
        arm += f'<geom type="cylinder" size="{hr*1.01} 0.012" pos="0 0 {hl*0.55}" contype="0" conaffinity="0" group="1" rgba=".7 .7 .72 1"/>'
    arm += f'<body name="palm" pos="{fq(mpos)}" quat="{fq(mat2quat(Rm))}">'
    arm += '<inertial pos="-0.05 -0.02 -0.01" mass="0.3" diaginertia="0.0005 0.0005 0.0005"/>'
    arm += hx + '</body>' + '</body>' * 7
    L, W, Hh = np.array(P['box_dims']) / 2
    tz = P['table_z']
    acts = ''
    for j in hand_joints:
        fm = P['thumb_fmax'] if j.startswith('th') else P['fmax']
        acts += f'<position name="a_{j}" joint="{j}" kp="{P["kp"]}" kv="{P["kv"]}" forcerange="{-fm} {fm}" ctrlrange="-3 3"/>'
    xml = f'''<mujoco model="scene">
<compiler angle="radian" autolimits="true"/>
<option timestep="{P.get('dt',0.001)}" integrator="implicitfast" cone="elliptic" impratio="{P.get('impratio',10)}" noslip_iterations="{P.get('noslip',0)}"/>
<visual><global offwidth="640" offheight="480"/><quality shadowsize="2048"/></visual>
<default>
  <default class="arm"><geom contype="1" conaffinity="0" rgba=".93 .93 .93 1" friction="{P['mu_hand']} 0.02 0.001" priority="1"/></default>
  <default class="hand"><geom contype="1" conaffinity="0" friction="{P['mu_hand']} 0.02 0.001" density="600" condim="4" solref="0.004 1" priority="1"/>
     <joint damping="0.02" armature="0.002" frictionloss="0.005"/></default>
</default>
<asset>
  <texture name="grid" type="2d" builtin="checker" rgb1=".9 .9 .9" rgb2=".85 .85 .85" width="256" height="256"/>
  <material name="table" texture="grid" texrepeat="6 6"/>
  <material name="cardboard" rgba=".62 .47 .33 1"/>
</asset>
<worldbody>
  <light pos="1.5 0.5 2.5" dir="-0.5 -0.2 -1" diffuse=".7 .7 .7"/>
  <light pos="0 0 3" dir="0 0 -1" diffuse=".4 .4 .4"/>
  <geom name="table" type="box" pos="0.55 0 {tz-0.02}" size="0.55 0.45 0.02" material="table" contype="0" conaffinity="2" friction="{P['mu_table']} 0.01 0.001" priority="1"/>
  <geom name="floor" type="plane" pos="0 0 {tz-0.75}" size="3 3 .1" rgba=".3 .3 .32 1" contype="0" conaffinity="2"/>
  <geom name="base" type="cylinder" pos="0 0 {Z0/2}" size="0.065 {Z0/2}" rgba=".75 .75 .78 1" contype="0" conaffinity="0"/>
  {arm}
  <body name="box" pos="0.5 0 {tz+Hh}">
    <freejoint name="box"/>
    <geom name="box" type="box" size="{L} {W} {Hh}" mass="{P['box_mass']}" material="cardboard" contype="2" conaffinity="3" condim="4" friction="{P['mu_hand']} 0.02 0.001" solref="{P.get('box_tc', 0.02)} 1"/>
  </body>
</worldbody>
<actuator>{acts}</actuator>
</mujoco>'''
    return xml, hand_joints
