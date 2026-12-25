"""Builds the MuJoCo scene: Piper arm (kinematic chain from the modified-DH parameters, driven by the recorded
joint angles), parallel gripper with force-limited position-servo fingers, table plane and three rigid cups
(truncated cones, convex). All geometry is described once here and reused by the ray-cast renderer."""
import numpy as np

# modified DH of the AgileX Piper (checked against the recorded hand pose: 0.06 mm mean error)
DH_A = [0, 0, .28503, -.02198, 0, 0]
DH_ALPHA = [0, -np.pi / 2, 0, np.pi / 2, -np.pi / 2, np.pi / 2]
DH_D = [.123, 0, 0, .25075, 0, .091]
DH_OFF = list(np.radians([0, -172.22, -102.78, 0, 0, 0]))


def mdh(a, al, d, th):
    ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -sa * d], [st * sa, ct * sa, ca, ca * d], [0, 0, 0, 1]])


def fk(q):
    T = np.eye(4); out = []
    for i in range(6):
        T = T @ mdh(DH_A[i], DH_ALPHA[i], DH_D[i], q[i] + DH_OFF[i]); out.append(T)
    return out


def mat2quat(R):
    import mujoco
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel()); return q


def f3(v):
    return ' '.join(f'{x:.6g}' for x in v)


def frustum_mesh(r0, r1, h, n=32):
    """vertices of a frustum, base (radius r0) at z=0, top (r1) at z=h"""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = [(r0 * np.cos(t), r0 * np.sin(t), 0) for t in a] + [(r1 * np.cos(t), r1 * np.sin(t), h) for t in a]
    return np.array(v)


def robot_geoms(G):
    """robot collision/visual geometry: list of (body, kind, params, rgba-class) in body-local frames.
    body 0 = world/base, 1..6 = DH links, 7/8 = fingers (local frame = finger body)."""
    g = []
    g.append((0, 'cap', ((0, 0, 0.02), (0, 0, 0.10), 0.05), 'dark'))
    g.append((1, 'cap', ((0, 0, -0.03), (0, 0, 0.0), 0.045), 'dark'))
    g.append((2, 'cap', ((0, 0, -G['sh_l']), (0, 0, G['sh_l']), G['r_sh']), 'dark'))
    g.append((2, 'cap', ((0, 0, 0), (0.28503, 0, 0), G['r_up']), 'dark'))
    g.append((3, 'cap', ((0, 0, -G['el_l']), (0, 0, G['el_l']), G['r_el']), 'dark'))
    g.append((3, 'cap', ((-0.02198, 0, 0), (-0.02198, -0.25075 + G['fore_end'], 0), G['r_fore']), 'dark'))
    g.append((5, 'cap', ((0, 0, 0), (0, -0.091 + G['wr_end'], 0), G['r_wr']), 'dark'))
    g.append((6, 'box', ((0, G['gy'], G['gz']), (G['ghx'], G['ghy'], G['ghz'])), 'dark'))
    g.append((6, 'box', ((G['camx'], G['camy'], G['camz']), (G['camhx'], G['camhy'], G['camhz'])), 'silver'))
    # fingers: tapered prisms whose inner face is at the finger body origin (finger body slides along +-y6)
    for b, s in ((7, 1), (8, -1)):
        g.append((b, 'poly', finger_verts(G, s), 'dark'))
    return g


def finger_verts(G, s):
    """trapezoid in the x6-z6 plane (wide at the gripper body, narrow at the tip), thickness fw along y6"""
    z0, z1 = G['fz0'], G['fz1']
    x0, x1 = G['fhx'], G.get('fhx_tip', G['fhx'])
    xc = G.get('fx_tip', 0.0)
    v = []
    for y in (0.0, s * G['fw']):
        v += [(-x0, y, z0), (x0, y, z0), (xc - x1, y, z1), (xc + x1, y, z1)]
    return np.array(v)


_HULL = {}


def hull_planes(V):
    """A, b with A x <= b for the convex hull of V (cached by vertex bytes)"""
    key = np.asarray(V, float).round(9).tobytes()
    if key not in _HULL:
        from scipy.spatial import ConvexHull
        h = ConvexHull(V)
        eq = h.equations  # n.x + c <= 0
        # merge duplicate planes
        u = np.unique(eq.round(9), axis=0)
        _HULL[key] = (u[:, :3].copy(), -u[:, 3].copy())
    return _HULL[key]


def build_xml(P, cups0):
    """P: parameter dict. cups0: list of (x, y, z, quat) initial cup poses."""
    G = P['geo']; C = P['cup']; ph = P['phys']
    gb = {i: [] for i in range(9)}
    meshes = []
    for k, (b, kind, prm, cls) in enumerate(robot_geoms(G)):
        rgba = '0.08 0.08 0.08 1' if cls == 'dark' else '0.75 0.75 0.78 1'
        fr = f'friction="{ph["mu_finger"]} {ph["torsion"]} 0.0001"' if b >= 7 else f'friction="{ph["mu_robot"]} 0.005 0.0001"'
        common = f'name="rg{k}" priority="1" contype="2" conaffinity="0" condim="{ph["condim"]}" {fr} rgba="{rgba}" solref="{ph["solref_r"]}" solimp="{ph["solimp"]}"'
        if kind == 'cap':
            gb[b].append(f'<geom type="capsule" fromto="{f3(prm[0])} {f3(prm[1])}" size="{max(abs(prm[2]), 0.002):.6g}" {common} mass="0.1"/>')
        elif kind == 'poly':
            meshes.append(f'<mesh name="rm{k}" vertex="{" ".join(f3(v) for v in prm)}"/>')
            gb[b].append(f'<geom type="mesh" mesh="rm{k}" {common} mass="0.02"/>')
        else:
            gb[b].append(f'<geom type="box" pos="{f3(prm[0])}" size="{f3(np.maximum(np.abs(prm[1]), 0.002))}" {common} mass="0.05"/>')
    # chain
    xml_chain = ''
    closers = ''
    for i in range(6):
        T = mdh(DH_A[i], DH_ALPHA[i], DH_D[i], DH_OFF[i])
        xml_chain += (f'<body name="link{i+1}" pos="{f3(T[:3,3])}" quat="{f3(mat2quat(T[:3,:3]))}">'
                      f'<inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/><joint name="j{i+1}" type="hinge" axis="0 0 1" armature="{ph["arm_armature"]}" damping="0" limited="false"/>'
                      + ''.join(gb[i + 1]) + '\n')
        closers += '</body>'
    fingers = ''
    for b, s in ((7, 1), (8, -1)):
        fingers += (f'<body name="finger{b-6}" pos="0 0 0"><inertial pos="0 0 0.1" mass="0.05" diaginertia="2e-5 2e-5 2e-5"/><joint name="jf{b-6}" type="slide" axis="0 {s} 0" range="0 0.06" limited="true" '
                    f'damping="{ph["finger_damp"]}" armature="0.01"/>' + ''.join(gb[b]) + '</body>')
    xml_chain = xml_chain.replace(closers, '') if False else xml_chain
    # insert fingers into link6 (last opened body)
    xml_chain += fingers + closers
    # cups
    r0, r1, h = C['r0'], C['r1'], C['h']
    verts = frustum_mesh(r0, r1, h, 32)
    cupxml = ''
    for k, (x, y, z, q) in enumerate(cups0):
        cupxml += (f'<body name="cup{k}" pos="{x:.6g} {y:.6g} {z:.6g}" quat="{f3(q)}"><freejoint name="cupj{k}"/>'
                   f'<geom name="cupg{k}" type="mesh" mesh="cupmesh" mass="{C["mass"]}" contype="1" conaffinity="3" condim="{ph["condim"]}" '
                   f'friction="{ph["mu_cup"]} {ph["torsion"]} 0.0001" solref="{ph["solref"]}" solimp="{ph["solimp"]}" rgba="0.95 0.95 0.92 1"/></body>\n')
    xml = f'''<mujoco model="piper_cups">
<compiler angle="radian" autolimits="true"/>
<option timestep="{ph["dt"]}" gravity="0 0 -9.81" cone="elliptic" impratio="{ph["impratio"]}" integrator="implicitfast" noslip_iterations="{ph.get('noslip',0)}"/>
<asset><mesh name="cupmesh" vertex="{' '.join(f3(v) for v in verts)}" inertia="shell"/>{''.join(meshes)}</asset>
<worldbody>
<geom name="table" type="plane" priority="1" pos="0 0 {P['table_z']:.6g}" size="2 2 0.1" contype="1" conaffinity="1" friction="{ph["mu_table"]} {ph["torsion"]} 0.0001" condim="{ph["condim"]}" solref="{ph["solref"]}" solimp="{ph["solimp"]}" rgba="0.6 0.6 0.6 1"/>
{''.join(gb[0])}
{xml_chain}
{cupxml}
</worldbody>
<equality><joint joint1="jf2" joint2="jf1" polycoef="0 1 0 0 0" solref="0.004 1"/></equality>
<actuator>
<position name="af1" joint="jf1" kp="{ph["finger_kp"]}" forcerange="-{ph["finger_fmax"]} {ph["finger_fmax"]}" ctrlrange="-0.02 0.07"/>
</actuator>
</mujoco>'''
    return xml
