"""Pictures and masks: every pixel is a ray cast (mujoco.mj_multiRay, CPU only)
into a visual copy of the scene, posed from the simulated state."""
import numpy as np, cv2, mujoco
from scipy.spatial.transform import Rotation as Ro
import physics as ph, scene
from scene import CAMPOS, CAM, W, H, ray_dirs, on_plane

UA = [0, -.425, -.39225, 0, 0, 0]; UD = [.089159, 0, 0, .10915, .09465, .0823]; UAL = [np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0]
def ur5(q):
    T = np.eye(4); o = [T]
    for i in range(6):
        c, s, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(UAL[i]), np.sin(UAL[i])
        T = T @ np.array([[c, -s*ca, s*sa, UA[i]*c], [s, c*ca, -c*sa, UA[i]*s], [0, sa, ca, UD[i]], [0, 0, 0, 1]]); o.append(T)
    return o

# colours (BGR) as they look in the camera image under full light
COL = dict(green=(102, 244, 186), orange=(62, 158, 262), white=(285, 298, 304), dark=(94, 107, 110), black=(52, 56, 56), blue=(246, 236, 200), grey=(136, 146, 146),
           silver=(176, 186, 188), wood=(150, 200, 226), conn=(120, 165, 105), cable=(88, 88, 90), bolt=(215, 220, 220), hole=(60, 62, 64))
def f(v): return ' '.join('%.5g' % x for x in np.ravel(v))
class B:
    def __init__(s): s.a = []; s.g = []; s.n = 0
    def geom(s, mat, typ, **k):
        s.n += 1; return f'<geom name="{mat}:{s.n}" type="{typ}" ' + ' '.join(f'{a}="{f(b) if not isinstance(b, str) else b}"' for a, b in k.items()) + '/>'
    def prism(s, mat, poly, y0, y1):
        """convex polygon in the x-z plane extruded along y"""
        s.n += 1; p = np.array(poly, float); v = np.r_[np.c_[p[:, 0], 0*p[:, 0] + y0, p[:, 1]], np.c_[p[:, 0], 0*p[:, 0] + y1, p[:, 1]]]
        s.a.append(f'<mesh name="m{s.n}" vertex="{f(v)}"/>'); return f'<geom name="{mat}:{s.n}" type="mesh" mesh="m{s.n}"/>'

def cyl(b, mat, a, c, r, cap=False): return b.geom(mat, 'capsule' if cap else 'cylinder', fromto=np.r_[a, c], size=[r])
def arm_geoms(b):
    """tubes of the UR5, one list per DH frame"""
    g = [[] for _ in range(7)]
    g[0] += [cyl(b, 'silver', [0, 0, 0], [0, 0, .024], .075), cyl(b, 'grey', [0, 0, .02], [0, 0, .10], .060)]
    def cap(z0, z1, r, x=0.):      # shallow light-blue dome from z0 to z1
        d = np.sign(z1 - z0); return [cyl(b, 'blue', [x, 0, z0], [x, 0, z1 - d*.014], r), b.geom('blue', 'ellipsoid', pos=[x, 0, z1 - d*.014], size=[r*.985, r*.985, .014])]
    g[1] += [cyl(b, 'grey', [0, -.06, 0], [0, .05, 0], .0595), cyl(b, 'grey', [0, 0, -.045], [0, 0, .066], .0595)] + cap(-.045, -.078, .0605)
    # frame 2 sits at the elbow, x axis along the upper arm (shoulder at +.425)
    g[2] += [cyl(b, 'grey', [.425, 0, .068], [.425, 0, .150], .0595), cyl(b, 'grey', [.425, 0, .136], [0, 0, .136], .0535), cyl(b, 'grey', [0, 0, .068], [0, 0, .150], .0535)] + cap(.150, .195, .0605, .425) + cap(.150, .192, .0545)
    g[3] += [cyl(b, 'grey', [.39225, 0, -.030], [.39225, 0, .066], .0500), cyl(b, 'grey', [.39225, 0, .0165], [0, 0, .0165], .0400), cyl(b, 'grey', [0, 0, -.003], [0, 0, .057], .0378), cyl(b, 'black', [0, 0, .057], [0, 0, .061], .0368)] + cap(-.030, -.060, .0510, .39225) + cap(-.003, -.052, .0400)
    g[4] += [cyl(b, 'grey', [0, 0, 0], [0, 0, .045], .0378), cyl(b, 'grey', [0, -.047, 0], [0, 0, 0], .0378), cyl(b, 'black', [0, 0, .045], [0, 0, .049], .0368)] + cap(.0, -.050, .0400)
    g[5] += [cyl(b, 'grey', [0, 0, .004], [0, 0, .044], .0378), cyl(b, 'grey', [0, 0, 0], [0, .045, 0], .0378), cyl(b, 'black', [0, 0, .044], [0, 0, .049], .0368)] + cap(.004, -.050, .0405)
    g[6] += [cyl(b, 'silver', [0, 0, -.033], [0, 0, 0], .0376)]
    return g
def gripper_geoms(b):
    g = [b.geom('dark', 'box', pos=[.004, 0, .050], size=[.073, .025, .034]), b.geom('black', 'box', pos=[-.006, 0, .011], size=[.066, .0262, .011]), b.geom('black', 'box', pos=[.0, 0, .020], size=[.040, .0258, .012])]
    for y in (-.012, .004): g += [b.geom('conn', 'box', pos=[.088, y, .012], size=[.007, .0055, .017]), cyl(b, 'cable', [.088, y, 0], [.094, y, -.05], .0030, True), cyl(b, 'cable', [.094, y, -.05], [.112, y*1.6, -.13], .0030, True), cyl(b, 'cable', [.112, y*1.6, -.13], [.120, y*2.5, -.26], .0030, True)]
    for x in (-.050, -.030, -.010, .010, .030): g.append(cyl(b, 'bolt', [x, -.0245, .072], [x, -.0256, .072], .0018))
    g.append(cyl(b, 'bolt', [.004, -.0245, .048], [.004, -.0256, .048], .0036))
    return g
def finger_geoms(b, s):
    """fin-ray finger in the pad frame origin z=0 at the flange, and its white holder"""
    F = [b.prism('orange', [(0, .096), (0, .245), (s*.008, .2455), (s*.0400, .158), (s*.0400, .096)], -.0112, .0112)]; Hd = []
    pl = [(s*.0015, .085), (s*.030, .083), (s*.0455, .106), (s*.0455, .120), (s*.0395, .161), (s*.0325, .163), (s*.0015, .126)]
    for y in (-.0135, .0112): Hd.append(b.prism('white', pl, y, y + .0023))
    Hd.append(b.prism('white', [(s*.0015, .084), (s*.030, .083), (s*.030, .088), (s*.0015, .088)], -.0112, .0112))
    Hd.append(b.prism('white', [(s*.0290, .083), (s*.0455, .106), (s*.0455, .118), (s*.0415, .118), (s*.0285, .088)], -.0135, .0135))
    for x, z in ((.010, .115), (.036, .112), (.0355, .154)): Hd.append(cyl(b, 'hole', [s*x, -.0130, z], [s*x, -.0138, z], .0017))
    return F, Hd

def visual_model(tree_pose, nf=48):
    b = B(); P = ph.PHYS; bodies = []
    def body(n, gs): bodies.append(f'<body name="{n}" mocap="true">' + '\n'.join(gs) + '</body>')
    mug = ph.mug_xml(P, nf).replace('class="mug"', '')
    bodies.append(f'<body name="mug" mocap="true">{mug}</body>')
    for i, g in enumerate(arm_geoms(b)): body(f'arm{i}', g)
    body('grip', gripper_geoms(b))
    for s, n in ((1, 'p'), (-1, 'n')): F, Hd = finger_geoms(b, s); body(f'fing_{n}', F); body(f'hold_{n}', Hd)
    tree = ph.tree_xml(tree_pose, P).replace('class="wood"', '')
    xml = f'<mujoco><compiler angle="radian" inertiafromgeom="true"/><asset>{"".join(b.a)}</asset><worldbody>{tree}{"".join(bodies)}</worldbody></mujoco>'
    return mujoco.MjModel.from_xml_string(xml)

class Renderer:
    def __init__(s, phys_model, tree_pose):
        s.pm = phys_model; s.pd = mujoco.MjData(phys_model); s.m = visual_model(tree_pose); s.d = mujoco.MjData(s.m)
        s.kind = []; bid = s.m.geom_bodyid
        for i in range(s.m.ngeom):
            n = s.m.geom(i).name; bn = s.m.body(bid[i]).name; s.kind.append('mug' if bn == 'mug' else 'tree' if bn in ('tree', 'post') else n.split(':')[0])
        s.kind = np.array(s.kind); s.isdow = np.array([s.m.geom(i).name.startswith('dowel') for i in range(s.m.ngeom)]); s.gname = [s.m.geom(i).name for i in range(s.m.ngeom)]
        s.robot = ~np.isin(s.kind, ('mug', 'tree')); s.mugw = np.array([n.startswith('w') and n[1:].isdigit() for n in s.gname])
    def pose(s, qpos, joints=None):
        m, d, pm, pd = s.m, s.d, s.pm, s.pd; pd.qpos[:] = qpos; mujoco.mj_kinematics(pm, pd)
        def put(n, p, q): i = m.body(n).mocapid[0]; d.mocap_pos[i] = p; d.mocap_quat[i] = q
        def get(n): i = pm.body(n).id; return pd.xpos[i].copy(), pd.xquat[i].copy()
        put('mug', *get('mug')); fp, fq = get('flange'); put('grip', fp, fq)
        for n in 'pn':
            put('hold_' + n, *get('car_' + n)); p, q = get('pad_' + n); Rm = Ro.from_quat(q[[1, 2, 3, 0]]); put('fing_' + n, p - Rm.apply([0, 0, ph.PHYS['zpiv']]), q)
        if joints is not None:
            for i, T in enumerate(ur5(joints)): put(f'arm{i}', T[:3, 3], ph.quat(T[:3, :3]))
        else:
            for i in range(7): put(f'arm{i}', [0, 0, -5], [1, 0, 0, 0])
        mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d) if False else None; return s
    def cast(s, org, D, normals=False):
        D = np.ascontiguousarray(D.reshape(-1, 3), dtype=float); n = len(D); g = np.full(n, -1, np.int32); t = np.zeros(n); N = np.zeros(3 * n) if normals else None
        mujoco.mj_multiRay(s.m, s.d, np.asarray(org, float), D.ravel(), None, 1, -1, g, t, N, n, 20.); g[t < 0] = -1; t[g < 0] = 1e9
        return g, t, (N.reshape(-1, 3) if normals else None)

    def mug_mask(s, SS=3):
        """visible part of the mug, with the conventions of the given masks: the
        openings of the handle and the thin branch across it are filled, the outline
        is about one pixel generous; robot and post hide the mug"""
        T = s.d.mocap_pos[s.m.body('mug').mocapid[0]]; q = s.d.mocap_quat[s.m.body('mug').mocapid[0]]; R = Ro.from_quat(q[[1, 2, 3, 0]]).as_matrix(); out = np.zeros((H, W), bool)
        P = np.concatenate([scene.proj(X @ R.T + T) for X in scene._MH]); lo = np.floor(P.min(0)).astype(int) - 3; hi = np.ceil(P.max(0)).astype(int) + 4
        x0, y0, x1, y1 = max(lo[0], 0), max(lo[1], 0), min(hi[0], W), min(hi[1], H)
        if x1 - x0 < 2 or y1 - y0 < 2: return out
        sil = scene.mug_sil(T, R, (x0, y0, x1 - x0, y1 - y0)); o = (np.arange(SS) + .5) / SS - .5
        u = (np.arange(x0, x1)[:, None] + o).ravel(); v = (np.arange(y0, y1)[:, None] + o).ravel(); U, Vv = np.meshgrid(u, v); D = ray_dirs(U, Vv); g, t, _ = s.cast(CAMPOS, D)
        c = np.linalg.norm(T + R @ [0, 0, .044] - CAMPOS); k = s.kind[g]; hide = (g >= 0) & (s.robot[g] | ((k == 'tree') & ~s.isdow[g])) & (t < c + .03)
        # a ray that meets the robot first may still have had only the rim fringe in front
        hide = cv2.resize(hide.reshape(U.shape).astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        out[y0:y1, x0:x1] = (sil > .5) & (hide < .5); return out
