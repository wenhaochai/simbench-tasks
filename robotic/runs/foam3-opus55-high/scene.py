"""Scene constants fitted from the three dev videos (see NOTES.md) and the MJCF model builder."""
import numpy as np

# ---------------- camera (pinhole, world = base frame of the right arm, z up) -------------
CAM_ROTVEC = np.array([-1.52981e-01, -3.033739e+00, 5.97562e-01])
CAM_T = np.array([4.74323e-01, 1.22981e-01, 8.83658e-01])
CAM_F = 310.279277
CAM_CX, CAM_CY = 320.0, 240.0
W, H = 640, 480

# base of the left arm in the right-arm base frame: x, y, z, yaw
LEFT_BASE = np.array([0.907133, -0.045601, 0.0, -3.216518])
TABLE_Z = 0.0047

# ---------------- arm kinematics (WidowX AI, fitted exactly to joints -> hand) --------------
# joint i: translate P[i] in the previous frame, then rotate about AX[i]
AX = [(2, 1), (1, 1), (1, -1), (1, -1), (2, -1), (0, 1)]
P = np.array([[0, 0, 0.05175], [0.02, 0, 0.05175], [-0.264, 0, 0], [0.245, 0, 0.06],
              [0.06775, 0, 0], [0.03, 0, 0], [0.155012, 0, 0]])

# ---------------- foam box --------------------------------------------------------------------
BOX = np.array([0.327, 0.340, 0.118])        # a (long), b, h (flat height); fitted to first + last frames


def rotm(axis, ang):
    a, s = axis
    c, sn = np.cos(s * ang), np.sin(s * ang)
    if a == 0:
        return np.array([[1, 0, 0], [0, c, -sn], [0, sn, c]])
    if a == 1:
        return np.array([[c, 0, sn], [0, 1, 0], [-sn, 0, c]])
    return np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])


def rotvec_to_mat(r):
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


CAM_R = rotvec_to_mat(CAM_ROTVEC)          # world -> camera (x right, y down, z forward)
CAM_EYE = -CAM_R.T @ CAM_T


def project(X, R=CAM_R, t=CAM_T, f=CAM_F, cx=CAM_CX, cy=CAM_CY):
    pc = X @ R.T + t
    return np.c_[f * pc[:, 0] / pc[:, 2] + cx, f * pc[:, 1] / pc[:, 2] + cy], pc[:, 2]


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def mat2quat(R):
    w = np.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    q = np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    return q / np.linalg.norm(q)


def quat2mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def fk(q, side):
    """q (6,) -> list of 8 (R, p) world frames: base, after joint 0..5, tool point."""
    if side == 'right':
        R, p = np.eye(3), np.zeros(3)
    else:
        R, p = Rz(LEFT_BASE[3]), LEFT_BASE[:3].copy()
    out = [(R, p)]
    for i in range(6):
        p = p + R @ P[i]
        R = R @ rotm(AX[i], q[i])
        out.append((R, p))
    out.append((R, p + R @ P[6]))
    return out


# ---------------- collision / visual geometry of one arm (link-frame primitives) -------------
# (link index 0..6 = body after base/joint, type, size, pos, quat-or-fromto)
def arm_geoms(prm=None):
    prm = {} if prm is None else prm
    gb = prm.get('grip_body', (0.042, 0.045, 0.038, 0.045))
    fl = prm.get('finger', (0.033, 0.011, 0.018))
    tp = prm.get('tip', (0.012, 0.008, 0.010))
    g = []
    # link 0 = base (static), link k = body after joint k-1
    g.append((0, 'cylinder', '0.055 0.035', '0 0 0.035', None))
    g.append((1, 'cylinder', '0.045 0.03', '0 0 0.02', None))
    g.append((2, 'cylinder', '0.042 0.045', '0 0 0', '0.7071 0.7071 0 0'))       # shoulder motor (axis y)
    g.append((2, 'capsule', '0.028', None, '0 0 0 -0.264 0 0'))                    # upper arm
    g.append((3, 'cylinder', '0.038 0.04', '0 0 0', '0.7071 0.7071 0 0'))         # elbow motor
    g.append((3, 'capsule', '0.024', None, '0 0 0 0.245 0 0.06'))                  # forearm
    g.append((4, 'cylinder', '0.032 0.035', '0 0 0', '0.7071 0.7071 0 0'))        # wrist pitch motor
    g.append((4, 'capsule', '0.03', None, '0 0 0 0.06775 0 0'))
    g.append((5, 'capsule', '0.03', None, '0 0 0 0.03 0 0'))
    # link 6: roll joint at x=0, tool point at x=0.155
    g.append((6, 'box', f'{gb[0]} {gb[1]} {gb[2]}', f'{gb[3]} 0 0', None))        # gripper body
    fe = prm.get('finger_end', 0.151)
    g.append((6, 'box', f'{fl[0]} {fl[1]} {fl[2]}', f'{fe - fl[0]} 0 0', 'finger'))  # closed fingers
    g.append((6, 'box', f'{tp[0]} {tp[1]} {tp[2]}', f'{0.156 - tp[0]} 0 0', 'finger'))  # finger tips
    g.append((6, 'box', '0.022 0.014 0.022', '0.065 0.075 0', None))              # wrist camera
    return g


def base_pose(side, prm=None):
    d = np.zeros(3) if prm is None else np.asarray(prm.get('rb' if side == 'right' else 'lb', (0, 0, 0)), float)
    if side == 'right':
        p, yaw = np.zeros(3), 0.0
    else:
        p, yaw = LEFT_BASE[:3].copy(), LEFT_BASE[3]
    p = p + np.array([d[0], d[1], 0.0])
    return p, yaw + d[2]


def arm_xml(side, prm=None):
    bp, yaw = base_pose(side, prm)
    bq = mat2quat(Rz(yaw))
    pd = prm is not None and prm.get('pd', False)
    geoms = arm_geoms(prm)

    def gx(link):
        s = ''
        for (l, typ, size, pos, q) in geoms:
            if l != link:
                continue
            a = f'type="{typ}" size="{size}" class="robot"'
            if q == 'finger':
                q = None
                if prm is not None and prm.get('mu_finger'):
                    a += f' friction="{prm["mu_finger"]} 0.005 0.0001"'
            if typ == 'capsule':
                a += f' fromto="{q}"'
            else:
                a += f' pos="{pos}"' + (f' quat="{q}"' if q else '')
            s += f'<geom {a}/>'
        return s
    axn = {0: '1 0 0', 1: '0 1 0', 2: '0 0 1'}
    xml = f'<body name="{side}_base" pos="{bp[0]} {bp[1]} {bp[2]}" quat="{bq[0]} {bq[1]} {bq[2]} {bq[3]}">' + gx(0)
    close = '</body>'
    for i in range(6):
        a, s = AX[i]
        ax = ' '.join(str(s * float(v)) for v in axn[a].split())
        arm = 0.05 if pd else 50
        xml += (f'<body name="{side}_l{i+1}" pos="{P[i][0]} {P[i][1]} {P[i][2]}" gravcomp="1">'
                f'<joint name="{side}_j{i}" axis="{ax}" armature="{arm}" damping="0"/>'
                f'<inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>' + gx(i + 1))
        close += '</body>'
    xml += f'<site name="{side}_tool" pos="{P[6][0]} 0 0" size="0.005"/>'
    return xml + close


# carved regions of the foam insert in the box frame (x along a, y along b, z up when flat)
CARVE = dict(cav=(-0.12, 0.12, -0.09, 0.10, 0.035),          # cavity x0 x1 y0 y1, floor thickness
             slitL=(0.02, 0.08, 0.095, 0.122, 0.012),         # slit by the -y wall: x0 x1 |y| inner |y| outer, bottom
             slitR=(0.02, 0.08, 0.08, 0.105, 0.012),          # slit by the +y wall
             nlz=None,                                        # window from the -y face into slitL above this z
             nl=(-0.03, 0.08, 0.027, -0.01),                  # (old) notch in the -y face: x0 x1 depth zbottom
             nr=(-0.13, -0.075, 0.022, 0.04))                 # notch at the +y top edge: x0 x1 depth zbottom


def carves(dims=BOX, prm=None):
    a, b, h = dims
    c = dict(CARVE)
    if prm:
        c.update({k: v for k, v in prm.items() if k in CARVE})
    cx0, cx1, cy0, cy1, fl = c['cav']
    out = [((cx0, cx1), (cy0, cy1), (-h / 2 + fl, h / 2))]
    sx0, sx1, si, so, sb = c['slitL']
    out.append(((sx0, sx1), (-so, -si), (-h / 2 + sb, h / 2)))
    if c['nlz'] is not None:
        out.append(((sx0, sx1), (-b / 2, -si), (c['nlz'], h / 2)))
    rx0, rx1, ri, ro, rb = c['slitR']
    out.append(((rx0, rx1), (ri, ro), (-h / 2 + rb, h / 2)))
    if c['nl'] is not None:
        lx0, lx1, ld, lz = c['nl']
        out.append(((lx0, lx1), (-b / 2, -b / 2 + ld), (lz, h / 2)))
    if c['nr'] is not None:
        nx0, nx1, nd, nz = c['nr']
        out.append(((nx0, nx1), (b / 2 - nd, b / 2), (nz, h / 2)))
    return out


def box_parts(dims=BOX, cv=None):
    """solid cuboids (center, halfsize) = outer box minus carved regions, greedily merged."""
    a, b, h = dims
    cv = carves(dims) if cv is None else cv
    br = [sorted(set([-a / 2, a / 2] + [v for c in cv for v in c[0]])),
          sorted(set([-b / 2, b / 2] + [v for c in cv for v in c[1]])),
          sorted(set([-h / 2, h / 2] + [v for c in cv for v in c[2]]))]
    br = [np.clip(np.array(x), -d / 2, d / 2) for x, d in zip(br, dims)]
    br = [np.unique(x) for x in br]
    nx, ny, nz = len(br[0]) - 1, len(br[1]) - 1, len(br[2]) - 1
    solid = np.ones((nx, ny, nz), bool)
    mids = [(x[1:] + x[:-1]) / 2 for x in br]
    for (cx, cy, cz) in cv:
        ix = (mids[0] > cx[0]) & (mids[0] < cx[1])
        iy = (mids[1] > cy[0]) & (mids[1] < cy[1])
        iz = (mids[2] > cz[0]) & (mids[2] < cz[1])
        solid[np.ix_(ix, iy, iz)] = False
    used = np.zeros_like(solid)
    parts = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                if not solid[i, j, k] or used[i, j, k]:
                    continue
                i2 = i
                while i2 + 1 < nx and solid[i2 + 1, j, k] and not used[i2 + 1, j, k]:
                    i2 += 1
                j2 = j
                while j2 + 1 < ny and np.all(solid[i:i2 + 1, j2 + 1, k] & ~used[i:i2 + 1, j2 + 1, k]):
                    j2 += 1
                k2 = k
                while k2 + 1 < nz and np.all(solid[i:i2 + 1, j:j2 + 1, k2 + 1] & ~used[i:i2 + 1, j:j2 + 1, k2 + 1]):
                    k2 += 1
                used[i:i2 + 1, j:j2 + 1, k:k2 + 1] = True
                lo = np.array([br[0][i], br[1][j], br[2][k]])
                hi = np.array([br[0][i2 + 1], br[1][j2 + 1], br[2][k2 + 1]])
                parts.append((tuple((lo + hi) / 2), tuple((hi - lo) / 2)))
    return parts


def _solref_r(prm):
    if prm.get('k_r'):
        return f"{-prm['k_r']} {-prm.get('b_r', 2 * np.sqrt(prm['k_r'] * 0.3))}"
    return f"{prm['solref_r']} 1"


def build_xml(box_pos, box_quat, prm):
    parts = box_parts(BOX, prm.get('carves') or carves(BOX, prm))
    vols = [8 * np.prod(hs) for _, hs in parts]
    dens = prm['mass'] / sum(vols)
    bg = ''.join(f'<geom type="box" class="foam" pos="{c[0]} {c[1]} {c[2]}" size="{s[0]} {s[1]} {s[2]}" density="{dens}"/>'
                 for c, s in parts)
    return f'''<mujoco model="foam_tip">
<compiler angle="radian" autolimits="true"/>
<option timestep="{prm['dt']}" integrator="implicitfast" cone="elliptic" impratio="{prm['impratio']}"/>
<visual><global offwidth="{W}" offheight="{H}"/><quality shadowsize="2048"/><headlight ambient="0.25 0.25 0.25" diffuse="0.35 0.35 0.35" specular="0.05 0.05 0.05"/></visual>
<default>
  <default class="robot"><geom contype="1" conaffinity="2" priority="1" condim="4" friction="{prm['mu_robot']} 0.005 0.0001" rgba="0.08 0.08 0.09 1" solref="{_solref_r(prm)}" solimp="{prm.get('solimp_r', '0.9 0.95 0.001')}" margin="{prm.get('gap_r', 0)}" gap="{2*prm.get('gap_r', 0)}"/></default>
  <default class="foam"><geom contype="2" conaffinity="5" friction="{prm['mu_table']} 0.005 0.0001" rgba="0.88 0.9 0.93 1" solref="{prm['solref']} 1" solimp="0.9 0.95 0.001" condim="4"/></default>
</default>
<asset><texture name="wood" type="2d" builtin="flat" rgb1="0.72 0.55 0.38" width="16" height="16"/>
<material name="wood" texture="wood"/></asset>
<worldbody>
<light pos="0.3 0.3 2.0" dir="0.1 -0.15 -1" diffuse="0.55 0.55 0.55" castshadow="true"/>
<light pos="0.45 0.6 1.5" dir="0 -0.4 -1" diffuse="0.3 0.3 0.3" castshadow="false"/>
{camera_xml()}
<geom name="table" type="box" pos="0.45 0 {TABLE_Z - 0.02}" size="0.75 0.6 0.02" contype="4" conaffinity="2" friction="{prm['mu_table']} 0.005 0.0001" material="wood"/>
<body name="foam" pos="{box_pos[0]} {box_pos[1]} {box_pos[2]}" quat="{box_quat[0]} {box_quat[1]} {box_quat[2]} {box_quat[3]}">
<freejoint name="foam"/>{bg}</body>
{arm_xml('left', prm)}
{arm_xml('right', prm)}
</worldbody>
{actuator_xml(prm)}
</mujoco>'''


KP = np.array([400., 400., 300., 150., 100., 100.])
KV = np.array([20., 20., 12., 5., 3., 3.])
TAU = np.array([40., 40., 30., 15., 10., 10.])


def actuator_xml(prm):
    """joint servos of the arms: force = kp (ctrl - q) - kv qdot, ctrl = q_ref + kv/kp qdot_ref, clamped."""
    if not prm.get('pd', False):
        return ''
    kp = KP * prm.get('kp_scale', 1.0)
    kv = KV * prm.get('kv_scale', 1.0)
    tau = TAU * prm.get('tau_scale', 1.0)
    a = '<actuator>'
    for side in ('left', 'right'):
        for i in range(6):
            ts = prm.get('tau_' + side[0], 1.0)
            a += (f'<general name="{side}_a{i}" joint="{side}_j{i}" gainprm="{kp[i]}" biastype="affine" '
                  f'biasprm="0 {-kp[i]} {-kv[i]}" forcelimited="true" forcerange="{-tau[i]*ts} {tau[i]*ts}"/>')
    return a + '</actuator>'


def camera_xml(name='rec', R=None, eye=None, f=CAM_F):
    R = CAM_R if R is None else R
    eye = CAM_EYE if eye is None else eye
    fovy = np.degrees(2 * np.arctan(H / 2 / f))
    x, y = R[0], -R[1]
    return (f'<camera name="{name}" pos="{eye[0]} {eye[1]} {eye[2]}" fovy="{fovy}" '
            f'xyaxes="{x[0]} {x[1]} {x[2]} {y[0]} {y[1]} {y[2]}"/>')
