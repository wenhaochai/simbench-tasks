import numpy as np
from scipy.spatial.transform import Rotation
from scene import params, RADIUS
from kinematics import recover
# Finger cluster center, thumb and finger clearances, splay and distal travel.
RIGHT = np.array([
    0.14284464308543968, 0.03661904066956546, -0.05323111965523104,
    0.024374801390219858, 0.03368850282205493, 1.2039465837598364,
    0.007055855167851539, 0.9324200498809022, -0.0021416382981382124,
])
# Grip-frame offset, opposing clearances, and angular offsets during closure.
LEFT = np.array([
    -0.009314008335505254, 0.002863362211333334, -0.005874229962030103,
    0.019504376191336884, 0.013047234878131163, 0.7392502917711166,
    -0.47855614812661346, -0.4200529464365731, -0.04215723792291082,
    -0.030752586497921407, 0.04184934293225129,
])
# Contact lengths of the opposed digits and the lateral excursion of the thumb.
PAD = np.array([
    0.028431701319319467, 0.02599482672675555, -0.003779576389043181,
])
# Longitudinal travel of the thumb and opposing fingers as their joints flex.
EXTEND = np.array([
    0.011088899837549581, -0.012284030477342934, 0.03721046759514656,
])
# Transverse pad normal and thumb and finger travel per radian.
DIGIT = np.array([
    0.08556872492160623, 0.5419138996607353, 0.046868460972046944,
    0.05255283994408136,
])
# Coupling of basal thumb and finger rotations to the pressure surfaces.
ROCK = np.array([
    2.3789424062140796, 0.587578552076842, 0.8080343396264315,
    -1.2002002319927918, -0.5398990652280652, 0.4110421584791903,
])

FINGERTIP = np.array([[ 0.01678, -0.0057 ,  0.00571],
 [-0.02132, -0.03548, -0.01588],
 [-0.01422, -0.00825,  0.00809],
 [ 0.03463,  0.01943, -0.0016 ]])

THUMB_TIP = np.array([[-0.03031,  0.01886, -0.00372],
 [ 0.04617,  0.04391,  0.03227],
 [ 0.02578,  0.00851, -0.00204],
 [ 0.00911, -0.00811,  0.00316],
 [ 0.02421, -0.03478, -0.00791]])

THUMB_HINGE = np.array([[-0.01726,  0.01169, -0.00825],
 [-0.01086,  0.00604,  0.02   ],
 [ 0.01185,  0.01006,  0.00627],
 [ 0.00699, -0.00469,  0.00935],
 [ 0.01079, -0.03954, -0.00306]])
PALM_CENTER = np.array([-0.026911,  0.041549,  0.00121 ])
PALM_AXES = np.array([[ 0.555535,  0.826696, -0.089184],
 [-0.789633,  0.558127,  0.254901],
 [ 0.260501, -0.071184,  0.962846]])
PALM_RADII = np.array([0.039011, 0.036429])
PALM_SCREWS = np.array([[0.022953, 0.003613, 0.004   ],
 [0.013152, 0.02627 , 0.004   ]])
# Thumb abduction rotation and displacement from opposition about its basal joint.
OPPOSITION = np.array([
    -0.04880665479644006, 0.0010099319980867107, 0.14284831405125703,
    0.0019413178213259577, -0.0032661800335225854, 0.00018685279197538191,
])
# Each link has a rigid transform and a list of local surface primitives.
BLACK = (0.105, 0.109, 0.115)
WHITE = (0.9, 0.885, 0.85)
SILVER = (0.55, 0.57, 0.56)

def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-10)

def segment_frame(a,b,wide):
    axis = b-a
    z = unit(axis)
    z = np.where(np.linalg.norm(axis,axis=-1,keepdims=True)>1.e-10,z,[0.,0.,1.])
    width = wide-z*np.sum(z*wide,axis=-1,keepdims=True)
    singular = np.linalg.norm(width,axis=-1)<1.e-8
    if singular.any():
        fallback = np.eye(3)[np.argmin(np.abs(z[singular]),axis=-1)]
        width[singular] = fallback-z[singular]*np.sum(fallback*z[singular],axis=-1,keepdims=True)
    x = unit(width)
    return (a+b)*.5, np.stack([x,np.cross(z,x),z],axis=-1)

def hand_links(robot):
    links = []
    n = len(robot['t'])

    def add(name, xyz, mat, shapes):
        links.append((name, xyz, mat, shapes))
    # primitive tuple: type, local center, size, color, collision enabled

    def shape(typ, pos, size, color, collide=False):
        return (typ, pos, size, color, collide)
    for side in ['right', 'left']:
        P = robot['hand_' + side]
        A = Rotation.from_euler('xyz', robot['hand_rot_' + side]).as_matrix()
        f = robot['fingers_' + side]
        right = side == 'right'
        if n >= 5:
            # Recover the wrist motion attenuated by the encoder averaging interval.
            base = Rotation.from_matrix(A[0])
            rotation_delta = (Rotation.from_matrix(A) * base.inv()).as_rotvec()
            motion = np.c_[P,rotation_delta]
            sharp = recover(motion,regularizer=.0018 if right else .008)
            gain = np.repeat([.85,.70] if right else [.81,.41],3)
            lag = np.array([-.06,-.35,-.30,-1.35,-.69,-.15] if right else [.28,-.10,-.06,-.80,.34,.07])
            motion = motion + (sharp-motion)*gain + np.gradient(sharp,axis=0)*lag
            P = motion[:,:3]
            A = (Rotation.from_rotvec(motion[:,3:])*base).as_matrix()
            f = np.clip(recover(f,regularizer=.004),f.min(axis=0)-.015,f.max(axis=0)+.015)
        if right:
            A = params['right_axes'] @ A

        def world(p):
            return P + (A @ np.broadcast_to(p, (n, 3))[:, :, None])[:, :, 0]

        def link(name, a, b, width, depth, col, collision=False, wide=None, extra=()):
            a, b = np.broadcast_arrays(
                np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.zeros((n, 3))
            )[:2]
            w = np.array([1.0, 0, 0]) if wide is None else np.asarray(wide)
            pos, mat = segment_frame(a, b, w)
            length = np.median(np.linalg.norm(b - a, axis=1))
            shapes = [shape(
                'ellipsoid', [0, 0, 0], [width, depth, length / 2 + min(width, depth) * 0.65], col,
                collision
            )] + list(extra)
            add(side + name, world(pos), A @ mat, shapes)
        if right:
            palm = np.array([0.059, 0.047, -0.073])
            palm_shape = [0.041, 0.019, 0.054]
            # Local finger translation and rotation are parameterized by the measured joint angles.
            center = RIGHT[:3]
            normal = unit(np.array([DIGIT[0], DIGIT[1], -0.81]))
            longitudinal = np.array([0.55, 0.59, 0.59])
            tangent = unit(longitudinal - normal * np.dot(normal, longitudinal))
            lateral = np.cross(tangent, normal)
            tg = np.maximum(
                0.0185, RIGHT[3] + 0.028 * np.tanh(6.2 * (1.18 - f[:, 0])) + 0.03 * (f[:, 1] - 0.92)
            )
            th = center + tg[:, None] * normal + RIGHT[8] * lateral - 0.004 * tangent - np.outer(
                0.045 * (1.17 - f[:, 0]) + DIGIT[2] * (f[:, 1] - 0.94), [1, 0, 0]
            )
            thumb_angle = (0.71 * (1.17 - f[:, 0]) + 0.46 * (f[:, 1] - 0.94))[:, None]
            thumb_axis = unit(tangent * np.cos(thumb_angle) + normal * np.sin(thumb_angle))
            th_joint = th - 0.021 * thumb_axis + 0.004 * normal
            th_end = th + 0.016 * thumb_axis
            link(
                'thumb_metacarpal', palm + np.array([0.015, -0.004, -0.017]),
                th_joint - 0.046 * tangent + 0.007 * normal, 0.013, 0.013, BLACK
            )
            link(
                'thumb_base', th_joint - 0.046 * tangent + 0.007 * normal, th_joint, 0.013, 0.014, WHITE,
                True
            )
            link(
                'thumb', th_joint, th_end, 0.012, 0.009, (0.23, 0.235, 0.24), False, -lateral,
                extra=[shape('box', [0, -0.001, 0], [0.014, 0.0075, 0.023], BLACK, True), shape('ellipsoid', [0, -0.004, 0.001], [0.01, 0.009, 0.017], WHITE)]
            )
            for k in range(4):
                q = f[:, 4 + 2 * k]
                dist = f[:, 5 + 2 * k]
                gap = RIGHT[4] + max(0, k - 1) * (RIGHT[6] + 0.007) + 0.084 * RIGHT[7] * (np.array([0.86, 0.96, 0.96, 0.77])[k] - q) - 0.002 * np.minimum(dist, 1)
                gap = np.maximum(0.0185, gap)
                phi = RIGHT[5] - 0.9 + k * 0.38
                axis = -normal * np.cos(phi) + lateral * np.sin(phi)
                sideaxis = np.cross(axis, tangent)
                mid = center + gap[:, None] * axis - np.outer(DIGIT[3] * (0.88 - q), [1, 0, 0])
                # Extend the distal phalanx about its transverse hinge as the PIP opens.
                opening = np.clip(np.array([0.86, 0.96, 0.96, 0.77])[k] - q, -0.15, 0.9)
                turn = (0.72 * opening + 0.11 * np.maximum(0, 0.25 - dist))[:, None]
                distal = unit(tangent * np.cos(turn) + axis * np.sin(turn))
                tip = mid + 0.026 * distal - 0.003 * axis
                mid = mid - 0.02 * distal
                base = palm + np.array([0.029 - 0.015 * k, -0.001, 0.031 - 0.002 * k])
                # Three phalanges: the intermediate joint lies on the circle
                # determined by the proximal and middle link lengths.
                upper = [.037,.039,.038,.032][k]
                lower = [.032,.034,.031,.027][k]
                direction = unit(mid-base)
                distance = np.linalg.norm(mid-base,axis=1)
                distance = np.clip(distance,abs(upper-lower)+.0001,upper+lower-.0001)
                joint_center = base+direction*distance[:,None]
                tip += joint_center-mid
                mid = joint_center
                along = (distance**2+upper**2-lower**2)/(2*distance)
                height = np.sqrt(np.maximum(0.,upper**2-along**2))
                away = unit(axis-direction*np.sum(axis*direction,axis=1,keepdims=True))
                knuckle = base+along[:,None]*direction+height[:,None]*away
                link(f'finger{k}base',base,knuckle,.0083,.009,BLACK,True,sideaxis)
                link(f'finger{k}middle',knuckle,mid,.0081,.0086,BLACK,True,sideaxis)
                link(
                    f'finger{k}tip', mid, tip, 0.0083, 0.0097, BLACK, False, sideaxis,
                    extra=[shape('box', [0, 0.001, 0], [0.0075, 0.0067, 0.023], BLACK, True), shape('ellipsoid', [0, 0.004, 0.002], [0.0076, 0.006, 0.019], WHITE)]
                )
            add(
                'rightpalm', world(palm), A,
                [shape('ellipsoid', [0, 0, 0], palm_shape, BLACK, True), shape('ellipsoid', [0, 0.009, -0.001], [0.04, 0.016, 0.053], WHITE), shape('ellipsoid', [0.026, 0.019, 0.021], [0.002, 0.0018, 0.002], BLACK), shape('ellipsoid', [0.026, 0.02, -0.007], [0.002, 0.0018, 0.002], BLACK)]
            )
            wrist = palm + np.array([-0.01, 0, -0.058])
        else:
            G = params['left_axes']
            # The palm and pressure surfaces share this wrist-fixed frame.
            origin = params['left_center'] - G[:, 0] * (1.93 * RADIUS) - G[:, 2] * 0.005

            def lp(p):
                return np.asarray(p) @ G.T + origin
            # Fingers curl beneath the grip, opposing the heel of the thumb.
            q = np.clip(f[:, [5, 7, 9]].mean(axis=1) / 1.85, 0, 1) ** 1.4
            add('leftpalm',world(lp(PALM_CENTER)),A @ G @ PALM_AXES,
                [shape('ellipsoid',[0,0,-.011],[*PALM_RADII,.017],BLACK)])
            def casing(name, start, end, width, depth, dorsal):
                # Orient the white back of the shell away from its contact face.
                wide = unit(np.cross(dorsal, end-start)) @ G.T
                link(name, lp(start), lp(end), width, depth, BLACK, wide=wide)

            def two_links(base, hinge, tip, upper, lower, outside):
                axis = unit(hinge-base)
                distance = np.linalg.norm(hinge-base,axis=1)
                distance = np.clip(distance,abs(upper-lower)+.0001,upper+lower-.0001)
                reachable = base+distance[:,None]*axis
                tip = tip+reachable-hinge
                along = (distance**2+upper**2-lower**2)/(2*distance)
                height = np.sqrt(np.maximum(0.,upper**2-along**2))
                bend = unit(outside-axis*np.sum(axis*outside,axis=1,keepdims=True))
                return base+along[:,None]*axis+height[:,None]*bend,reachable,tip

            for k in range(4):
                distal = np.clip(f[:,5+2*k], 0., 1.95)
                opened = np.clip(1-distal/1.9, 0., 1.)
                proximal = f[:,4+2*k] - [.90,1.28,1.49,1.47][k]
                basis = np.c_[opened, proximal, np.sin(2*distal), np.ones(n)]
                landmark = basis @ FINGERTIP
                landmark[:,0] -= .013*k
                base = PALM_CENTER + PALM_AXES @ [.032,.019-.013*k,-.010]
                # The long distal shell rotates over the grip. Its curled
                # direction was measured from the white strip above the handle.
                closed_direction = unit(np.array([.02385,-.00428,-.02945]))
                free_direction = unit(np.array([.037,.005,-.001]))
                direction = unit((1-opened[:,None])*closed_direction+opened[:,None]*free_direction)
                tip = landmark
                hinge = tip-[.038,.039,.036,.032][k]*direction
                knuckle,hinge,tip = two_links(base,hinge,tip,[.033,.035,.033,.028][k],
                                              [.025,.026,.024,.021][k],np.array([-.08,.76,-.64]))
                back = np.array([.05,.55,.83])
                casing(f'finger{k}base',base,knuckle,.0086,.0093,back)
                casing(f'finger{k}middle',knuckle,hinge,.008,.0088,back)
                casing(f'finger{k}tip',hinge,tip,.008,.0077,back)
            opened = np.clip(1-f[:,5]/1.9,0.,1.)
            basis = np.c_[f[:,0]-1.43, f[:,1]-1.02, f[:,3]-.15, opened, np.ones(n)]
            thumbbase = PALM_CENTER + PALM_AXES @ [.003,-.029,-.013]
            thumbmid = basis @ THUMB_HINGE
            thumbend = basis @ THUMB_TIP
            # The cap sits on top of the opposable thumb, the rubber pad below it.
            distal = unit(thumbend-thumbmid)
            thumbmid = thumbend-.033*distal
            thumbknuckle,thumbmid,thumbend = two_links(thumbbase,thumbmid,thumbend,.043,.038,
                                                       np.array([-.2,-.74,.52]))
            casing('thumbmetacarpal',thumbbase,thumbknuckle,.0138,.0142,[.1,-.36,.92])
            casing('thumbbase',thumbknuckle,thumbmid,.013,.0145,[.1,-.36,.92])
            casing('thumbtip',thumbmid,thumbend,.0125,.0105,[.1,-.36,.92])
            # Rounded sections of the opposing curled digits surround the oval grip.
            closed = np.array([.94,1.28,1.49,1.47])
            proximal = f[:,4::2]-closed
            common_curl = proximal @ np.array([.23,.25,.32,.20])
            common_close = q
            normals = np.array([[0,1.,0],[0,-1.,0],[0,0,1.],[0,0,-1.]])
            patches = [(1,None),(2,None)]+[(j,k) for k in range(4) for j in [0,3]]
            for j,k in patches:
                normal = normals[j]
                thumb = k is None
                if thumb:
                    q = common_close
                    curl = common_curl
                    along, half_length = 0., PAD[0]
                else:
                    individual = np.clip(f[:,5+2*k]/1.86,0,1)**1.4
                    q = .15*common_close+.85*individual
                    curl = .35*common_curl+.65*proximal[:,k]
                    along, half_length = ((1.5-k)*.44*PAD[1], .24*PAD[1])
                change = np.zeros((n, 3))
                pivot = np.array([-0.009, -0.02 if thumb else 0.024, 0.028])
                if thumb:
                    change[:, 0] = ROCK[0] * (f[:, 3] - 0.17) + 0.15 * (f[:, 0] - 1.4)
                    change[:, 2] = ROCK[1] * (f[:, 0] - 1.4) + ROCK[2] * (f[:, 1] - 1.03)
                else:
                    change[:, 0] = ROCK[3] * (curl + (1 - q) * 1.03)
                    change[:, 1] = -0.22 * (f[:, 4] - 0.94)
                    change[:, 2] = ROCK[4] * (f[:, 4] - f[:, 8] + 0.55)
                joint = Rotation.from_rotvec(change * q[:, None] ** 2).as_matrix()
                ydir = np.cross(normal, [1.0, 0, 0])
                axisrot = Rotation.from_rotvec((1 - q[:, None]) * LEFT[5:8] + LEFT[8:11]).as_matrix()
                moving = G @ axisrot @ joint
                padframe = moving @ np.stack([[1, 0, 0], ydir, normal], axis=1)
                base = normal * [0, LEFT[3] + 0.0055, LEFT[4] + 0.0055]
                opening = np.array([
                    [0, 0.05, -0.02], [0, -0.051, -0.024], [0, 0, 0.03], [0, 0.081, -0.035]
                ])[j]
                base[0] += along
                pivot[0] += along
                pivot = ROCK[5] * pivot + (1 - ROCK[5]) * (base + np.array([0, 0, 0.005]))
                relax = 0.017 * (0.13 - f[:, 3]) if thumb else -0.023 * (curl + 0.08)
                clearance = np.maximum(-0.0035, relax)[:, None] * normal
                # Uncurling the digits also advances the pad along the long axis of the palm.
                tip_travel = EXTEND[0]*np.sin((1-q)*np.pi/2)
                tip_travel += EXTEND[1]*(1.38-f[:,0]) if thumb else -EXTEND[2]*curl
                relative = base + clearance + (1 - q[:, None]) * opening - pivot
                relative[:,0] += tip_travel
                if thumb:
                    # Thumb opposition sweeps its contact surface about the carpometacarpal joint.
                    relative[:,1] += PAD[2]*np.sin(f[:,0]-1.38)*q

                if thumb:
                    # Opposition and abduction move the thumb pad about its basal joint.
                    turn = np.outer(f[:,2], OPPOSITION[:3])
                    joint = Rotation.from_rotvec(turn).as_matrix() @ joint
                    relative += np.outer(np.sin(f[:,0]-1.38), OPPOSITION[3:])
                    padframe = G @ axisrot @ joint @ np.stack([[1,0,0],ydir,normal],axis=1)
                patch = (axisrot @ (pivot + (joint @ relative[:, :, None])[:, :, 0])[:, :, None])[:, :, 0] + LEFT[:3] + (1 - q[:, None]) * np.array([0, -0.009, -0.013])
                width = [0.015, 0.015, 0.019, 0.014][j]
                add(
                    f'leftgrippad{j}_{k}', world(lp(patch)), A @ padframe,
                    [shape('box', [0, 0, 0], [half_length, width, 0.0115], (0.18, 0.18, 0.19), True)]
                )
            wrist = lp(PALM_CENTER + PALM_AXES @ [-.031,-.043,-.021])
        # Wrist cuff and forearm housing. Arm stays outboard of each hand.
        wp = world(wrist)
        sgn = -1 if right else 1
        shoulder = np.broadcast_to([0.295, sgn * 0.194, 1.253], (n, 3))
        radial = wp - shoulder
        axis = unit(radial)
        distance = np.linalg.norm(radial, axis=1)
        upper_length, lower_length = (0.285, 0.251)
        reach = (distance ** 2 + upper_length ** 2 - lower_length ** 2) / np.maximum(2 * distance, 1e-09)
        bend = np.sqrt(np.maximum(0, upper_length ** 2 - reach ** 2))
        joints = robot['joints_' + side]
        outward = np.c_[
            -0.18 + 0.12 * np.sin(joints[:, 1]), sgn * np.ones(n), 0.34 + 0.42 * np.sin(joints[:, 2])
        ]
        perpendicular = unit(outward - axis * np.sum(outward * axis, axis=1, keepdims=True))
        elbow = shoulder + axis * reach[:, None] + perpendicular * bend[:, None]
        pp, mm = segment_frame(wp, elbow, np.array([0.0, 0.0, 1.0]))
        length = np.median(np.linalg.norm(elbow - wp, axis=1))
        add(
            side + 'forearm', pp, mm,
            [shape('capsule', [0, 0, 0], [0.032, max(0.012, length * 0.5 - 0.027)], WHITE), shape('cylinder', [0, 0, -length * 0.44], [0.034, 0.015], BLACK), shape('cylinder', [0, 0, length * 0.39], [0.033, 0.011], SILVER)]
        )
        pp, mm = segment_frame(elbow, shoulder, np.array([0.0, 0.0, 1.0]))
        length = np.median(np.linalg.norm(shoulder - elbow, axis=1))
        add(
            side + 'upperarm', pp, mm,
            [shape('capsule', [0, 0, 0], [0.036, max(0.012, length * 0.5 - 0.032)], (0.59, 0.61, 0.62)), shape('sphere', [0, 0, -length * 0.5], [0.039], (0.33, 0.35, 0.36))]
        )
    return links
