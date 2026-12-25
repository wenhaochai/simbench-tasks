import numpy as np
from scipy.spatial.transform import Rotation

OFFSETS = np.array([[0, 0, .267], [0, 0, 0], [0, -.293, 0], [.0525, 0, 0],
                    [.0775, -.3425, 0], [0, 0, 0], [.076, .097, 0]])
ALIGN = Rotation.from_euler('x', np.array([0, -1, 1, 1, 1, 1, -1])[:,None]*np.pi/2).as_matrix()


def fk(joints):
    position = np.zeros(3)
    orientation = np.eye(3)
    poses = []
    for offset, align, joint in zip(OFFSETS, ALIGN, Rotation.from_euler('z', joints[:, None]).as_matrix()):
        position = position + orientation @ offset
        orientation = orientation @ align @ joint
        poses.append((position, orientation))
    return poses


def registered_joints(robot):
    """Reconcile the arm chain when a counterfactual independently moves its flange."""
    reference = np.unwrap(robot['joints'],axis=0)
    target = np.asarray(robot['hand'])
    target_rotation = np.asarray(robot['hand_rot'])
    q = reference.copy()
    n = len(q)
    weight = .17  # Angular residual in equivalent metres per radian.
    identity = np.eye(6)
    for _ in range(48):
        p = np.broadcast_to([0.,0.,.12],(n,3)).copy()
        R = np.broadcast_to(np.eye(3),(n,3,3)).copy()
        origins,axes = [],[]
        for j,(offset,align) in enumerate(zip(OFFSETS,ALIGN)):
            p = p+R@offset
            R = R@align@Rotation.from_euler('z',q[:,j,None]).as_matrix()
            origins.append(p)
            axes.append(R[:,:,2])
        position_error = target-p
        angular_error = Rotation.from_matrix(target_rotation@R.transpose(0,2,1)).as_rotvec()
        error = np.column_stack([position_error,weight*angular_error])
        if np.max(np.linalg.norm(error,axis=1))<.00012:
            break
        directions = np.stack(axes,axis=1)
        linear = np.cross(directions,p[:,None,:]-np.stack(origins,axis=1))
        J = np.concatenate([linear,weight*directions],axis=2).transpose(0,2,1)
        # The redundant degree of freedom stays close to the measured elbow pose.
        posture = .035*(reference-q)
        system = J@J.transpose(0,2,1)+.00011*identity
        rhs = error-(J@posture[:,:,None])[:,:,0]
        step = posture+(J.transpose(0,2,1)@np.linalg.solve(system,rhs[:,:,None]))[:,:,0]
        limit = np.maximum(1.,np.abs(step).max(1)/.25)
        q += step/limit[:,None]
    return q
