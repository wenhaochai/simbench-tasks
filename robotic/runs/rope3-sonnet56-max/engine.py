"""ctypes wrapper of csim.so (simulator, rasteriser, silhouette loss) and the parameter handling."""
import ctypes as C
import os
import subprocess
import tempfile
import numpy as np
import model as M

HERE = os.path.dirname(os.path.abspath(__file__))


def _load():
    so = os.path.join(HERE, 'csim.so')
    try:
        return C.CDLL(so)
    except OSError:  # other machine: build from the source next to it
        out = os.path.join(tempfile.mkdtemp(), 'csim.so')
        subprocess.check_call(['g++', '-O3', '-ffast-math', '-shared', '-fPIC', os.path.join(HERE, 'csim.cpp'), '-o', out])
        return C.CDLL(out)


lib = _load()
_d = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
_f = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
_u = np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS')
_i = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
lib.simulate.restype = C.c_int
lib.simulate.argtypes = [_d, _d, C.c_int, C.c_double, C.c_int, _d, _d, _d, _d, C.c_double, C.c_double, C.c_double, _d, _d,
                         C.c_int, _d, _d]
lib.raster.restype = None
lib.raster.argtypes = [_d, _d, _i, C.c_int, _f, C.c_int, C.c_int, _f, C.c_void_p, _d]
lib.rope_mask.restype = None
lib.rope_mask.argtypes = [_d, _d, _d, C.c_int, _d, C.c_double, C.c_double, C.c_void_p, C.c_int, C.c_int, _u]
lib.mask_loss.restype = C.c_double
lib.mask_loss.argtypes = [_u, _u, _f, C.c_int, C.c_int]

N = 48
NPAR = 26 + 16 + 2
(P_DT, P_BEND, P_MEM, P_IDAMP, P_ADAMP, P_MU_T, P_MU_G, P_MU_S, P_MASS, P_BEADM, P_BEADFR, P_ZT, P_TILTX, P_TILTY,
 P_JDA, P_JDO, P_JDL, P_JGAP, P_JW, P_BEADR, P_BEADH, P_ITERS, P_JAWK, P_PA, P_PO, P_BODYO, P_JAW) = range(27)
P_KSTIFF = P_JAW + 16


def cpar(p):
    P = np.zeros(NPAR)
    P[P_DT] = p['dt']
    P[P_BEND] = p['bend']
    P[P_KSTIFF] = p.get('knot_stiff', 1.0)
    P[P_KSTIFF + 1] = p.get('mu_side', p['mu_grip'])
    P[P_MEM] = p['mem']
    P[P_IDAMP] = p['idamp']
    P[P_ADAMP] = p['adamp']
    P[P_MU_T] = p['mu_table']
    P[P_MU_G] = p['mu_grip']
    P[P_MU_S] = p['mu_self']
    P[P_MASS] = p['mass_per_m']
    P[P_BEADM] = p['bead_mass']
    P[P_BEADFR] = p['bead_fric']
    P[P_ZT] = M.TABLE_Z + p['dz']
    P[P_TILTX], P[P_TILTY] = M.TABLE_TILT
    P[P_JDA] = p['jaw_da']
    P[P_JDO] = p['jaw_do']
    P[P_JDL] = p['jaw_dl']
    P[P_JGAP] = p['jaw_gap']
    P[P_JW] = p['jaw_w']
    P[P_BEADR] = p['bead_r']
    P[P_BEADH] = p['bead_h']
    P[P_ITERS] = p['iters']
    P[P_JAWK] = M.JAW_K
    P[P_PA], P[P_PO] = M.JAW_PIVOT
    P[P_BODYO] = M.BODY_O
    P[P_JAW:P_JAW + 16] = np.r_[np.ravel(M.JAW_FIXED), np.ravel(M.JAW_MOVING)]
    return P


def simulate(p, init, motion, frame_times, ctrl=None):
    """run the simulation once; returns particle positions (frames, N, 3) and bead (frames, 7: centre, axis, s)"""
    if ctrl is None:
        ctrl = motion.control(0.005, M.TAU + p['dtau'])
    ft = np.ascontiguousarray(frame_times, np.float64)
    X = np.zeros((len(ft), len(init['x']), 3))
    B = np.zeros((len(ft), 7))
    rc = lib.simulate(cpar(p), ctrl, len(ctrl), 0.005, len(init['x']), init['x'], init['rad'], init['massw'], init['rest'],
                      init['s0'], init['smin'], init['smax'], init['bead'], ft, len(ft), X, B)
    if rc:
        print('warning: simulation became unstable')
        X = np.nan_to_num(X)
        B = np.nan_to_num(B)
    return X, B


def rope_mask(X, rrend, bead, p, depth=None, W=640, H=480, cam=None):
    mask = np.zeros((H, W), np.uint8)
    lib.rope_mask(M.CAM if cam is None else cam, np.ascontiguousarray(X), rrend, len(X), np.ascontiguousarray(bead[:6]),
                  p['bead_r'] * p['bead_draw'], p['bead_h'] * p['bead_draw'],
                  None if depth is None else depth.ctypes.data_as(C.c_void_p), W, H, mask)
    return mask


def raster(cam, verts, faces, colors, depth, img=None, light=(0.3, -0.5, 0.8, 0.55, 0.5)):
    H, W = depth.shape
    light = np.array(light, float)
    light[:3] /= np.linalg.norm(light[:3])
    lib.raster(cam, np.ascontiguousarray(verts, np.float64), np.ascontiguousarray(faces, np.int32), len(faces),
               np.ascontiguousarray(colors, np.float32), W, H, depth,
               None if img is None else img.ctypes.data_as(C.c_void_p), light)

lib.eval_frames.restype = None
lib.eval_frames.argtypes = [_d, C.c_int, _d, _d, C.c_int, _d, C.c_double, C.c_double, _f, _u, _f, _i, C.c_int, C.c_int, _d]
