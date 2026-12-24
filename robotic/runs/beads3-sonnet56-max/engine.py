"""ctypes binding of the bead simulator (beads.cpp). Uses beads.so, or compiles it into a temporary folder."""
import ctypes, os, subprocess, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ['r', 'substeps', 'iterations', 'mu_table', 'mu_bead', 'mu_brush', 'brush_radius', 'bristle_lag',
         'stiffness', 'damping', 'sleep_speed', 'table_z', 'poly']

def _load():
    try:
        return ctypes.CDLL(os.path.join(HERE, 'beads.so'))
    except OSError:
        out = os.path.join(tempfile.mkdtemp(), 'beads.so')
        subprocess.check_call(['g++', '-O3', '-ffast-math', '-fPIC', '-shared', os.path.join(HERE, 'beads.cpp'), '-o', out])
        return ctypes.CDLL(out)

LIB = _load()
_f = np.ctypeslib.ndpointer(np.float32, flags='C')
_u = np.ctypeslib.ndpointer(np.uint8, flags='C')
LIB.simulate.argtypes = [ctypes.c_int, _f, ctypes.c_int, _f, _f, _f, _f]
LIB.render_masks.argtypes = [ctypes.c_int, ctypes.c_int, _f, _f, ctypes.c_float, ctypes.c_void_p, _u]

def simulate(x0, tools, params):
    """x0 (N,3) start positions; tools (F,2,4,3) brush corners per frame: root a, root b, tip a, tip b.
    Returns bead positions (F,N,3) and the bent bristle tips (F,2,2,3)."""
    x0 = np.ascontiguousarray(x0, np.float32)
    tools = np.ascontiguousarray(tools, np.float32)
    F, N = len(tools), len(x0)
    prm = np.array([params[k] for k in NAMES], np.float32)
    out = np.zeros((F, N, 3), np.float32)
    tips = np.zeros((F, 2, 2, 3), np.float32)
    LIB.simulate(N, x0, F, tools, prm, out, tips)
    return out, tips

def render_masks(pos, cam, radius, occ=None):
    """pos (F,N,3); cam: 16 numbers (R, t, f, k1, cx, cy); occ (F,224,224) bool of pixels covered by the robot."""
    pos = np.ascontiguousarray(pos, np.float32)
    out = np.zeros((len(pos), 224, 224), np.uint8)
    if occ is not None:
        occ = np.ascontiguousarray(occ, np.uint8)
    LIB.render_masks(len(pos), pos.shape[1], pos, np.asarray(cam, np.float32), radius,
                     None if occ is None else occ.ctypes.data_as(ctypes.c_void_p), out)
    return out.astype(bool)
