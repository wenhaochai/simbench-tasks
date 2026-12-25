"""Loads the two C++ libraries (dem.cpp, raster.cpp). The compiled .so files are shipped with the
source; if they cannot be loaded they are rebuilt with g++ into a temporary directory."""
import ctypes
import os
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FLAGS = ["-O3", "-march=x86-64-v2", "-ffast-math", "-shared", "-fPIC", "-std=c++17"]


def _load(name):
    so = os.path.join(HERE, name + ".so")
    try:
        return ctypes.CDLL(so)
    except OSError:
        out = os.path.join(tempfile.mkdtemp(), name + ".so")
        subprocess.check_call(["g++", *FLAGS, os.path.join(HERE, name + ".cpp"), "-o", out])
        return ctypes.CDLL(out)


F = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
I = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
ci, cf, vp = ctypes.c_int, ctypes.c_float, ctypes.c_void_p

_dem = _load("dem")
_dem.dem_run.argtypes = [F, ci, F, F, F, ci, F, I, ci, ci, F, cf, ci, I, I, ci, ci, cf, F, ci]
_ras = _load("raster")
_ras.ras_tris.argtypes = [F, ci, ci, ci, F, I, F, I, vp]
_ras.ras_grains.argtypes = [F, ci, ci, ci, F, vp, F, cf, ci, F, I, vp]

PARAM_NAMES = ["dt", "kn", "zeta", "kt_ratio",
               "mu_pp", "mu_scoop", "mu_box", "mu_tray",
               "mu_table", "v_sleep", "t_sleep", "v_wake",
               "skin", "fmax", "scoop_th", "wall_th",
               "table_z", "wake_margin", "resettle_period",
               "gravity", "density", "k_wall_ratio", "roll_damp", "flat",
               "table_x0", "table_x1", "table_y0", "table_y1"]


def _f(a):
    return np.ascontiguousarray(a, np.float32)


def dem_run(params, pos, vel, radius, static_tris, static_body, traj, traj_dt, mtris, nframes, frame_dt,
            start_asleep=False, mgroup=None):
    """Simulate; returns (frames (nframes,n,3), final pos, final vel)."""
    n = len(radius)
    prm = _f([params[k] for k in PARAM_NAMES])
    pos = _f(pos).reshape(n, 3).copy()
    vel = _f(vel).reshape(n, 3).copy()
    out = np.zeros((nframes, n, 3), np.float32)
    if traj is None:
        traj = np.zeros((2, 1, 3), np.float32)
        mtris = np.zeros((0, 3), np.int32)
    traj = _f(traj)
    mtris = np.ascontiguousarray(mtris, np.int32).reshape(-1, 3)
    st = _f(static_tris).reshape(-1, 9)
    mgroup = np.zeros(len(mtris), np.int32) if mgroup is None else np.ascontiguousarray(mgroup, np.int32)
    _dem.dem_run(prm, n, pos, vel, _f(radius), len(st), st, np.ascontiguousarray(static_body, np.int32),
                 traj.shape[0], traj.shape[1], traj, traj_dt, len(mtris), mtris, mgroup,
                 int(mgroup.max()) + 1 if len(mgroup) else 0, nframes, frame_dt, out,
                 int(start_asleep))
    return out, pos, vel


class Raster:
    """z-buffer for one image."""

    def __init__(self, R, t, f, k1, W, H, cx=None, cy=None):
        cx = W / 2 if cx is None else cx
        cy = H / 2 if cy is None else cy
        self.cam = _f(np.r_[np.asarray(R).ravel(), t, f, k1, cx, cy])
        self.W, self.H = W, H
        self.clear()

    def clear(self):
        self.depth = np.full((self.H, self.W), 1e9, np.float32)
        self.id = np.full((self.H, self.W), -1, np.int32)

    def tris(self, tri, ids, bary=None):
        tri = _f(tri).reshape(-1, 9)
        if len(tri) == 0:
            return
        ids = np.ascontiguousarray(np.broadcast_to(ids, len(tri)), np.int32)
        _ras.ras_tris(self.cam, self.W, self.H, len(tri), tri, ids, self.depth, self.id,
                      None if bary is None else bary.ctypes.data)

    def grains(self, centres, radius, id0, axis=None, flat=1.0, normal=None):
        c = _f(centres).reshape(-1, 3)
        if len(c) == 0:
            return
        r = _f(np.broadcast_to(radius, len(c)))
        if axis is not None:
            axis = _f(axis)
        _ras.ras_grains(self.cam, self.W, self.H, len(c), c, None if axis is None else axis.ctypes.data, r, flat, id0,
                        self.depth, self.id, None if normal is None else normal.ctypes.data)
