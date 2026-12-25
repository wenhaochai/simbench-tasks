"""python sim.py IN OUT [--render]

Simulates the dried peas of the scene from the first frame and the recorded robot motion.
The only robot signal used is the joint angles (and t); they move the arm, nothing else."""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import cv2
import numpy as np

import meshes
import native
import scene

cv2.setNumThreads(1)

PARAMS = dict(
    dt=4.0e-4, kn=60.0, zeta=0.12, kt_ratio=0.8,
    mu_pp=0.55, mu_scoop=0.30, mu_box=0.45, mu_tray=0.26,
    mu_table=0.6, v_sleep=0.012, t_sleep=0.12, v_wake=0.035,
    skin=0.0032, fmax=0.25, scoop_th=0.0015, wall_th=0.0015,
    table_z=scene.TABLE_Z, wake_margin=0.008, resettle_period=2.0,
    gravity=9.81, density=1900.0, k_wall_ratio=2.5, roll_damp=8.0, flat=0.80,
    table_x0=scene.TABLE_X[0], table_x1=scene.TABLE_X[1], table_y0=scene.TABLE_Y[0], table_y1=scene.TABLE_Y[1],
)
# parameters that are not handed to the C++ core
SETUP = dict(radius=0.0034, radius_spread=0.12, bed_z=None, bed_offset=0.008, seed=1,
             grain_draw=0.92, close_px=3)

TRAJ_DT = 0.01
FRAME_DT = 0.1


# ------------------------------------------------------------------ start state from the first frame
def estimate_bed_height(first, mask_peas, scoop0, default=0.042):
    """The lamp throws the shadow of the scoop on the pea bed; the height of the bed is the one
    for which the predicted shadow polygon is darkest compared with its surroundings."""
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY).astype(float)
    m = mask_peas > 0
    best, bz = 0.0, default
    for z in np.arange(0.012, 0.0661, 0.002):
        q, _ = scene.project(scene.shadow_on_plane(scoop0[scene.SCOOP_RIM], z))
        sm = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(sm, cv2.convexHull(np.clip(q, -2000, 3000).astype(np.int32)), 1)
        ins = (sm > 0) & m
        ring = (sm == 0) & m & (cv2.dilate(sm, np.ones((17, 17), np.uint8)) > 0)
        if ins.sum() < 800 or ring.sum() < 400:
            continue
        c = gray[ring].mean() - gray[ins].mean()
        if c > best:
            best, bz = c, z
    if best < 15:  # no clear shadow: use the usual level
        return default
    # shrink towards the usual level, the single-image estimate is uncertain by a few mm
    return 0.5 * (bz + default)


def static_geometry():
    box = scene.container_triangles(scene.BOX_RIM, scene.BOX_RIM_Z, scene.BOX_FLOOR_Z, scene.BOX_INSET)
    tray = scene.container_triangles(scene.TRAY_RIM, scene.TRAY_RIM_Z, scene.TRAY_FLOOR_Z, scene.TRAY_INSET)
    tris = np.concatenate([box, tray])
    body = np.r_[np.ones(len(box)), 2 * np.ones(len(tray))].astype(np.int32)
    return tris, body


def initial_bed(params, setup, bed_z, verbose=False):
    """Pour grains into the box from a loose lattice, let them settle, cut at the bed level."""
    rng = np.random.default_rng(setup["seed"])
    r0, spread = setup["radius"], setup["radius_spread"]
    poly = scene.inset_polygon(scene.BOX_RIM, scene.BOX_INSET + 0.0005).astype(np.float32)
    lo, hi = poly.min(0), poly.max(0)
    s = 2 * r0 * 1.02
    xs = np.arange(lo[0] + r0, hi[0] - r0 * 0.8, s)
    ys = np.arange(lo[1] + r0, hi[1] - r0 * 0.8, s)
    zs = np.arange(scene.BOX_FLOOR_Z + r0 * params['flat'] + 0.001, bed_z + 0.004, s * 0.90 * params['flat'])
    pts = []
    for k, z in enumerate(zs):
        off = 0.25 * s * np.array([(k % 2) - 0.5, ((k // 2) % 2) - 0.5])
        gx, gy = np.meshgrid(xs + off[0], ys + off[1], indexing="ij")
        pts.append(np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], 1))
    pos = np.concatenate(pts)
    pos[:, :2] += rng.uniform(-0.0006, 0.0006, (len(pos), 2))
    pos[:, :2] = np.clip(pos[:, :2], lo + r0, hi - r0)
    # the corners of the box are rounded: no grains outside the floor outline
    floor = scene.rounded_polygon(scene.inset_polygon(scene.BOX_RIM, scene.BOX_INSET)).astype(np.float32)
    pos = pos[[cv2.pointPolygonTest(floor, (float(x), float(y)), True) > r0 for x, y in pos[:, :2]]]
    rad = r0 * rng.uniform(1 - spread, 1 + spread, len(pos))
    tris, body = static_geometry()
    prm = dict(params, resettle_period=0.0, t_sleep=0.06, v_sleep=0.02, zeta=0.6)
    _, pos, _ = native.dem_run(prm, pos, np.zeros_like(pos), rad, tris, body, None, 1.0, None, 2, 0.25)
    rim = scene.BOX_RIM.astype(np.float32)
    keep = (pos[:, 2] + 0.6 * rad * params['flat'] <= bed_z) & (pos[:, 2] > scene.BOX_FLOOR_Z - 0.002) \
        & np.array([cv2.pointPolygonTest(rim, (float(x), float(y)), False) > 0 for x, y in pos[:, :2]])
    return pos[keep].astype(np.float32), rad[keep].astype(np.float32)


# ------------------------------------------------------------------ simulation
def simulate(inp, params=None, setup=None, t_max=None, verbose=False):
    params = dict(PARAMS, **(params or {}))
    setup = dict(SETUP, **(setup or {}))
    rob = np.load(os.path.join(inp, "robot.npz"))
    t = np.asarray(rob["t"], float)
    t = t - t[0]
    traj = scene.Trajectory(t, rob["joints"])
    nframes = len(t)
    if t_max is not None:
        nframes = min(nframes, int(round(t_max / FRAME_DT)) + 1)
    frame_dt = (t[-1] / (len(t) - 1)) if len(t) > 1 else FRAME_DT
    ts = np.arange(0, (nframes - 1) * frame_dt + 2 * TRAJ_DT, TRAJ_DT)
    # scoop, bracket, gripper and wrist move with the recorded joints and can touch grains
    hand_verts, hand_tris, hand_groups = meshes.moving_body()
    motion = np.array([traj.in_hand(hand_verts, x) for x in ts], np.float32)

    first = cv2.imread(os.path.join(inp, "first.png"))
    mask_peas = cv2.imread(os.path.join(inp, "mask_peas.png"), 0)
    bed_z = setup["bed_z"]
    if bed_z is None:
        bed_z = estimate_bed_height(first, mask_peas, traj.scoop(0.0))
    bed_z += setup["bed_offset"]

    t0 = time.time()
    pos, rad = initial_bed(params, setup, bed_z)
    if verbose:
        print(f"bed height {bed_z:.3f} m, {len(rad)} grains, settled in {time.time() - t0:.1f}s")
    tris, body = static_geometry()
    t0 = time.time()
    frames, _, _ = native.dem_run(params, pos, np.zeros_like(pos), rad, tris, body, motion, TRAJ_DT,
                                  hand_tris, nframes, frame_dt, start_asleep=True, mgroup=hand_groups)
    if verbose:
        print(f"simulated {nframes} frames in {time.time() - t0:.1f}s")
    return dict(frames=frames, radius=rad, traj=traj, nframes=nframes, frame_dt=frame_dt, bed_z=bed_z,
                params=params, setup=setup)


# ------------------------------------------------------------------ observables
def arm_occluders(traj, tv):
    """Rough solids for the gripper and wrist, which can hide part of the box."""
    return meshes.gripper_triangles(traj.joints(tv))


def pea_masks(res, region):
    frames, rad, traj = res["frames"], res["radius"], res["traj"]
    setup = res["setup"]
    box = scene.container_triangles(scene.BOX_RIM, scene.BOX_RIM_Z, scene.BOX_FLOOR_Z, scene.BOX_INSET)
    tray = scene.container_triangles(scene.TRAY_RIM, scene.TRAY_RIM_Z, scene.TRAY_FLOOR_Z, scene.TRAY_INSET)
    static = np.concatenate([box, tray])
    ras = native.Raster(scene.CAM_R, scene.CAM_t, scene.CAM_F, scene.CAM_K1, scene.W, scene.H)
    ras.tris(static, -2)
    base_depth, base_id = ras.depth.copy(), ras.id.copy()
    reg = region > 0
    out = np.zeros((res["nframes"], scene.H, scene.W), bool)
    k = setup["close_px"]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)) if k > 1 else None
    for i in range(res["nframes"]):
        ras.depth[:], ras.id[:] = base_depth, base_id
        tv = i * res["frame_dt"]
        sc = traj.scoop(tv)
        ras.tris(sc[scene.SCOOP_TRIS], -3)
        ras.tris(arm_occluders(traj, tv), -4)
        flat = res["params"]["flat"]
        axis = np.tile([0.0, 0, 1], (len(rad), 1)) if flat < 0.999 else None
        ras.grains(frames[i], rad * setup["grain_draw"], 0, axis=axis, flat=flat)
        m = (ras.id >= 0)
        if kernel is not None:
            closed = cv2.morphologyEx(m.view(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
            m = closed & (ras.id != -3) & (ras.id != -4)
        out[i] = m & reg
    return out


def in_scoop(points, traj, tv):
    """Grains carried by the scoop: inside the rim outline, between keel and a heap above the rim."""
    _, R, h = scene.forward_kinematics(traj.joints(tv))
    v = (points - h) @ R
    V = scene.SCOOP_V
    rim = V[scene.SCOOP_RIM][:, :2].astype(np.float32)
    inside = np.zeros(len(v), bool)
    cand = (v[:, 2] > V[1, 2] - 0.004) & (v[:, 2] < V[0, 2] + 0.035) & (v[:, 0] > V[4, 0] - 0.01) \
        & (v[:, 0] < V[0, 0] + 0.01) & (np.abs(v[:, 1]) < V[2, 1] + 0.01)
    for j in np.nonzero(cand)[0]:
        inside[j] = cv2.pointPolygonTest(rim, (float(v[j, 0]), float(v[j, 1])), True) > -0.004
    return inside


def tray_grams(res):
    """Mass of the grains resting in the tray (what the scale under it reads)."""
    frames, rad = res["frames"], res["radius"]
    mass = res["params"]["density"] * res["params"]["flat"] * 4.18879 * rad.astype(float) ** 3 * 1000.0
    poly = scene.TRAY_RIM.astype(np.float32)
    lo, hi = poly.min(0) - 0.004, poly.max(0) + 0.004
    out = np.zeros(res["nframes"])
    for i in range(res["nframes"]):
        p = frames[i]
        c = (p[:, 0] > lo[0]) & (p[:, 0] < hi[0]) & (p[:, 1] > lo[1]) & (p[:, 1] < hi[1]) \
            & (p[:, 2] > scene.TRAY_FLOOR_Z - 0.01) & (p[:, 2] < scene.TRAY_RIM_Z + 0.03)
        idx = np.nonzero(c)[0]
        if len(idx):
            idx = idx[~in_scoop(p[idx].astype(float), res["traj"], i * res["frame_dt"])]
        out[i] = mass[idx].sum()
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    render = "--render" in sys.argv
    if len(args) != 2:
        sys.exit(__doc__)
    inp, outdir = args
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    res = simulate(inp, verbose=True)
    region = cv2.imread(os.path.join(inp, "region.png"), 0)
    masks = pea_masks(res, region)
    np.savez_compressed(os.path.join(outdir, "masks.npz"), peas=masks)
    np.savez(os.path.join(outdir, "scale.npz"), grams=tray_grams(res))
    print(f"masks and scale done at {time.time() - t0:.1f}s")
    if render:
        import render as R
        R.render_videos(res, inp, outdir)
        print(f"videos done at {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
