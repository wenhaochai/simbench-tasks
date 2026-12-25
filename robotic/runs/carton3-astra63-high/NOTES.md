# Carton simulator

The two C++17 libraries are prebuilt for the supplied environment. A Makefile is included.

## Calibration and initialization

I calibrated a fixed pinhole camera by aligning projected arm and wrist edges with the development footage. I estimated table height and carton dimensions (148 × 96.7 × 104 mm) from the starting views. At run time, `scene.py` fits planar position and yaw by minimizing distances from the mask boundary to a projected cuboid. Brightness near the label resolves the half-turn ambiguity. The carton starts at rest.

The flange pose drives the palm, and seven joint angles drive the arm meshes. Smoothed, delayed finger readings drive articulated chains with fitted gains, stops and offsets. I filled repeated stale arm readings before large startup jumps. I fitted the chains to observed fingertips and tuned contact and motion parameters against estimated carton poses, slips and landings in all three development sequences. I checked sensitivity to timing, friction and initial pose. `fit.json` holds the shared hand and material parameters.

## Dynamics and images

`dynamics.cpp` integrates a free rigid body with elevated inertia for the hollow shell. Each 0.1 s interval has 110 steps. Forces are gravity and unilateral spring-damper contacts between the carton and the benches, wrist, palm and finger pads. The hand uses moving spheres. Contact patches accumulate tangential displacement with a Coulomb friction limit. Hand patches also resist twisting and rolling with load-dependent torque limits. Patch memory clears on separation. Picking up, sliding and dropping emerge from these forces in a single integration.

A CPU triangle rasterizer renders the same poses for masks and both videos. The depth buffer gives the visible carton pixels. The hand mesh depicts deflection of the contact springs. I reconstructed the fixed background from the supplied first image and modeled the lab furniture for the elevated side view.

## Limitations

The springs combine drive compliance, pad compression and carton flexibility. Deflections can exceed 20 mm and the fingers can visibly intersect the carton. Only carton corners touch the benches. Arm links above the wrist, cables and small props have no collision shapes. Timing errors can change grasp success, release speed and spin. For example, in the second development clip the simulated box lands on its side while the real one stands on end.
