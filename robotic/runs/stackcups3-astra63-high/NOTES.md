# Piper cup simulation

Run `python sim.py IN OUT [--render]`. The two C++ libraries are included with source and can be rebuilt with `make` in a writable copy.

## Calibration and initial conditions

I fitted one fixed pinhole camera with radial distortion, joint zero offsets, a wrist mount, the support plane and the cup dimensions using the development recordings. I tracked the mounting screws on the wrist camera and compared projected geometry with cup contours at rest. The fitted cup is about 109 mm tall with diameters of 89 mm at the rolled rim and 61 mm at the closed end. Motion residuals at different image rows suggested about 33 ms of rolling shutter readout.

For each input, a brightness filter locates the three closed ends in the first image. I backproject those detections and jointly refine the three planar positions against the supplied mask. The objective measures distance to the union of the projected cup outlines and penalizes intersecting rims. All three cups start inverted and at rest.

## Dynamics and rendering

The recorded Cartesian poses drive the hand, with a small calibration from the change in forward kinematics under the joint offsets. The recorded opening drives the two fingers. A 3 kHz solver integrates each cup’s linear and angular momentum under gravity and contact forces. Rounded surface samples test against the floor and the other cups. The fingers have compliant high-friction linings and curved outer faces. Each active contact develops a damped normal force and tangential elastic traction limited by Coulomb friction. These forces and their moments determine whether a cup slips, lifts or tips. I tuned finger dimensions, compliance, damping and friction against development pickups and settling.

A software depth buffer projects the cups and articulated robot, including occlusion. The masks sample one integrated trajectory in horizontal strips. Both RGB views use that same trajectory with procedural meshes, shading and soft shadows. The overhead background uses the first frame with the cups filled in from exposed cloth. The oblique view reconstructs the mat, tape and surroundings.

## Limitations

The model assumes a fixed camera and an initially unobstructed view of the cup tops. Contact compliance approximates plastic flex and permits some penetration. The collision hulls omit the cup cavities, so nesting is inaccurate. Only the fingers can collide with cups. Slight errors in jaw alignment can change a glancing push or shift a placement by several millimeters. Cable shapes, room geometry, lighting and exposure are approximate.
