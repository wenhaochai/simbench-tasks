# Stove-to-sink simulator

The pot is a free rigid body in MuJoCo. Its collision geometry consists of a bottom disk, 28 tapered wall sectors and two short ears. The stove supports its base, and the recessed sink has sloping sides, rounded corners and a lower floor. The model uses the tracker length unit throughout, with gravity of 98.1 units/s² and a 1.5 ms integration step.

The robot state supplies a Cartesian wrist target and a target separation for two coupled finger slides. A spring-damper servo drives the wrist. Force-limited actuators close the jaws, which have rounded ends and higher-friction inner pads. The pot can slide, pivot, lift, slip and drop through the contact forces in this system. Each prediction integrates one trajectory.

I fitted the fixed pinhole camera using wrist features tracked through the development recordings. I used the stove and sink edges, pot outlines, and observed contact and release motions to calibrate the scene dimensions, finger shape, surface friction and compliance. The radius and height are shared across runs. At initialization, the simulator fits the pot's horizontal position and yaw to the supplied silhouette, the blue interior and the highlight on the front ear.

A supersampled triangle renderer resolves visibility against the hand and the kitchen. The initial silhouette calibrates the threshold for a blurred boundary. Both video views use the same poses. The supplied first image provides surface appearance where visible. Procedural materials fill newly exposed regions of the stove, basin and cabinet. The novel camera looks down from near the front of the counter.

Grazing contact is the largest uncertainty. Small changes in initial depth or pad alignment affect how far the first push sends the pot and whether the next approach straddles its wall. The effective friction, sink depth and compliance are estimates. The proximal arm pose is reconstructed from the wrist and an estimated shoulder position. Reflections, shadows and surfaces hidden in the first image are approximate.
