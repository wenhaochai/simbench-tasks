# Two-arm foam simulator

**Calibration.** I recovered link transforms from joint and hand data. Robot landmarks, wrist camera tracks and bench lines constrained the pinhole camera, radial distortion, base poses and timing offset. Flat and upright silhouettes gave an outer size of 318 × 305 × 118 mm. Each run starts with the foam resting flat. I estimate horizontal position and yaw from the supplied mask by fitting projected support lines with a robust loss for occluded corners.

**Dynamics.** The joints drive forward kinematics. The opening spaces two rows of finger pads. Overlapping spheres represent the fingers, carriers, wrist cameras and wrists. Cubic Hermite curves interpolate sphere positions. A free rigid body advances under gravity and contact forces at steps of at most 1/600 s. The solver integrates linear and angular momentum and updates a unit quaternion.

Eight corners contact the table. The hands contact a rounded box envelope with a compliant response, crushing plateau and delayed recovery. Tangential springs and dampers model sticking, with an anisotropic friction limit and lower sliding friction. Contact history clears at separation. I fitted one shared set of contact parameters, mass properties, pad geometry and base offsets across the development clips by numerical search against silhouettes and estimated poses. I tested small perturbations of initial pose and arm alignment during selection.

**Views.** A CPU triangle rasterizer projects the same simulation into both cameras. Procedural geometry includes foam slots and recesses, arms, wiring and bench. Masks fill enclosed foam holes while retaining arm occlusions. The recorded view uses the first image for the stationary surroundings outside the bench.

**Limitations.** The collision envelope bridges recesses. Contact compliance combines arm flex and foam deformation, so visible gaps or deep intersections are possible. Upper links and bench fittings lack collision response. Small alignment changes can alter slip and tipping. The first development run underestimates yaw and the second misses the timing and extent of the slip and retry.

Each included library was built from its source with `g++ -std=c++17 -O3 -ffast-math -fPIC -shared NAME.cpp -o NAME.so`.
