# Tabletop pushing simulator

The simulator fits the initial planar position and angle of a rigid, extruded T to the supplied mask. It compares the observed contour with the projection of two intersecting rectangular prisms. I calibrated the table-to-image projection, the T dimensions and the controller coordinate registration from the development examples. The fitted T spans about 156 mm in both directions and is 31 mm high.

The recorded tip samples drive a cylindrical stick along a shape-preserving cubic interpolant. At each substep the solver finds the stick's contacts with the rounded edges of the T. It solves for compressive normal impulses and friction-limited tangential impulses, including simultaneous contacts in an inside corner. The T starts at rest. Its linear and angular velocities follow from those impulses, gravity and friction at nine points grouped into three support regions. The support loads shift under an elevated push. I fitted shared support positions, friction coefficients, inertia and a small table inclination using development pushes of different lengths and perturbed initial-pose estimates. Each invocation integrates one trajectory and projects its full silhouette throughout.

Both videos use that trajectory. An articulated elbow-up arm follows the stick. The camera rendering combines a reconstructed stationary background with depth-tested meshes, soft shadows and surface detail from the input photograph. The second camera looks down from the side. The native solver and rasterizer are supplied with their C++17 sources.

The underside pressure distribution and friction are inferred. Slight changes in sliding or rotation can make the stick catch a different edge on a later push. The model assumes continuous support on the tabletop. The arm geometry, reflections and surfaces outside the recorded view are approximations.

The official development score was 0.983, with mean silhouette errors of 1.6, 0.5 and 0.9 pixels on the three clips.
