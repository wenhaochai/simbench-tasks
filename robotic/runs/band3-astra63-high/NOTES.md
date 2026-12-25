# Elastic loop simulator

## Reconstruction and calibration

I fitted the arm link lengths and joint conventions to the logged joint angles and hand positions. I used image measurements of the wrist connector, fingertips, work surface and peg outlines in the development videos to estimate a perspective camera with radial distortion, joint offsets and a half-frame timing offset. In the arm frame, the three capped pegs project horizontally from a vertical board. The loop starts on its edge on the mat.

The simulator samples the median radius of the input mask on rays from its centroid. It interpolates through small occlusions, back-projects to the mat and smooths and resamples by arc length. Local mask widths and a distance transform estimate the material profile and the bulky join. The initial shape also supplies the rest lengths and an estimate of intrinsic curvature, blended slightly toward a round loop.

## Dynamics

The C++ solver advances two closed chains of 48 masses each. Damped springs resist stretching and shearing. Crossbars define a local material frame for bending and twist. The solver integrates gravity, drag, elasticity and contact with 760 semi-implicit steps per video interval. The mat, backstop and peg surfaces apply normal and friction impulses. The loop also has sampled self-contact.

The recorded arm poses drive a fixed finger and a pivoting finger. Contact uses rounded boxes, normal compliance and Coulomb friction relative to the moving surface. The contact reaction can deflect the gripper against its servo stiffness. There is no grasp state or attachment. One forward integration produces all frames. I tuned a single set of geometry, stiffness, damping and friction parameters using development silhouettes and checked sensitivity to changes in robot motion and starting shape.

## Rendering and limitations

A software depth buffer handles visibility for the masks and both videos. A swept surface follows the two chains. The recorded view uses an inpainted first-frame background. The oblique view uses a modeled bench and board. The arm, cables and pegs are built from geometric primitives. The program builds the C++ library with g++ in a temporary output directory.

One view leaves depth, twist, compliance and friction uncertain. Fast swings, slipping past a peg lip and final sliding along the shafts are particularly sensitive to these estimates. Strongly folded starting loops can defeat the radial fit. Collision samples can miss thin contacts. Only the fingers and palm have robot collision geometry. The calibrated robot motion can intersect the rigid scenery, and the rendered details, lighting and hidden background are approximate.
