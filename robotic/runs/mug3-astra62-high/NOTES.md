# Mug-tree simulator

The simulator fits the initial upright mug to the supplied mask, lip and handle edges. It locates the wooden foot in the table plane and fits the post and pegs to the first image. I estimated the fixed pinhole camera and the 0.20 s robot-to-image clock offset by matching gripper features across the development videos. The table height, mug profile, handle, rack dimensions and effective finger contact surfaces are shared across runs.

MuJoCo integrates a free rigid mug under gravity. Convex wall segments surround a hollow interior, and a bent strap with a crossbar forms the handle. The robot drives two force-limited slides. Each tapered finger has a spring-loaded bending joint. Normal contact and Coulomb friction between the pads and the mug wall transmit the lifting force. Contacts with the table, post and inclined pegs determine where the mug settles after release. I fitted the effective pad pitch and wood friction using the lifts and the subsequent settling motion. Both views and the visible-surface mask use the same integrated pose.

A CPU triangle rasterizer resolves occlusion by depth. The recorded view uses the first frame for the static background and visible surface texture. The alternate view uses the fitted camera to project the table texture onto the bench, with reconstructed UR5 links, wrist, fingers, rack and room surfaces.

The real fingers flex along their length, while the model concentrates that compliance at one joint per pad. The wall thickness, mass distribution and friction are estimates. Small errors in peg depth or pad pressure can change a marginal grasp or hang. The lighting, cables and surfaces outside the first view are approximate.
