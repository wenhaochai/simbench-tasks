# Brush and bead simulator

## Geometry and calibration

The shared table frame uses millimetres. I fitted a perspective camera, two base transforms, brush mounts and a common 0.12 s exposure delay to brush landmarks and outlines in the development videos. I estimated arm axes and link dimensions from joint and hand records. Hand poses drive the tools and joint angles animate the rest of the arms.

## Dynamics

I back-project the input bead mask onto the table, exclude small disconnected reflections, and fit a disordered packing with slightly varying grain sizes and friction. I relax overlaps only during initialization. Each grain represents a small patch of material supported by the table.

One deterministic simulation runs at 32 semi-implicit Euler steps per 100 ms. The solver tests grains against the moving bristle edges, modeled as rounded segments with flexible tips. Contact load depends on tip height and lateral penetration. Contacts use normal springs, damping and friction limited by normal force. Grain pairs exchange equal and opposite forces. Table friction can stop a grain or hold it at rest. I fitted effective contact geometry, compliance, packing and friction using silhouette distances and overlap at several spatial scales. All inputs use the same settings.

## Imaging and limitations

The mask projects grain footprints with fitted blur and threshold at the observed 2×2 color sampling resolution. A depth buffer accounts for the robot hiding grains. Both videos use the same grain trajectories, procedural meshes and a software rasterizer. The recorded view estimates table lighting from exposed blue pixels in the input image.

The planar model approximates piling by compression. It misses vertical stacking, individual grains rolling or bouncing, and some leakage through bristles. Piles tend to be narrower and gaps cleaner than in the recordings. Small height errors matter at touchdown. Housings, cables, lighting and unseen table surfaces are approximate. The development score is an in-sample check.

Each shared library was built from the adjacent source with `g++ -std=c++17 -O3 -ffast-math -fPIC -shared NAME.cpp -o NAME.so`.
