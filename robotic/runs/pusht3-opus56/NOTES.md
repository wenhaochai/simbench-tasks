# Pushed T-block simulator

**Run**: `python sim.py IN OUT [--render]`. Python with numpy and opencv, plus imageio-ffmpeg to write the videos. The whole run is deterministic.

## How it works
1. **Start** (`sim.py`): the block pose (x, y, angle) is fitted to `mask_T.png` with the calibrated camera. This is the only use of image data for the block.
2. **Physics** (`physics.py`, own engine): planar rigid-body dynamics, 10 steps per frame.
   - The block outline has 8 edges. The stick is a disc that follows `tip` (spline between frames).
   - Stick-block contact: no penetration, push only, Coulomb friction. Solved by Gauss-Seidel on contact impulses.
   - Table friction: Coulomb friction at 240 points of the base, implicit in the velocity, with a load distribution over the base. Because the stick pushes above the table, the load moves towards the front of the block (moment balance).
   - Only these forces move the block. There is no attachment, path correction or choice between runs. If the stick never touches the block, it never moves.
3. **Masks**: the two boxes of the T, projected with the camera.
4. **Pictures** (`render.py`): numpy ray caster. The arm is a UR5-like model with closed-form inverse kinematics from `tip`. `novel.mp4` is the same run seen from the left side of the table.

## What was fitted (on the three dev videos)
- Camera (pose, focal length, centre), block size (bar 156x40 mm, stem 114x40 mm, height 32 mm): from silhouettes and the visible stick tip.
- 14 physics numbers in `params.json`, in this order: table friction x g, stick friction, stick radius, load distribution (3), contact softness, stick offset x/y, time lag, friction smoothing speed, push height, speed dependence of friction, load distribution (1 more). Method: CMA-ES on many 6 s windows and robustly weighted errors.
- Arm base and flange height: from robot silhouettes. Colours by eye.
- `plate.png` is one still image of the empty scene (per-pixel statistics of the dev frames, robot and block removed). `wall.png` is its wall part. No video frames are stored or replayed.

## Results
- Fitted on all three dev videos: skill 0.958 (mean error 1.4 / 0.4 / 5.7 px).
- Held out (physics fitted on two videos, tested on the third; camera and block size from all three): skill 0.756 (mean error 31.5 / 1.8 / 6.6 px). This is the better guide for new videos.

## What is wrong with it
- Pushing is sensitive: when the stick pushes close to the line through the centre of friction, or just catches a corner, a sub-millimetre change can flip the turning direction. Later contact often brings the block back, but not always. Video 3 (fast first push) has the largest error.
- The fitted load sits mostly at the ends of the T. This gives the right resistance to turning, but it is an effective description and was not measured. Table friction and push height are only weakly separated.
- The motion is planar: no tipping, no lifting, no bending of the stick, sharp block corners.
- The stick position between the 10 Hz samples is interpolated, and video timing jitters by about 0.1 frame.
- The arm is built from simple shapes, without screws, bracket or logos. Shadows are soft blobs. In the novel view the room beyond the recorded picture is invented.
