# Microwave door simulator

`python sim.py IN OUT [--render]`: one forward MuJoCo run (1 ms steps) from first to last frame; about 5 s, about 70 s with `--render`.

## How it works
- **Start state.** `model.fit_pose` finds the microwave (x, y, yaw) from `first.png` and `mask_door.png`: window corners, display, orange key, door outline.
- **Robot.** `robot.npz` prescribes the 14 arm joints and the finger angles and nothing else. A small inverse-kinematics step puts each hand exactly at
  its recorded pose. (`hand_rot` is a rotation vector, not Euler angles as the README says.)
- **Microwave.** Every part is a body moved by forces: a sprung *button*; a damped *lever* that the button pulls once it is 5.5 mm in; a sprung *pawl*
  lifted by the lever; a *hook* on the door, held by the pawl by contact only; a spring *kicker* that pushes the free door by contact; a *hinge* with dry
  friction and little damping. The robot acts only by contact: fist on button, finger pads on door. Pushed home, the hook lifts the pawl and drops in
  behind it. Tested with changed motions: no press, door stays shut; no push, it stays open; short push, it stays ajar.
- **Output.** `silhouette.py` draws the simulated door minus the robot bodies in front of it, seen by the fixed calibrated camera. `render.py` draws the
  same states: the first frame without the robot is projected on table, curtain, housing and door; robot, oven inside, hooks and edges are modelled.

## What was fitted on dev/1..3
- Camera, size of the microwave, hinge position, robot arm axes (rms 0.7 mm).
- Release depth and lever damping (opening time). The three videos fix only their combination; of the equally good pairs I took one with a light
  release and a slow lever, because then a slightly weaker press still opens the door.
- Kicker spring 235 N/m over 35 mm and hinge friction 0.10 N m (opening speed, resting angle).
- Contact surface of the closed finger pads; outline of the robot. A 12 mm shift of the right arm along the line of sight, so that the fist reaches the
  button (the image does not show this depth).
- For the look only: colours, light directions, tint of the open door.

Result on dev (`score.py`): skill 0.95, mean error 1.7 / 1.7 / 2.4 px (35 to 41 px if nothing moved).

## What is wrong with it
- The camera is not still in the videos: the picture jumps by 1 to 9 px, partly with the reach of the arms. I keep it fixed, as the task says. This
  makes about a quarter of the remaining error.
- The door rests at 65.2 deg in every run; in the videos at 64.8, 66.2 and 66.6 deg. Closing is up to 2 deg off near the latch.
- The press has little reserve: if the fist stopped 5 mm earlier than in dev/1 or dev/2, the door would stay shut.
- The truth masks leave out thin parts of the outer face at grazing angles while the hand pushes; I did not copy that.
- Table, housing and robot are rigid and fixed; the robot is not pushed back. Hand colliders are simple boxes, slimmer than the real parts.
- What lies outside the first frame (sides, rest of the curtain) is made up, the robot has no torso, and shadows fall only on the table.
