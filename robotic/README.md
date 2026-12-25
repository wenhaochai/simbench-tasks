# VisualTuringTest, robotic track

An agent gets three real videos of a robot scene, with the recorded motion of the robot, and writes a program that simulates the scene. The program then gets the first frame and the robot motion of other real videos of the same scene, 5 to 102 per task, which the agent has not seen, and must reproduce how the object moves. The object may move only through simulated forces.

Results, figures and videos: https://wenhaochai.com/exps/visual-turing-test.html#robotic. Until 2026-12-23 this track was called SimBench.

## Contents

- `tasks/`: what the agent reads, one file per task.
- `score.py`: the error of a predicted silhouette against the real one, in pixels.
- `run_cases.py`: runs a simulator in a sandbox (bubblewrap) on a folder of recordings and scores it. A recording without an answer (a crash, or more than the time limit) counts as if nothing moved.
- `runs/`: the simulators as the agents handed them in, one folder per run, with the agent's own `NOTES.md` (missing where the agent ran out of time). Some hold a compiled library (`.so`, Linux x86-64) beside its C or C++ source. The digit in the name is the number of development videos. The names end in the model and `-high` for the round that counts; names that end in `-max`, `-astra63` or `-astra63-r2` are from an earlier round.

## Data

The release [`robotic-v1`](https://github.com/wenhaochai/visual-turing-test/releases/tag/robotic-v1) holds one zip per task: `dev/1` to `dev/3` are the development recordings that the agent gets, and `test/EPISODE` are all acceptance recordings (340 in the 16 tasks), named by their episode in the source dataset.

- `in/`: what the program gets, the first frame, the mask of the object in it and `robot.npz`, the recorded robot motion.
- `truth.npz`: the measured silhouette of the object in every frame. `scale.npz` (peas): the mass in the tray in grams.
- `video.mp4`: the recording, for the development recordings and the three acceptance recordings per task that we render. The others are in the source dataset.

```
gh release download robotic-v1 -R wenhaochai/visual-turing-test -p towel.zip && unzip towel.zip
python robotic/run_cases.py robotic/runs/towel3-opus56-high towel/test out
```

The acceptance recordings are public since 2026-12-23. An agent that is tested must not see them: give it `README.md` and `dev/` only, and no network.

## Score

The error is the mean distance that the pixels of the simulated silhouette must move to become the real one. Skill is 1 minus this error, summed over all acceptance videos of the task, divided by the same sum for an object that never moves. A perfect copy scores 1. A program that breaks the physics rule of the task text ([how we read it](RULE.md)) fails and scores 0; the experiment record still lists the skill that we measured. A task is passed when its skill is at least 0.95, so when the error is at most 5% of the error of an object that never moves. The peas also need a skill of at least 0.95 for the mass in the tray. We added this condition after the runs, because an answer without any simulation reaches 0.97 with the outline alone.

The task texts say that three of the acceptance videos are scored. The score uses all of them, because three are too few to rank the models.

## Runs

Each agent works alone in a sandbox without a network or a GPU, with numpy, scipy, OpenCV and MuJoCo. Nine models work at high effort without a time or cost limit (2026-12-24 and 25): Claude in Claude Code, Astra in Codex and Gemini in the Antigravity CLI. A run that was cut by a usage limit or a failure of our machines went on in the same conversation. Claude Sonnet 5.6 has not finished `band`, `carton` and `foam`.

The prompt:

> Read /task/README.md and do the task. Work in /work and hand in /work/submission. Check your simulator on /task/dev before you finish, with and without --render. Nobody can answer questions. There is no time limit and no cost limit: work until the simulator is as good as you can make it. A message of yours without a tool call ends the work and hands it in; then /work/submission is tested as it is.

The earlier round had four models at max effort and a limit of 2 hours.

## Source videos

The licence texts are in [`LICENSES`](../LICENSES), the sources in [`NOTICE`](../NOTICE).

| Task | Dataset on Hugging Face | License |
|---|---|---|
| `pusht` | `lerobot/columbia_cairlab_pusht_real` | MIT |
| `block`, `pot` | `lerobot/ucsd_pick_and_place_dataset` | MIT |
| `towel` | `Dimios45/yam_towel_fold` | Apache-2.0 |
| `rope` | `356c/so100_rope_reposition_1` | Apache-2.0 |
| `peas` | `rtrtwrw/granular-material-pour-pea-sweep` | Apache-2.0 |
| `beads` | `Anlorla/sweep_to_CE_2_binmask_nolanguage_lerobot30` | Apache-2.0 |
| `toss` | `lirislab/so100_throw_red_cube` | Apache-2.0 |
| `band` | `roboseasylabs/hang_the_rubber_band` | Apache-2.0 |
| `carton` | `arclabmit/lx7r_flip_cube_dataset` | Apache-2.0 |
| `racket` | `RoboCOIN/Airbot_MMK2_move_tennis_racket_ball` | Apache-2.0 |
| `mug` | `khoviadin/hang_mug_on_wooden_hanger` | Apache-2.0 |
| `stackcups` | `renesas-rdk/pyramid_cup_stack` | Apache-2.0 |
| `teabox` | `Beegbrain/moss_open_drawer_teabox` | Apache-2.0 |
| `micro` | `RoboCOIN/AI2_Alphabot_2_open_microwave` | Apache-2.0 |
| `foam` | `yunshuang/bimanual-widowxai-flip-box` | Apache-2.0 |

`table.png` in `foam3-opus56-max`, `kitchen.png` in `pot3-opus56-max` and `plate.png` in `pusht3-sonnet56-max` are still images of the empty scene, made by the agents from the development videos. The same holds for `scene_still.png` in `rope3-opus56-high`, `background.png` in `rope3-sonnet56-high` `table.png` in `towel3-opus56-high`, `plate.png` in `pot3-opus56-high` and the cut-out textures `materials.png` in `toss3-astra62-high`.

Labels that end in `-r2` or `-r3` are repeats: the same task, prompt and limits given to a new agent, to measure how much the score changes from run to run (four tasks drawn at random, two models).
