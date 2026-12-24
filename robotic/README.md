# VisualTuringTest, robotic track

An agent gets three real videos of a robot scene, with the recorded motion of the robot, and writes a program that simulates the scene. The program then gets the first frame and the robot motion of other real videos of the same scene, 5 to 102 per task, which the agent has not seen, and must reproduce how the object moves. The object may move only through simulated forces.

Results, figures and videos: https://wenhaochai.com/exps/visual-turing-test.html#robotic. Until 2026-12-23 this track was called SimBench.

## Contents

- `tasks/`: what the agent reads, one file per task. `tasks/one-video/` holds the texts of the first runs, which had one development video and no physics rule.
- `score.py`: the error of a predicted silhouette against the real one, in pixels.
- `run_cases.py`: runs a simulator in a sandbox (bubblewrap) on a folder of recordings and scores it.
- `runs/`: the simulators as the agents handed them in, one folder per run, with the agent's own `NOTES.md` (missing where the agent ran out of time). The digit in the name is the number of development videos. The names of the second round end in `-max`, or in `-astra63` and `-astra63-r2` for Astra 6.3.

## Data

The release [`robotic-v1`](https://github.com/wenhaochai/visual-turing-test/releases/tag/robotic-v1) holds one zip per task: `dev/1` to `dev/3` are the development recordings that the agent gets, and `test/EPISODE` are all acceptance recordings (340 in the 16 tasks), named by their episode in the source dataset.

- `in/`: what the program gets, the first frame, the mask of the object in it and `robot.npz`, the recorded robot motion.
- `truth.npz`: the measured silhouette of the object in every frame. `scale.npz` (peas): the mass in the tray in grams.
- `video.mp4`: the recording, for the development recordings and the three acceptance recordings per task that we render. The others are in the source dataset.

```
gh release download robotic-v1 -R wenhaochai/visual-turing-test -p towel.zip && unzip towel.zip
python robotic/run_cases.py robotic/runs/towel3-opus56 towel/test out
```

The acceptance recordings are public since 2026-12-23. An agent that is tested must not see them: give it `README.md` and `dev/` only, and no network.

## Score

The error is the mean distance that the pixels of the simulated silhouette must move to become the real one. Skill is 1 minus this error, summed over all acceptance videos of the task, divided by the same sum for an object that never moves. A perfect copy scores 1. A program that breaks the physics rule of the task text fails and scores 0; the experiment record still lists the skill that we measured. A task is passed when its skill is at least 0.95, so when the error is at most 5% of the error of an object that never moves.

Until 2026-12-23 10:50 ET the score used three of the acceptance videos, and the task texts still say so. Three videos are too few to rank the models, so the score now uses all of them. The task texts stay as they are, so that all agents read the same text.

## Runs

Each agent works alone in a sandbox without a network or a GPU, with numpy, scipy, OpenCV and MuJoCo. All models, Astra 6.3 included, use the same agent program, Claude Code.

**Second round (2026-12-24, the main result).** Effort max for every model, 2 hours, no cost limit. The runs are added here as they finish. Six tasks of Astra 6.3 (`pusht`, `block`, `pot`, `towel`, `rope`, `peas`) count with their run `-r2`: in the run before, our program showed the agent a wrong cost, about four times too high, and the agent stopped early.

**First round (2026-12-23).** The default effort of the agent program (medium for Claude Opus 5.6), 2 hours and $10. The limit of $10 cut three runs of Claude Opus 5.6: `towel3`, `band3` and `racket3`.

The prompt of the first round is below. In the second round the words about the cost are left out.

> Read /task/README.md and do the task. Work in /work and hand in /work/submission. Check your simulator on /task/dev before you finish, with and without --render. Nobody can answer questions. You have 2 hours, until HH:MM UTC by the clock of `date`, and $10 of model cost. When either runs out you are stopped at once, and /work/submission is tested as it is at that moment.

The last two sentences were added during the first round. The runs `*3-opus56` and `*3-haiku55` of `pusht`, `block` and `pot`, `block3-sonnet56` and the runs with one development video did not have them. Two of those early runs reached the limit in the middle of their work (`pusht3-sonnet56-cut`, `pot3-sonnet56-cut`); they are kept here, and both are run again with the full prompt.

## Source videos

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

`plate.png` in the Push-T runs, `background.png` in `foam3-opus56` and `plate.png` in `rope3-opus56-r2` are still images of the empty scene, made by the agents from the development videos.

Labels that end in `-r2` or `-r3` are repeats: the same task, prompt and limits given to a new agent, to measure how much the score changes from run to run (four tasks drawn at random, two models).
