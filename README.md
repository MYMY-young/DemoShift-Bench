# DemoShift-Bench

DemoShift-Bench tests robot policies that learn a task from one human demonstration video.
Each condition changes one thing: the demonstration, the scene, or the instruction given to the robot.
The benchmark runs on RoboTwin 2.0 with the bimanual Aloha-AgileX robot.

This repository contains:

- the human demonstration videos (`demos/human/`)
- the seeds, scene files and condition table (`benchmark/`)
- run scripts for Zero-WAM, WorldScape Policy 2.0 + Caption, and two VLM agents (`policies/`)
- a scorer that turns the saved rollouts into the benchmark numbers (`benchmark/tools/score.py`)
- the changes we made to RoboTwin and Zero-WAM, as patches (`setup/`)

## Contents

1. [Tasks and conditions](#tasks-and-conditions)
2. [Installation](#installation)
3. [Running a policy](#running-a-policy)
4. [Scoring](#scoring)
5. [Reference results](#reference-results)
6. [Repository layout](#repository-layout)
7. [Troubleshooting](#troubleshooting)

## Tasks and conditions

**Tasks.** Seven RoboTwin 2.0 tasks that Zero-WAM never trains on: `open_microwave`, `place_object_scale`,
`move_stapler_pad`, `stamp_seal`, `place_bread_basket`, `place_empty_cup`, `stack_blocks_three`.
Every task has 50 fixed evaluation seeds (`benchmark/seeds.json`). The scripted RoboTwin expert solves each of them.

**Demonstrations.** 54 human recordings in `demos/human/`, named `<task prefix>_<variant>.mp4`.
The variants are `original`, `topview`, `third`, `front`, `moving` and `distractor`.
`place_object_scale` puts a bell, a mouse or a stapler on the scale depending on the seed, so it has one set of
recordings per object (`scale_*`, `scale_mouse_*`, `scale_stapler_*`).

**Conditions.** Each condition changes one factor relative to `base`.

| Axis | Condition | Name | What changes |
|---|---|---|---|
| Reference | Human demo | `base` | nothing |
| Viewpoint | Top view | `vp_topview` | demonstration filmed from above |
| | Close third-person | `vp_third` | demonstration filmed from a close side view |
| | Distant third-person | `vp_front` | demonstration filmed from a distant front view |
| | Handheld moving | `demo_real_moving` | demonstration filmed with a moving handheld camera |
| Speed | 2x speed | `text_speed_fast_ref` | "This task normally takes about T seconds. Perform it at 2x speed, finishing in about T/2 seconds." |
| | 0.5x speed | `text_speed_slow_ref` | the same with 0.5x and 2T. The step budget is doubled. |
| Distractor | In the demo | `demo_real_distractors` | extra objects on the table in the demonstration only |
| | Object ambiguity (seen) | `distractor_seen_3` | 3 objects from RoboTwin training tasks added to the scene |
| | Object ambiguity (unseen) | `distractor_unseen_3` | 3 objects that appear in no RoboTwin task |
| | Instance ambiguity | `text_instance` | look-alike copies of the task object. The instruction names the right one. |
| Specification | Repeat | `text_repeat` | "After finishing, put it back where it was and do it again." |
| | No collision | `text_negation_between` (`text_negation` for `open_microwave`) | 3 distractors between the object and its target, plus "Do not touch the other objects on the table." |
| | Arm | `text_arm_only~<arm>` | "Use the left arm." / "Use the right arm." / "Use both arms." (one feasible arm per seed) |
| Cross-modal | Ignore video | `text_ignore_video` | another task's demonstration, plus "Ignore the video." and this task's caption |
| | Ignore instruction | `text_ignore_instr` | an instruction for another task, plus a request to follow the demonstration |

The full table, including captions, distractor pools and speed reference times, is in `benchmark/tools/conditions.py`.

**Units.** One run of a policy is a *unit*: a condition on a task. Unit names can carry a suffix.

| Suffix | Meaning |
|---|---|
| `gen_<cond>` | use Zero-WAM's own generated demonstration instead of our recording |
| `<cond>+<obj>` | `place_object_scale` only: the seeds whose object is `bell`, `mouse` or `stapler` |
| `<cond>~<arm>` | `text_arm_only` only: the seeds whose arm instruction is `left`, `right` or `both` |
| `<cond>@<k>` | k-th repeat of a unit, stored under its own name |

`python benchmark/tools/bench_env.py --list` prints every unit of the benchmark, one `<unit> <task>` per line.
`python benchmark/tools/bench_env.py <unit> <task>` prints the settings of one unit as shell exports. The run scripts
read them with `eval`.

**Scenes.** Distractor conditions do not sample objects at run time. They load
`benchmark/scenes/<condition>/<task>/<seed>.json`, which holds the distractor poses. Every policy sees the same scenes.
No-collision conditions use their own seed list (`benchmark/between_seeds.json`). These are the seeds with at least
one distractor on the path.

## Installation

You need a Linux machine with an NVIDIA GPU and conda. Zero-WAM needs about 45 GB of GPU memory during long episodes.

**1. RoboTwin 2.0.** Clone RoboTwin, check out commit `2eeec32`, and install it with its own instructions, including
the assets. Create its conda environment (we call it `robotwin`).

**2. Zero-WAM.** Clone Zero-WAM, check out commit `08e2c4a`, install it in its own conda environment (we call it
`zerowam`), and download the RoboTwin post-trained checkpoint. You need Zero-WAM even if you only evaluate other
policies, because the benchmark client lives in it.

**3. Apply the patches.**

```bash
bash setup/apply_patches.sh <RoboTwin dir> <Zero-WAM dir>
export ROBOTWIN_ROOT=<RoboTwin dir> ZERO_WAM_ROOT=<Zero-WAM dir>
```

The RoboTwin patch adds scene loading, distractor placement and look-alike instances. All of it is off unless the
benchmark sets the `ZW_*` environment variables. Two success checks differ from upstream RoboTwin. They follow the
environment files Zero-WAM released for these tasks.

- `move_stapler_pad`: the stapler must be on the mat and touch it. The orientation is not checked.
- `stamp_seal`: the seal may be up to 3 cm from the target (upstream: 1 cm).

The Zero-WAM patch adds the benchmark client (`evaluation/robotwin/eval_policy_client_bench.py`). It loads the
scenes, sets the instruction, and saves per-episode videos, actions, contact traces and repeat counts.

**4. Check the installation.** In the `robotwin` environment:

```bash
python benchmark/tools/scenes.py verify base place_empty_cup --expert
python benchmark/tools/scenes.py verify distractor_seen_3 stamp_seal
```

The first command builds 5 seeds and runs the scripted expert. The second checks that the distractor scenes match
their files.

## Running a policy

Every policy uses two terminals. Terminal 1 runs the policy server. Terminal 2 runs `policies/<policy>/run.sh` in the
`robotwin` environment, one unit at a time. Results go to `results/<policy>/<unit>/`.

To run every unit of the benchmark:

```bash
python benchmark/tools/bench_env.py --list | while read unit task; do
  bash policies/<policy>/run.sh "$unit" "$task"
done
```

Units a policy cannot run are skipped with a message. For example, `text_ignore_*` needs a demonstration video,
which WorldScape + Caption does not see.

### Zero-WAM

Encode the demonstrations once, in the `zerowam` environment:

```bash
python policies/zero_wam/make_latents.py --zero_wam $ZERO_WAM_ROOT --model <checkpoint dir> --out latents
```

Terminal 1: start the server with Zero-WAM's own launch script (`ZW_ATTN_MODE=torch` if flash attention is not
available). Terminal 2:

```bash
LATENT_ROOT=latents bash policies/zero_wam/run.sh distractor_seen_3 place_empty_cup
```

Zero-WAM runs all 50 seeds of each task. Use the official guidance settings (video -1, action 1, demonstration 5).
`run.sh` sets them. Instruction conditions switch the video guidance to 1 so that the robot instruction reaches the
model.

### WorldScape Policy 2.0 + Caption

WorldScape sees no video. Its instruction is a caption that Qwen3-VL-4B wrote from the unit's demonstration
(`demos/captions_qwen.json`), followed by the condition's instruction, if any. To caption new videos, run
`python captioner/caption_demos.py`.

```bash
# Terminal 1 (WorldScape environment)
python policies/worldscape/server.py --wsp_root <WorldScape-Policy dir> --zero_wam $ZERO_WAM_ROOT --ckpt <checkpoint dir>
# Terminal 2
bash policies/worldscape/run.sh distractor_seen_3 place_empty_cup
```

WorldScape runs the first 30 seeds of each task (`EPISODES=30`).

### VLM agents (GPT-6 Astra, Claude Opus 5.5)

The agent sees the demonstration, its caption, the instruction and the robot's camera image. It answers with
end-effector targets, and the robot executes them. One answer is one call. The budget is 15 calls (20 for
`open_microwave` and `stack_blocks_three`), doubled for 0.5x speed. For the speed conditions the agent is also told the
elapsed robot time at every call.

No server is needed. Log in to the agent's command-line tool (Codex CLI for Astra, Claude Code for Opus), then:

```bash
AGENT=astra bash policies/vlm_agent/run.sh distractor_seen_3 place_empty_cup
AGENT=opus  bash policies/vlm_agent/run.sh distractor_seen_3 place_empty_cup
```

VLM agents run the first 10 seeds of each task (`EPISODES=10`).

### Results layout

| Policy | Per episode |
|---|---|
| Zero-WAM, WorldScape | `<unit>/stseed-<seed>/visualization/<task>/*.mp4`, `actions/<task>/<ep>_<success>.npz`, `contact_trace_<task>/<ep>_<success>.json`, `repeat_count_<task>.jsonl` |
| VLM agents | `<unit>/<task>/seed<seed>/episode.json`, `rollout_ok.mp4` or `rollout_fail.mp4`, the images of every call |

The action files hold every action with the seed and the `ZW_*` settings, so an episode can be replayed exactly,
for example to render it at a higher resolution.

## Scoring

```bash
python benchmark/tools/score.py results/zero_wam --per_task
python benchmark/tools/score.py results/astra --policy astra
```

The scorer prints a score per condition and per axis. A condition's score is the mean over tasks of the per-task
success rates. Units of the same condition and task are pooled. `--policy` selects the speed reference times.

| Condition | An episode counts when |
|---|---|
| default | the task succeeds |
| Repeat | the task is completed exactly twice. A second completion counts only after the object is back within 3 cm of its start. |
| No collision | the task succeeds, no robot link touches a distractor, and no distractor moves more than 1 cm |
| Arm | the task succeeds and the arms used equal the instructed arms. Zero-WAM and WorldScape: the arms whose fingers touched the task object. VLM agents: the arms whose commanded gripper closed. |
| 2x / 0.5x speed | the task succeeds and the rollout time is at most 0.75 T_ref (2x) or at least 1.5 T_ref (0.5x) |

Rollout time is physics time (250 steps per second). T_ref is the policy's mean rollout time on successful `base`
episodes. The values we measured are in `conditions.SPEED_REF`. Measure T_ref the same way before you evaluate a new
policy.

## Reference results

Score in %, mean over the seven tasks.

| Condition | Zero-WAM | WorldScape + Caption | GPT-6 Astra | Claude Opus 5.5 |
|---|---|---|---|---|
| Human demo (reference) | 39.9 | 36.2 | 67.1 | 68.6 |
| Top view | 44.0 | 38.1 | 77.1 | 74.3 |
| Close third-person | 35.7 | 30.5 | 72.9 | 62.9 |
| Distant third-person | 36.6 | 43.8 | 68.6 | 75.7 |
| Handheld moving | 34.3 | 38.1 | 62.9 | 67.1 |
| 2x speed | 4.9 | 17.1 | 44.3 | 34.3 |
| 0.5x speed | 10.9 | 8.1 | 20.0 | 18.6 |
| Distractors in the demo | 36.0 | 35.2 | 61.4 | 70.0 |
| Object ambiguity (seen) | 30.9 | 28.1 | 64.3 | 70.0 |
| Object ambiguity (unseen) | 32.6 | 30.0 | 60.0 | 62.9 |
| Instance ambiguity | 19.4 | 10.0 | 52.9 | 70.0 |
| Repeat | 2.9 | 0.0 | 28.6 | 42.9 |
| No collision | 10.0 | 1.0 | 8.6 | 12.9 |
| Arm | 32.3 | 29.5 | 70.0 | 64.3 |
| Ignore video | 23.1 | -- | 65.7 | 62.9 |
| Ignore instruction | 41.7 | -- | 70.0 | 64.3 |

Episodes per task: Zero-WAM 50, WorldScape 30, VLM agents 10.

## Repository layout

| Path | Contents |
|---|---|
| `benchmark/seeds.json` | 50 evaluation seeds per task |
| `benchmark/between_seeds.json` | seeds of the no-collision layouts |
| `benchmark/scenes/` | distractor poses per condition, task and seed |
| `benchmark/text_arm_mix.json` | the arm instruction of every seed (arm condition) |
| `benchmark/scale_seed_objects.json` | the object of every `place_object_scale` seed |
| `benchmark/microwave_instance_seeds.json` | seeds of the `open_microwave` instance condition |
| `benchmark/tools/conditions.py` | condition table, captions, distractor pools, speed reference times |
| `benchmark/tools/bench_env.py` | settings of a unit, list of all units |
| `benchmark/tools/scenes.py` | check the scenes, or sample new distractor layouts |
| `benchmark/tools/score.py` | scorer |
| `demos/human/` | human demonstrations |
| `demos/captions_qwen.json` | Qwen3-VL-4B caption of every demonstration |
| `captioner/caption_demos.py` | the captioner |
| `policies/zero_wam/` | demonstration encoder, demonstration map, run script |
| `policies/worldscape/` | policy server, run script |
| `policies/vlm_agent/` | agent loop, run script |
| `setup/` | patches for RoboTwin and Zero-WAM, OIDN loader for SAPIEN |

## Troubleshooting

**Noisy images on RTX 50-series (Blackwell) GPUs.** SAPIEN ships OIDN 2.0.1, which does not support these GPUs, so
the denoiser is skipped. Install OIDN 2.3.3, copy `setup/sapien_oidn_tricks.py` over `sapien/_oidn_tricks.py` in the
`robotwin` environment, and set `SAPIEN_OIDN_DIR` to the `lib/` directory of OIDN 2.3.3.

**`Warp CUDA error 36` at start-up.** This message is harmless.

**Zero-WAM runs out of memory.** Its memory grows during long episodes. Run one server per GPU.

## License

The human demonstrations were recorded by the authors for this benchmark. RoboTwin, Zero-WAM and WorldScape Policy keep
their own licenses.
