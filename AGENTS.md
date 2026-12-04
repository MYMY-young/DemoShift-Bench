# AGENTS.md

Technical reference for DemoShift-Bench, written for coding agents and for readers who need the details.
[README.md](README.md) has the short path: install, run, score. Read it first for the commands.

## What the benchmark is

DemoShift-Bench tests robot policies that learn a task from one human demonstration video. Each condition changes
one thing relative to `base`: the demonstration, the scene, or the instruction given to the robot. It runs on
RoboTwin 2.0 with the bimanual Aloha-AgileX robot.

## Repository layout

| Path | Contents |
|---|---|
| `eval.py` | one entry point: starts the policy server, runs the selected units, scores the results |
| `setup/install.sh` | installs everything into one conda env, clones RoboTwin and Zero-WAM into `third_party/` |
| `setup/paths.sh` | default locations (`third_party/`), sourced by every run script |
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
| `benchmark/tools/speed_ref.py` | speed reference times of a new policy, from its `base` results |
| `demos/human/` | human demonstrations |
| `demos/captions_qwen.json` | Qwen3-VL-4B caption of every demonstration |
| `captioner/caption_demos.py` | the captioner |
| `policies/zero_wam/` | demonstration encoder, demonstration map, run script |
| `policies/worldscape/` | policy server, run script |
| `policies/vlm_agent/` | agent loop, run script |
| `policies/my_policy/` | template policy (`my_policy.py`), its server and run script |
| `setup/` | patches for RoboTwin and Zero-WAM, OIDN loader for SAPIEN |

## Tasks

Seven RoboTwin 2.0 tasks that Zero-WAM never trains on: `open_microwave`, `place_object_scale`, `move_stapler_pad`,
`stamp_seal`, `place_bread_basket`, `place_empty_cup`, `stack_blocks_three`.

Every task has 50 fixed evaluation seeds (`benchmark/seeds.json`). The scripted RoboTwin expert solves each of them.

## Demonstrations

54 human recordings in `demos/human/`, named `<task prefix>_<variant>.mp4`.

- Task prefixes: `microwave`, `scale`, `stapler`, `seal`, `bread`, `cup`, `blocks`.
- Variants: `original`, `topview`, `third`, `front`, `moving`, `distractor`.
- `place_object_scale` puts a bell, a mouse or a stapler on the scale depending on the seed, so it has one set of
  recordings per object: `scale_*` (bell), `scale_mouse_*`, `scale_stapler_*`.

## Conditions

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

In the README results table, "Random video" is `text_ignore_video` and "Random instruction" is `text_ignore_instr`.

The full table, including captions, distractor pools and speed reference times, is in `benchmark/tools/conditions.py`.
Treat that file as the source of truth.

## Units

One run of a policy is a *unit*: a condition on a task. Unit names can carry a suffix.

| Suffix | Meaning |
|---|---|
| `gen_<cond>` | use Zero-WAM's own generated demonstration instead of our recording |
| `<cond>+<obj>` | `place_object_scale` only: the seeds whose object is `bell`, `mouse` or `stapler` |
| `<cond>~<arm>` | `text_arm_only` only: the seeds whose arm instruction is `left`, `right` or `both` |
| `<cond>@<k>` | k-th repeat of a unit, stored under its own name |

- `python benchmark/tools/bench_env.py --list` prints every unit of the benchmark, one `<unit> <task>` per line.
- `python benchmark/tools/bench_env.py <unit> <task>` prints the settings of one unit as shell exports. The run
  scripts read them with `eval`.

Units a policy cannot run are skipped with a message. For example, `text_ignore_*` needs a demonstration video,
which WorldScape + Caption does not see.

## Scenes

Distractor conditions do not sample objects at run time. They load
`benchmark/scenes/<condition>/<task>/<seed>.json`, which holds the distractor poses. Every policy sees the same
scenes.

No-collision conditions use their own seed list (`benchmark/between_seeds.json`). These are the seeds with at least
one distractor on the path.

`python benchmark/tools/scenes.py verify <unit> <task> [--n 5] [--expert]` builds the first `--n` seeds and checks
that the scenes match their files. `--expert` also runs the scripted expert in every scene.
`python benchmark/tools/scenes.py sample <condition> <task> <out>` samples new distractor layouts.

## Patches

`setup/install.sh` clones both projects into `third_party/` and applies the patches with
`setup/apply_patches.sh <RoboTwin dir> <Zero-WAM dir>`. The pinned commits are RoboTwin
`ad8d425` and Zero-WAM `08e2c4a`. RoboTwin rewrote its history in 2026, and `ad8d425` has the same files as the
commit we evaluated on (`2eeec32`).

**RoboTwin patch** (`setup/robotwin_ad8d425.diff`). Adds scene loading, distractor placement and look-alike
instances. All of it is off unless the benchmark sets the `ZW_*` environment variables. Two success checks differ
from upstream RoboTwin. They follow the environment files Zero-WAM released for these tasks.

- `move_stapler_pad`: the stapler must be on the mat and touch it. The orientation is not checked.
- `stamp_seal`: the seal may be up to 3 cm from the target (upstream: 1 cm).

**Zero-WAM patch** (`setup/zero_wam_08e2c4a.diff`). Adds the benchmark client
(`evaluation/robotwin/eval_policy_client_bench.py`). It loads the scenes, sets the instruction, and saves
per-episode videos, actions, contact traces and repeat counts. Every policy uses this client, so Zero-WAM must be
installed even when only other policies are evaluated.

## Policies

`eval.py --policy <policy>` runs a policy. Underneath, each policy has `policies/<policy>/run.sh <unit> <task>`, which
runs one unit against a running server. Results go to `results/<policy>/<unit>/`. Paths default to `third_party/`
(`setup/paths.sh`), and `ROBOTWIN_ROOT` / `ZERO_WAM_ROOT` override them.

| Policy | Seeds per task | Server | Sees the video |
|---|---|---|---|
| Zero-WAM | 50 | Zero-WAM's own launch script | yes (encoded latents) |
| WorldScape Policy 2.0 + Caption | first 30 (`EPISODES=30`) | `policies/worldscape/server.py` | no, a caption instead |
| VLM agents | first 10 (`EPISODES=10`) | none | yes (frames) |

**Zero-WAM.**

- `eval.py` encodes the demonstrations once with `policies/zero_wam/make_latents.py` (into `latents/`) and passes
  `LATENT_ROOT` to `run.sh`.
- `setup/paths.sh` sets `ZW_ATTN_MODE=torch`, since `setup/install.sh` does not install flash attention.
- Guidance: video -1, action 1, demonstration 5 (the official settings). `run.sh` sets them. Instruction conditions
  switch the video guidance to 1 so that the robot instruction reaches the model.

**WorldScape Policy 2.0 + Caption.**

- Its instruction is a caption that Qwen3-VL-4B wrote from the unit's demonstration (`demos/captions_qwen.json`),
  followed by the condition's instruction, if any.
- To caption new videos, run `python captioner/caption_demos.py`.

**VLM agents.**

- The agent sees the demonstration, its caption, the instruction and the robot's camera image. It answers with
  end-effector targets, and the robot executes them.
- One answer is one call. The budget is 15 calls (20 for `open_microwave` and `stack_blocks_three`), doubled for
  0.5x speed.
- To plug in a model, implement `query_model(system_prompt, prompt, image_paths)` in
  `policies/vlm_agent/vlm_agent.py`. It returns the model's raw text answer. Each call is independent, so keep no
  conversation state. `image_paths` holds, in order: the demonstration frames, the head images of the last `--mem`
  steps, the current head image, and the two wrist images side by side.
- `AGENT` must be `astra` or `opus`. It selects the speed reference times (`conditions.SPEED_REF`) and the default
  results directory (`results/$AGENT`). To evaluate another model, add its entry to `SPEED_REF` and `VLM_AGENTS` in
  `conditions.py` and to the `AGENT` check in `run.sh`.
- Optional variables: `RESULTS` (output directory), `EPISODES` (first N seeds, default 10), `SEEDS` (comma-separated
  subset of the unit's seeds).

**Adding a new policy.** Write a class with `reset(instruction, demo)` and `predict(obs_list)` (template:
`policies/my_policy/my_policy.py`) and run `python eval.py --policy file.py:ClassName`. `eval.py` serves the class
with `policies/my_policy/server.py`, which speaks the client's websocket protocol (reset, predict, commit; see its
docstring), and runs units with `policies/my_policy/run.sh` (`ZW_BACKEND=wsp`). Before the speed units it measures
the policy's reference times with `benchmark/tools/speed_ref.py` on its `base` results and passes them as
`SPEED_REF_JSON` to `run.sh` and as `--speed_ref` to `score.py`.

## Results layout

| Policy | Per episode |
|---|---|
| Zero-WAM, WorldScape | `<unit>/stseed-<seed>/visualization/<task>/*.mp4`, `actions/<task>/<ep>_<success>.npz`, `contact_trace_<task>/<ep>_<success>.json`, `repeat_count_<task>.jsonl` |
| VLM agents | `<unit>/<task>/seed<seed>/episode.json`, `rollout_ok.mp4` or `rollout_fail.mp4`, the images of every call |

The action files hold every action with the seed and the `ZW_*` settings, so an episode can be replayed exactly,
for example to render it at a higher resolution.

## Scoring

```bash
python benchmark/tools/score.py results/<policy> [--per_task] [--policy <name>]
```

A condition's score is the mean over tasks of the per-task success rates. Units of the same condition and task are
pooled. `--policy` selects the speed reference times.

| Condition | An episode counts when |
|---|---|
| default | the task succeeds |
| Repeat | the task is completed exactly twice. A second completion counts only after the object is back within 3 cm of its start. |
| No collision | the task succeeds, no robot link touches a distractor, and no distractor moves more than 1 cm |
| Arm | the task succeeds and the arms used equal the instructed arms. Zero-WAM and WorldScape: the arms whose fingers touched the task object. VLM agents: the arms whose commanded gripper closed. |
| 2x / 0.5x speed | the task succeeds and the rollout time is at most 0.75 T_ref (2x) or at least 1.5 T_ref (0.5x) |

Rollout time is physics time (250 steps per second). T_ref is the policy's mean rollout time on successful `base`
episodes. The values we measured are in `conditions.SPEED_REF`. Measure T_ref the same way before evaluating a new
policy.

The reference results are in the README. Episodes per task behind them: Zero-WAM 50, WorldScape 30, VLM agents 10.
