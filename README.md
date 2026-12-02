# DemoShift-Bench

DemoShift-Bench evaluates robot policies that learn a task from a single human demonstration video. It runs on
seven unseen RoboTwin 2.0 tasks with 50 fixed seeds per task. Each condition changes one factor relative to the
reference: the camera that films the demonstration, the robot's scene, or an extra sentence in the robot
instruction.

1. [Environment](#environment)
2. [Running the Benchmark](#running-the-benchmark)
3. [Evaluating Your Own Policy](#evaluating-your-own-policy)
4. [Scoring](#scoring)
5. [Reference Results](#reference-results)

[AGENTS.md](AGENTS.md) documents the details: the condition table, unit names, scene files, scoring rules and output
formats.

## Environment

### Zero-WAM Environment

The tested environment uses Python 3.10, PyTorch 2.9.0, and CUDA 12.6. The Zero-WAM server needs about 45 GB of
GPU memory. Zero-WAM is required even if you evaluate only other policies, because the benchmark client is a patch
on top of it.

```bash
git clone https://github.com/robbyant-research/Zero-WAM.git
cd Zero-WAM && git checkout 08e2c4a
conda create -n zerowam python=3.10 -y && conda activate zerowam
python -m pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt --no-build-isolation
python -m pip install "huggingface_hub[cli]"
hf download robbyant-research/zero-wam-posttrain-robotwin \
  --local-dir checkpoints/zero-wam-posttrain-robotwin
```

### RoboTwin Environment

Evaluation requires a separate RoboTwin 2.0 environment. The server and the client may use different Python
environments, but they must run on the same machine so the client can connect to the local inference port.

```bash
git clone https://github.com/RoboTwin-Platform/RoboTwin.git
cd RoboTwin && git checkout ad8d425
conda create -n robotwin python=3.10 -y && conda activate robotwin
bash script/_install.sh
bash script/_download_assets.sh
```

If the installation fails, follow the official installation guide:

https://robotwin-platform.github.io/doc/usage/robotwin-install.html

### Benchmark Patches

The patches in `setup/` are made against the two commits above. Apply them from this repository and set the two
paths used by every script:

```bash
bash setup/apply_patches.sh /path/to/RoboTwin /path/to/Zero-WAM
export ROBOTWIN_ROOT=/path/to/RoboTwin
export ZERO_WAM_ROOT=/path/to/Zero-WAM
```

Check the installation in the `robotwin` environment. Each command builds a few scenes and takes a few minutes.

```bash
python benchmark/tools/scenes.py verify base place_empty_cup --expert
python benchmark/tools/scenes.py verify distractor_seen_3 stamp_seal
```

The first command runs the scripted expert in the reference scenes. The second checks that the distractor scenes
match their saved files. If the Zero-WAM server fails on flash attention, start it with `ZW_ATTN_MODE=torch`.

## Running the Benchmark

One run is a *unit*: a condition on a task, for example `distractor_seen_3 place_empty_cup`. Each policy has a
script `policies/<policy>/run.sh <unit> <task>` that runs every seed of the unit and saves the results to
`results/<policy>/<unit>/`. List all 169 units with:

```bash
python benchmark/tools/bench_env.py --list
```

To resume a unit after a crash, set `START_SEED` to the first unfinished seed.

### Zero-WAM

Encode the demonstrations once in the `zerowam` environment:

```bash
python policies/zero_wam/make_latents.py \
  --zero_wam $ZERO_WAM_ROOT \
  --model $ZERO_WAM_ROOT/checkpoints/zero-wam-posttrain-robotwin \
  --out latents
```

Start Zero-WAM's inference server on one GPU:

```bash
cd $ZERO_WAM_ROOT
MODEL_PATH=$ZERO_WAM_ROOT/checkpoints/zero-wam-posttrain-robotwin \
CUDA_VISIBLE_DEVICES=0 \
bash evaluation/robotwin/launch_server.sh
```

In another terminal, run one unit, or the whole benchmark:

```bash
LATENT_ROOT=latents bash policies/zero_wam/run.sh base place_empty_cup

python benchmark/tools/bench_env.py --list | while read unit task; do
  LATENT_ROOT=latents bash policies/zero_wam/run.sh "$unit" "$task"
done
```

Zero-WAM runs all 50 seeds per task, 6,200 episodes in total. An episode takes about 3 minutes on
`place_empty_cup` and up to about 13 minutes on `open_microwave`. To use several GPUs, start one server per GPU
with its own `PORT` and `MASTER_PORT`, split the unit list across them, and pass the same `PORT` to `run.sh`.

### WorldScape Policy 2.0 + Caption

This policy does not see the demonstration video. Its instruction is the caption that Qwen3-VL-4B wrote from the
video (`demos/captions_qwen.json`). Install WorldScape Policy from its own repository, then start its server in
the WorldScape environment:

```bash
python policies/worldscape/server.py \
  --wsp_root /path/to/WorldScape-Policy \
  --zero_wam $ZERO_WAM_ROOT \
  --ckpt /path/to/checkpoint
```

In another terminal, run one unit in the `robotwin` environment:

```bash
bash policies/worldscape/run.sh base place_empty_cup
```

`run.sh` evaluates the first 30 seeds per task. The two `text_ignore_*` units need the video and are skipped.

### VLM Agents

The agents (GPT-6 Astra and Claude Opus 5.5 in the paper) need no server. Connect
`query_model(system_prompt, prompt, image_paths)` in `policies/vlm_agent/vlm_agent.py` to your model API. It
returns the model's raw text answer, and its docstring lists the order of the images. Then:

```bash
AGENT=astra bash policies/vlm_agent/run.sh base place_empty_cup
AGENT=opus  bash policies/vlm_agent/run.sh base place_empty_cup
```

`run.sh` evaluates the first 10 seeds per task. `AGENT` selects the speed reference times of that model and the
output directory `results/<AGENT>`.

## Evaluating Your Own Policy

Your policy runs as a websocket server, and the benchmark client sends it observations and executes the actions
it returns. `policies/my_policy/` is a working template.

### 1. Write the server

Copy `policies/my_policy/server.py` and replace the `MyPolicy` class. The client sends three messages:

| Message | When | Reply |
| --- | --- | --- |
| `reset(instruction, demo)` | start of each episode | `{"ok": True}` |
| `predict(obs)` | when the previous chunk is used up | `{"actions": [n, D], "observation_interval": k}` |
| `commit(finished)` | after each chunk | `{"ok": True}` |

`demo` is the path of the unit's demonstration video. `instruction` is the demonstration's caption, followed by the
unit's extra sentence if it has one, for example `"Use a hand to place the empty cup on the coaster. Use the left
arm."`. `obs` is the list of observations sampled during the last chunk. Each holds the three camera images
(`head_camera`, `left_camera`, `right_camera`) and the 14-D joint state.

The client executes the `n` actions in order and samples an observation every `k` actions. By default, an action is
a 14-D joint target: 6 joints and a gripper value per arm, where the gripper goes from 0 (closed) to 1 (open). With
`ACTION=ee`, an action is a 16-D end-effector target: xyz, quaternion and gripper per arm.

As written, the template returns the current joint state, so the robot holds still. Use it first to check the
connection.

### 2. Run one unit

Start your server:

```bash
python policies/my_policy/server.py --zero_wam $ZERO_WAM_ROOT --port 29800
```

In another terminal, run two episodes of one unit in the `robotwin` environment:

```bash
NAME=my_vla EPISODES=2 bash policies/my_policy/run.sh base place_empty_cup
```

Each episode saves a video in `results/my_vla/base/stseed-*/visualization/`. Check the videos before a full run.

### 3. Measure the speed reference

The two speed conditions tell the robot how long the task normally takes for that policy. After running all
`base` units, compute your policy's reference times:

```bash
python benchmark/tools/speed_ref.py results/my_vla > speed_ref_my_vla.json
```

### 4. Run the full benchmark

```bash
export NAME=my_vla SPEED_REF_JSON=$PWD/speed_ref_my_vla.json
python benchmark/tools/bench_env.py --list | while read unit task; do
  bash policies/my_policy/run.sh "$unit" "$task"
done
```

Set `VIDEO=0` for a policy that takes only text. `EPISODES=N` runs the first N seeds per task.

## Scoring

```bash
python benchmark/tools/score.py results/zero_wam --per_task
python benchmark/tools/score.py results/worldscape --policy worldscape
python benchmark/tools/score.py results/astra --policy astra
python benchmark/tools/score.py results/my_vla --speed_ref speed_ref_my_vla.json
```

The scorer prints the success rate of each condition, averaged over the seven tasks, and of each axis. `--policy`
selects the speed reference times of a reference policy, and `--speed_ref` passes your own. With 10 to 50 seeds per
task, expect a few points of variation between runs.

## Reference Results

Success rate (%) averaged over the seven tasks. Seeds per task: Zero-WAM 50, WorldScape + Caption 30, VLM agents
10.

| Condition | Zero-WAM | WorldScape + Caption | GPT-6 Astra | Claude Opus 5.5 |
| --- | ---: | ---: | ---: | ---: |
| Human demo (reference) | 39.9 | 36.2 | 67.1 | 68.6 |
| Top-View | 44.0 | 38.1 | 77.1 | 74.3 |
| Close 3rd-Person | 35.7 | 30.5 | 72.9 | 62.9 |
| Distant 3rd-Person | 36.6 | 43.8 | 68.6 | 75.7 |
| Handheld Moving | 34.3 | 38.1 | 62.9 | 67.1 |
| 2x Speed Instruction | 4.9 | 17.1 | 44.3 | 34.3 |
| 0.5x Speed Instruction | 10.9 | 8.1 | 20.0 | 18.6 |
| Distractors in the Demo | 36.0 | 35.2 | 61.4 | 70.0 |
| Object ambiguity (seen) | 30.9 | 28.1 | 64.3 | 70.0 |
| Object ambiguity (unseen) | 32.6 | 30.0 | 60.0 | 62.9 |
| Instance ambiguity | 19.4 | 10.0 | 52.9 | 70.0 |
| Repeat | 2.9 | 0.0 | 28.6 | 42.9 |
| No Collision | 10.0 | 1.0 | 8.6 | 12.9 |
| Arm | 32.3 | 29.5 | 70.0 | 64.3 |
| Random video | 23.1 | -- | 65.7 | 62.9 |
| Random instruction | 41.7 | -- | 70.0 | 64.3 |

## License

This repository is released under [CC BY 4.0](LICENSE): the human demonstrations (recorded by the authors), seeds,
scene files, captions and code.

The patches in `setup/` modify RoboTwin 2.0 (MIT) and Zero-WAM (Apache-2.0). The upstream code they contain keeps
those licenses. WorldScape Policy (Apache-2.0) is not redistributed here.
