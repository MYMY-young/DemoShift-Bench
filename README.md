<h1 align="center">DemoShift-Bench:<br>Are In-Context Learning Robot Policies Ready Beyond Curated Demonstrations?</h1>

<p align="center">
  <strong>
    <a href="https://mymy-young.github.io/">Minyoung Lee</a><sup>1,*</sup> &nbsp;
    <a href="https://zhanpeng1202.github.io/">Zhanpeng Luo</a><sup>2</sup> &nbsp;
    <a href="https://jaehyeon-son.github.io/">Jaehyeon Son</a><sup>3</sup> &nbsp;
    <a href="https://www.linkedin.com/in/crimson-stambaugh/">Crimson Stambaugh</a><sup>4</sup> &nbsp;
    <a href="https://homes.cs.washington.edu/~zchuning/">Chuning Zhu</a><sup>4</sup> &nbsp;
    <a href="https://hq-fang.github.io/">Haoquan Fang</a><sup>5</sup> &nbsp;
    <a href="https://ranjaykrishna.com/index.html">Ranjay Krishna</a><sup>4</sup> &nbsp;
    <a href="https://faculty.cc.gatech.edu/~zk15/">Zsolt Kira</a><sup>3</sup> &nbsp;
    <a href="https://junsukchoe.github.io/">Junsuk Choe</a><sup>1,&dagger;</sup> &nbsp;
    <a href="https://j-min.io/">Jaemin Cho</a><sup>2,&dagger;</sup>
  </strong>
  <br>
  <sup>1</sup>Sogang University &nbsp;&middot;&nbsp; <sup>2</sup>Johns Hopkins University &nbsp;&middot;&nbsp;
  <sup>3</sup>Georgia Institute of Technology &nbsp;&middot;&nbsp; <sup>4</sup>University of Washington &nbsp;&middot;&nbsp;
  <sup>5</sup>NVIDIA
  <br>
  <sup>*</sup>Work done during a research visit at Johns Hopkins University &nbsp;&nbsp; <sup>&dagger;</sup>Corresponding authors
</p>

<p align="center">
  <a href="https://demoshift.github.io/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project page"></a>
  <!-- After the arXiv release, uncomment the badge below and replace XXXX.XXXXX with the arXiv ID. -->
  <!-- <a href="https://arxiv.org/abs/XXXX.XXXXX"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b" alt="Paper"></a> -->
</p>

DemoShift-Bench evaluates robot policies that learn a task from a single human demonstration video. It runs on
seven unseen RoboTwin 2.0 tasks with 50 fixed seeds per task. Each condition changes one factor relative to the
reference: the camera that films the demonstration, the robot's scene, or an extra sentence in the robot
instruction.

1. [Environment](#environment)
2. [Running the Benchmark](#running-the-benchmark)
3. [Evaluating Your Own Policy](#evaluating-your-own-policy)
4. [Scoring](#scoring)
5. [Reference Results](#reference-results)
6. [Citation](#citation)

[AGENTS.md](AGENTS.md) documents the details: the condition table, unit names, scene files, scoring rules and output
formats.

## Environment

The benchmark needs Zero-WAM and a separate RoboTwin 2.0 environment. Zero-WAM is required even if you evaluate only
other policies, because the benchmark client runs inside the Zero-WAM code. Install Zero-WAM by following its
repository, and RoboTwin 2.0 by following the official installation guide:

https://robotwin-platform.github.io/doc/usage/robotwin-install.html

See [INSTALL.md](INSTALL.md) for the exact tested environment (Python 3.10, PyTorch 2.9.0, CUDA 12.6), the tested
RoboTwin and Zero-WAM revisions, **the benchmark patches**, and how to check the installation. Run all commands below
from the repository root.

```bash
export ROBOTWIN_ROOT=/path/to/RoboTwin
export ZERO_WAM_ROOT=/path/to/Zero-WAM
```

## Running the Benchmark

One run is a *unit*: a condition on a task, for example `distractor_seen_3 place_empty_cup`. Each policy has a
script `policies/<policy>/run.sh <unit> <task>` that runs every seed of the unit and saves the results to
`results/<policy>/<unit>/`.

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

Copy `policies/my_policy/server.py` and fill in the three methods of `MyPolicy`. `reset` receives the
demonstration video and the instruction at the start of an episode. `predict` receives the latest camera images
and joint state, and returns a chunk of actions. `commit` is called after each chunk. The docstring of `server.py`
describes the observation and action formats.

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

The two speed conditions tell the robot how long the task normally takes, for example "This task normally takes
about 20 seconds ... finish in about 10 seconds", and the scorer checks the rollout time against it. This reference
time differs between policies, so measure it from your policy's successful `base` episodes before running the speed
units:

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

## Citation

<!-- After the arXiv release, add eprint = {XXXX.XXXXX}, archivePrefix = {arXiv}, primaryClass = {cs.RO} and the arXiv url. -->

```bibtex
@misc{lee2026demoshift,
  title = {DemoShift-Bench: Are In-Context Learning Robot Policies Ready Beyond Curated Demonstrations?},
  author = {Lee, Minyoung and Luo, Zhanpeng and Son, Jaehyeon and Stambaugh, Crimson and Zhu, Chuning and Fang, Haoquan and Krishna, Ranjay and Kira, Zsolt and Choe, Junsuk and Cho, Jaemin},
  year = {2026},
  url = {https://demoshift.github.io/}
}
```

## License

This repository is released under [CC BY 4.0](LICENSE): the human demonstrations (recorded by the authors), seeds,
scene files, captions and code.

The patches in `setup/` modify RoboTwin 2.0 (MIT) and Zero-WAM (Apache-2.0). The upstream code they contain keeps
those licenses. WorldScape Policy (Apache-2.0) is not redistributed here.
