# DemoShift-Bench

> **Using a coding agent?** Point it to [AGENTS.md](AGENTS.md). It holds the technical details: the condition table,
> unit names, scene files, scoring rules, output formats and the repository layout.

## 1. Install


```bash
# RoboTwin 2.0 (environment: robotwin)
git clone https://github.com/RoboTwin-Platform/RoboTwin.git
cd RoboTwin && git checkout 2eeec32
conda create -n robotwin python=3.10 -y && conda activate robotwin
bash script/_install.sh
bash script/_download_assets.sh
cd ..

# Zero-WAM (environment: zerowam). Needed for every policy: the benchmark client lives in it.
git clone https://github.com/robbyant-research/Zero-WAM.git
cd Zero-WAM && git checkout 08e2c4a
conda create -n zerowam python=3.10 -y && conda activate zerowam
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt --no-build-isolation
pip install "huggingface_hub[cli]"
hf download robbyant-research/zero-wam-posttrain-robotwin --local-dir checkpoints/zero-wam-posttrain-robotwin
cd ..

# Apply the benchmark patches (run from this repository)
bash setup/apply_patches.sh <RoboTwin dir> <Zero-WAM dir>
export ROBOTWIN_ROOT=<RoboTwin dir> ZERO_WAM_ROOT=<Zero-WAM dir>

# Check the installation (in the robotwin environment)
conda activate robotwin
python benchmark/tools/scenes.py verify base place_empty_cup --expert
python benchmark/tools/scenes.py verify distractor_seen_3 stamp_seal
```

If a step fails, see the [RoboTwin install guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html)
(Vulkan and system packages) and Zero-WAM's `INSTALL.md`.

## 2. Run a policy

One run is a *unit*: a condition on a task. Start the policy server in terminal 1, then run units in terminal 2
(in the `robotwin` environment). Results go to `results/<policy>/<unit>/`.

```bash
# one unit
bash policies/<policy>/run.sh distractor_seen_3 place_empty_cup

# the whole benchmark
python benchmark/tools/bench_env.py --list | while read unit task; do
  bash policies/<policy>/run.sh "$unit" "$task"
done
```

**Zero-WAM** (50 seeds per task)

```bash
# once, in the zerowam environment: encode the demonstrations
python policies/zero_wam/make_latents.py --zero_wam $ZERO_WAM_ROOT --model <checkpoint dir> --out latents

# terminal 1: start the server with Zero-WAM's own launch script
# terminal 2:
LATENT_ROOT=latents bash policies/zero_wam/run.sh <unit> <task>
```

**WorldScape Policy 2.0 + Caption** (first 30 seeds per task)

```bash
# terminal 1 (WorldScape environment)
python policies/worldscape/server.py --wsp_root <WorldScape-Policy dir> --zero_wam $ZERO_WAM_ROOT --ckpt <checkpoint dir>
# terminal 2
bash policies/worldscape/run.sh <unit> <task>
```

**VLM agents** (first 10 seeds per task, no server)

Connect `query_model()` in `policies/vlm_agent/vlm_agent.py` to your model, then:

```bash
AGENT=astra bash policies/vlm_agent/run.sh <unit> <task>
AGENT=opus  bash policies/vlm_agent/run.sh <unit> <task>
```

## 3. Score

```bash
python benchmark/tools/score.py results/zero_wam --per_task
python benchmark/tools/score.py results/astra --policy astra
```

This prints one score per condition and per axis.

## Reference results

Success in %, mean over the seven tasks.

| Condition | Zero-WAM | WorldScape + Caption | GPT-6 Astra | Claude Opus 5.5 |
|---|---|---|---|---|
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
