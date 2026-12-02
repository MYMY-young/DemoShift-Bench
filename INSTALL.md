# Installation

## Zero-WAM Environment

The tested environment uses Python 3.10, PyTorch 2.9.0, and CUDA 12.6. The Zero-WAM server needs about 45 GB of
GPU memory. Zero-WAM is required even if you evaluate only other policies, because the benchmark client runs inside
the Zero-WAM code.

```bash
git clone https://github.com/robbyant-research/Zero-WAM.git
cd Zero-WAM
git checkout 08e2c4a
conda create -n zerowam python=3.10 -y && conda activate zerowam
python -m pip install --upgrade pip setuptools wheel
python -m pip install \
  torch==2.9.0 \
  torchvision==0.24.0 \
  torchaudio==2.9.0 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt --no-build-isolation
python -m pip install "huggingface_hub[cli]"
hf download robbyant-research/zero-wam-posttrain-robotwin \
  --local-dir checkpoints/zero-wam-posttrain-robotwin
```

## RoboTwin Environment

Evaluation requires a separate RoboTwin 2.0 environment. The server and the client may use different Python
environments, but they must run on the same machine so the client can connect to the local inference port.

```bash
git clone https://github.com/RoboTwin-Platform/RoboTwin.git
cd RoboTwin
git checkout ad8d425
conda create -n robotwin python=3.10 -y && conda activate robotwin
bash script/_install.sh
bash script/_download_assets.sh
```

If the installation fails, follow the official installation guide:

https://robotwin-platform.github.io/doc/usage/robotwin-install.html

RoboTwin rewrote its history in 2026. `ad8d425` has the same files as the commit Zero-WAM tested (`2eeec32`), which
upstream no longer has.

## Benchmark Patches

The benchmark changes both checkouts. The patches in `setup/` are made against the two commits above.

- **RoboTwin** (`setup/robotwin_ad8d425.diff`): scene loading, distractor placement and look-alike instances. These
  stay off unless the benchmark scripts set them. The patch also includes Zero-WAM's two success-condition updates,
  so the copy step in Zero-WAM's `INSTALL.md` is not needed.
  - `move_stapler_pad`: the stapler must be on the pad and touch it. The orientation is not checked.
  - `stamp_seal`: the seal may be up to 3 cm from the target (upstream: 1 cm).
- **Zero-WAM** (`setup/zero_wam_08e2c4a.diff`): the benchmark client `evaluation/robotwin/eval_policy_client_bench.py`.
  It loads the scenes, sets the instruction, and saves per-episode videos, actions and contact traces.

Apply both patches from this repository, then set the two paths used by every script:

```bash
bash setup/apply_patches.sh /path/to/RoboTwin /path/to/Zero-WAM
export ROBOTWIN_ROOT=/path/to/RoboTwin
export ZERO_WAM_ROOT=/path/to/Zero-WAM
```

The script stops if a checkout is not at the expected commit.

## Checking the Installation

Run these in the `robotwin` environment. Each command builds a few scenes and takes a few minutes.

```bash
python benchmark/tools/scenes.py verify base place_empty_cup --expert
python benchmark/tools/scenes.py verify distractor_seen_3 stamp_seal
```

The first command runs the scripted expert in the reference scenes. The second checks that the distractor scenes
match their saved files. If the Zero-WAM server fails on flash attention, start it with `ZW_ATTN_MODE=torch`.

See `README.md` for the evaluation commands.
