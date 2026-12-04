#!/bin/bash
# Install everything the benchmark needs into the active conda env (Python 3.10).
#
#   conda create -n demoshift python=3.10 -y && conda activate demoshift
#   bash setup/install.sh
#
# RoboTwin 2.0 and Zero-WAM are cloned into third_party/ at the tested commits and patched. One env runs both the
# simulator and the Zero-WAM server. Needs an NVIDIA driver for CUDA 12.8 (570 or newer).
# Set SKIP_ASSETS=1 or SKIP_CHECKPOINT=1 to skip the large downloads.
set -e
repo=$(cd "$(dirname "$0")/.." && pwd); tp=$repo/third_party; mkdir -p "$tp"
log() { echo -e "\n[install] $*"; }
[ -n "$CONDA_PREFIX" ] || { echo "activate a conda env first"; exit 1; }
python -c 'import sys; assert sys.version_info[:2] == (3, 10), "use Python 3.10"'
for c in git curl unzip nvidia-smi; do command -v $c >/dev/null || { echo "missing '$c' (e.g. apt-get install $c)"; exit 1; }; done

# GPU compute capability, used for the CuRobo build and the denoiser choice
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
log "GPU compute capability $cap"

log "cloning RoboTwin (ad8d425) and Zero-WAM (08e2c4a)"
[ -d "$tp/RoboTwin" ] || { git clone -q https://github.com/RoboTwin-Platform/RoboTwin.git "$tp/RoboTwin"; git -C "$tp/RoboTwin" checkout -q ad8d425; }
[ -d "$tp/Zero-WAM" ] || { git clone -q https://github.com/robbyant-research/Zero-WAM.git "$tp/Zero-WAM"; git -C "$tp/Zero-WAM" checkout -q 08e2c4a; }
if [ ! -f "$tp/.patched" ]; then bash "$repo/setup/apply_patches.sh" "$tp/RoboTwin" "$tp/Zero-WAM" && touch "$tp/.patched"; fi

log "python packages"
pip install -q --upgrade pip wheel "setuptools<81"          # SAPIEN 3.0.0b1 still imports pkg_resources
pip install -q torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128
# Zero-WAM: lerobot is only for post-training and pins torch<2.8; flash_attn is optional (ZW_ATTN_MODE=torch)
grep -vE "^torch|^flash_attn|^lerobot" "$tp/Zero-WAM/requirements.txt" > "$tp/req_zero_wam.txt"
pip install -q -r "$tp/req_zero_wam.txt"
# RoboTwin: keep the torch and huggingface_hub versions Zero-WAM needs
grep -vE "^torch==|^torchvision|^huggingface_hub" "$tp/RoboTwin/script/requirements.txt" > "$tp/req_robotwin.txt"
pip install -q -r "$tp/req_robotwin.txt"
pip install -q "setuptools<81"
CUDA_VISIBLE_DEVICES="" CUDA_HOME=/nonexistent FORCE_CUDA=0 MAX_JOBS=16 pip install -q --no-build-isolation \
  "git+https://github.com/facebookresearch/pytorch3d.git@V0.7.8"

log "SAPIEN and mplib fixes from RoboTwin's installer"
sp=$(python -c "import sapien, os; print(os.path.dirname(sapien.__file__))" 2>/dev/null)
sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "$sp/wrapper/urdf_loader.py"
mp=$(python -c "import mplib, os; print(os.path.dirname(mplib.__file__))")
sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' "$mp/planner.py"

log "CuRobo v0.7.7 for compute capability $cap"
conda install -y -q --override-channels -c conda-forge cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-version=12.8
[ -d "$tp/RoboTwin/envs/curobo" ] || git clone -q https://github.com/NVlabs/curobo.git "$tp/RoboTwin/envs/curobo"
git -C "$tp/RoboTwin/envs/curobo" checkout -q v0.7.7                 # newer CuRobo changed its module layout
# conda's CUDA keeps headers and libraries under targets/, which the C++ part of the build does not search by default
cuda_t=$CONDA_PREFIX/targets/x86_64-linux
( cd "$tp/RoboTwin/envs/curobo" && CUDA_HOME=$CONDA_PREFIX CPATH="$cuda_t/include:$CPATH" LIBRARY_PATH="$cuda_t/lib:$LIBRARY_PATH" \
    TORCH_CUDA_ARCH_LIST="$cap" MAX_JOBS=16 pip install -q -e . --no-build-isolation )
pip install -q "warp-lang==1.7.2"                                    # newer warp breaks CuRobo 0.7.7

if [ "${cap%%.*}" -ge 12 ]; then
  # Blackwell: SAPIEN's bundled denoiser (OIDN 2.0.1) does not support the GPU, so renders stay noisy.
  # Load OIDN 2.3.3 instead (setup/paths.sh sets SAPIEN_OIDN_DIR when this folder exists).
  log "Blackwell GPU: installing OIDN 2.3.3 for SAPIEN"
  if [ ! -d "$tp/oidn" ]; then
    curl -sL https://github.com/RenderKit/oidn/releases/download/v2.3.3/oidn-2.3.3.x86_64.linux.tar.gz | tar xz -C "$tp"
    mv "$tp/oidn-2.3.3.x86_64.linux" "$tp/oidn"
  fi
  cp "$sp/_oidn_tricks.py" "$tp/sapien_oidn_tricks.py.orig" 2>/dev/null || true
  cp "$repo/setup/sapien_oidn_tricks.py" "$sp/_oidn_tricks.py"
fi

if [ -z "$SKIP_ASSETS" ]; then
  log "RoboTwin assets"
  ( cd "$tp/RoboTwin" && bash script/_download_assets.sh )
fi
if [ -z "$SKIP_CHECKPOINT" ]; then
  log "Zero-WAM checkpoint"
  hf download robbyant-research/zero-wam-posttrain-robotwin --local-dir "$tp/Zero-WAM/checkpoints/zero-wam-posttrain-robotwin"
fi

python -c "import torch, sapien, mplib, curobo, pytorch3d, diffusers; print('[install] ok: torch', torch.__version__, 'sapien', sapien.__version__)"
