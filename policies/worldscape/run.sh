#!/bin/bash
# Evaluate WorldScape + Caption on one benchmark unit. Run in the RoboTwin environment while server.py is up.
#
#   bash policies/worldscape/run.sh <unit> <task>
#
# The policy sees no video. Its instruction is the caption Qwen3-VL wrote from the unit's demonstration
# (demos/captions_qwen.json) followed by the unit's robot instruction, if any.
#
# Required: ROBOTWIN_ROOT, ZERO_WAM_ROOT (patched checkouts; the benchmark client lives in Zero-WAM)
# Optional: PORT (default 29700), RESULTS (default results/worldscape), EPISODES (default 30: first 30 seeds per task),
#           START_SEED (skip the seeds below it, to resume a unit)
set -e
unit=$1 task=$2
here=$(cd "$(dirname "$0")" && pwd)
: "${ROBOTWIN_ROOT:?set ROBOTWIN_ROOT}" "${ZERO_WAM_ROOT:?set ZERO_WAM_ROOT}"
RESULTS=$(realpath -m "${RESULTS:-results/worldscape}")

export POLICY=worldscape EPISODES=${EPISODES:-30}
eval "$(python "$here/../../benchmark/tools/bench_env.py" "$unit" "$task")"
[ -n "$ZW_SEED_LIST" ] || { echo "$unit $task has no seeds"; exit 1; }
[ -n "$DEMO_CAPTION_QWEN" ] || { echo "$unit has no captioned demonstration"; exit 1; }
case "$unit" in text_ignore_*) echo "$unit needs the demonstration video, which this policy does not see"; exit 1;; esac

export ROBOTWIN_ROOT PYTHONPATH="$ZERO_WAM_ROOT:$ROBOTWIN_ROOT:$PYTHONPATH"
export ZW_BACKEND=wsp ZW_WSP_ACTION=ee WSP_DEMO="" ZW_ROBOT_PROMPT=""
export WSP_INSTRUCTION="$DEMO_CAPTION_QWEN${ZW_ROBOT_TEXT:+ $ZW_ROBOT_TEXT}"
mkdir -p "$RESULTS/logs"
cd "$ROBOTWIN_ROOT"
# the demonstration map and latent root are unused with this backend
PYTHONWARNINGS=ignore::UserWarning python -u -m evaluation.robotwin.eval_policy_client_bench \
  --config "$ROBOTWIN_ROOT/policy/ACT/deploy_policy.yml" --port "${PORT:-29700}" --save_root "$RESULTS/$unit" \
  --icl_human_video_map "$here/../zero_wam/icl_map.py" --icl_latent_root "$RESULTS" --icl_seed 0 \
  --start_seed "${START_SEED:-0}" --test_num 1000 \
  --overrides --task_name "$task" --task_config demo_clean --train_config_name 0 --model_name 0 --ckpt_setting 0 \
  --seed 0 --policy_name ACT 2>&1 | tee "$RESULTS/logs/${unit}_$task.log"
