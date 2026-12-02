#!/bin/bash
# Evaluate your own policy on one benchmark unit. Run in the RoboTwin environment while your server is up.
#
#   bash policies/my_policy/run.sh <unit> <task>
#
# Required: ROBOTWIN_ROOT, ZERO_WAM_ROOT (patched checkouts; the benchmark client lives in Zero-WAM)
# Optional: NAME (results/<NAME>, default my_policy), PORT (default 29800), ACTION (qpos or ee, default qpos),
#           VIDEO (1 = send the demonstration video, default 1; 0 = text only),
#           EPISODES (first N seeds per task), START_SEED (skip the seeds below it, to resume a unit),
#           SPEED_REF_JSON (your reference times, needed for the speed units; see benchmark/tools/speed_ref.py)
#
# The policy receives the demonstration video and an instruction: the demonstration's caption followed by the
# unit's robot instruction, if any (for example "Use the left arm.").
set -e
unit=$1 task=$2
here=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$here/../.." && pwd)
: "${ROBOTWIN_ROOT:?set ROBOTWIN_ROOT}" "${ZERO_WAM_ROOT:?set ZERO_WAM_ROOT}"
NAME=${NAME:-my_policy}
RESULTS=$(realpath -m "${RESULTS:-results/$NAME}")
case "$unit" in text_speed_*) [ -n "$SPEED_REF_JSON" ] || { echo "speed units need SPEED_REF_JSON"; exit 1; };; esac

export POLICY=$NAME
eval "$(python "$repo/benchmark/tools/bench_env.py" "$unit" "$task")"
[ -n "$ZW_SEED_LIST" ] || { echo "$unit $task has no seeds"; exit 1; }
[ -n "$DEMO_VIDEO" ] || { echo "$unit uses a generated demonstration, which this script does not send"; exit 1; }

export ROBOTWIN_ROOT PYTHONPATH="$ZERO_WAM_ROOT:$ROBOTWIN_ROOT:$PYTHONPATH"
export ZW_BACKEND=wsp ZW_WSP_ACTION=${ACTION:-qpos} ZW_ROBOT_PROMPT=""
if [ "${VIDEO:-1}" = 1 ]; then export WSP_DEMO="$repo/demos/human/$DEMO_VIDEO"; else export WSP_DEMO=""; fi
cap=${DEMO_CAPTION%.}; export WSP_INSTRUCTION="$cap.${ZW_ROBOT_TEXT:+ $ZW_ROBOT_TEXT}"
mkdir -p "$RESULTS/logs"
cd "$ROBOTWIN_ROOT"
# the demonstration map and latent root are unused with this backend
PYTHONWARNINGS=ignore::UserWarning python -u -m evaluation.robotwin.eval_policy_client_bench \
  --config "$ROBOTWIN_ROOT/policy/ACT/deploy_policy.yml" --port "${PORT:-29800}" --save_root "$RESULTS/$unit" \
  --icl_human_video_map "$here/../zero_wam/icl_map.py" --icl_latent_root "$RESULTS" --icl_seed 0 \
  --start_seed "${START_SEED:-0}" --test_num 1000 \
  --overrides --task_name "$task" --task_config demo_clean --train_config_name 0 --model_name 0 --ckpt_setting 0 \
  --seed 0 --policy_name ACT 2>&1 | tee "$RESULTS/logs/${unit}_$task.log"
