#!/bin/bash
# Evaluate Zero-WAM on one benchmark unit. Run in the RoboTwin environment while the Zero-WAM server is up.
#
#   bash policies/zero_wam/run.sh <unit> <task>
#
# Required: ROBOTWIN_ROOT, ZERO_WAM_ROOT (patched checkouts), LATENT_ROOT (output of make_latents.py)
# Optional: PORT (default 29056, the default of Zero-WAM's launch_server.sh), RESULTS (default results/zero_wam),
#           EPISODES (first N seeds per task only), START_SEED (skip the seeds below it, to resume a unit)
set -e
unit=$1 task=$2
here=$(cd "$(dirname "$0")" && pwd)
: "${ROBOTWIN_ROOT:?set ROBOTWIN_ROOT}" "${ZERO_WAM_ROOT:?set ZERO_WAM_ROOT}"
RESULTS=$(realpath -m "${RESULTS:-results/zero_wam}")

eval "$(python "$here/../../benchmark/tools/bench_env.py" "$unit" "$task")"
[ -n "$ZW_SEED_LIST" ] || { echo "$unit $task has no seeds"; exit 1; }
if [ "$DEMO_SET" = generated ]; then  # Zero-WAM's own demonstrations (HumanGen)
  map=$ZERO_WAM_ROOT/evaluation/robotwin/robotwin_icl_human_videos.py
  latents=$ZERO_WAM_ROOT/data/HumanGen/human_latents/robotwin
else
  map=$here/icl_map.py
  latents=${LATENT_ROOT:?set LATENT_ROOT}/$DEMO_SET
  [ -f "$latents/$task.pth" ] || { echo "missing $latents/$task.pth, run make_latents.py first"; exit 1; }
fi

export ROBOTWIN_ROOT PYTHONPATH="$ZERO_WAM_ROOT:$ROBOTWIN_ROOT:$PYTHONPATH"
export ZW_USE_ICL=1 ZW_ROBOT_PROMPT="$ZW_ROBOT_TEXT"
mkdir -p "$RESULTS/logs"
cd "$ROBOTWIN_ROOT"
PYTHONWARNINGS=ignore::UserWarning python -u -m evaluation.robotwin.eval_policy_client_bench \
  --config "$ROBOTWIN_ROOT/policy/ACT/deploy_policy.yml" --port "${PORT:-29056}" --save_root "$RESULTS/$unit" \
  --video_guidance_scale "$ZW_VGS" --action_guidance_scale 1 --icl_guidance_scale 5 \
  --icl_human_video_map "$map" --icl_latent_root "$latents" --icl_seed 0 \
  --start_seed "${START_SEED:-0}" --test_num 1000 \
  --overrides --task_name "$task" --task_config demo_clean --train_config_name 0 --model_name 0 --ckpt_setting 0 \
  --seed 0 --policy_name ACT 2>&1 | tee "$RESULTS/logs/${unit}_$task.log"
