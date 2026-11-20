#!/bin/bash
# Evaluate a VLM agent on one benchmark unit. Run in the RoboTwin environment with the agent's CLI logged in.
#
#   AGENT=astra bash policies/vlm_agent/run.sh <unit> <task>     # GPT-6 Astra through the Codex CLI (default)
#   AGENT=opus  bash policies/vlm_agent/run.sh <unit> <task>     # Claude Opus 5.5 through the Claude Code CLI
#
# Required: ROBOTWIN_ROOT (patched checkout)
# Optional: RESULTS (default results/$AGENT), EPISODES (first N seeds per task, default 10), SEEDS (comma-separated
#           subset of the unit's seeds), CODEX_BIN / CLAUDE_BIN (default: codex / claude on PATH)
set -e
unit=$1 task=$2
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
: "${ROBOTWIN_ROOT:?set ROBOTWIN_ROOT}"
AGENT=${AGENT:-astra}
case "$AGENT" in
  astra) backend=(--backend codex --model gpt-6-astra --effort high) ;;
  opus)  backend=(--backend claude --model claude-opus-5-5 --effort high) ;;
  *) echo "AGENT must be astra or opus"; exit 1 ;;
esac
RESULTS=$(realpath -m "${RESULTS:-results/$AGENT}")

export POLICY=$AGENT EPISODES=${EPISODES:-10}
eval "$(python "$repo/benchmark/tools/bench_env.py" "$unit" "$task")"
[ -n "$ZW_SEED_LIST" ] || { echo "$unit $task has no seeds"; exit 1; }
[ -n "$DEMO_VIDEO" ] || { echo "$unit has no human demonstration"; exit 1; }

# The demonstration caption describes the video. The robot instruction is generic, followed by the unit's sentence.
# In the cross-modal units the sentence is the whole instruction.
case "$unit" in
  text_ignore_*) instruction=$ZW_ROBOT_TEXT ;;
  *) instruction="Do the task shown in the demonstration in the current scene.${ZW_ROBOT_TEXT:+ $ZW_ROBOT_TEXT}" ;;
esac
calls=15
case "$task" in open_microwave|stack_blocks_three) calls=20 ;; esac
extra=()
case "$unit" in
  text_speed_slow*) calls=$((calls * 2)); extra+=(--tell_time) ;;
  text_speed_*) extra+=(--tell_time) ;;
esac
[ -n "$ZW_NO_EARLY_STOP" ] && extra+=(--no_early_stop)

export ROBOTWIN_ROOT
mkdir -p "$RESULTS/logs"
python -u "$here/vlm_agent.py" --task "$task" --demo "$repo/demos/human/$DEMO_VIDEO" --caption "$DEMO_CAPTION" \
  --instruction "$instruction" --seeds "${SEEDS:-$ZW_SEED_LIST}" --max_calls "$calls" --mem 2 --ignore_done \
  "${backend[@]}" "${extra[@]}" --out "$RESULTS/$unit/$task" 2>&1 | tee "$RESULTS/logs/${unit}_$task.log"
