#!/bin/bash
# Apply the benchmark changes to clean checkouts of RoboTwin (commit ad8d425) and Zero-WAM (commit 08e2c4a).
#   bash setup/apply_patches.sh <RoboTwin dir> <Zero-WAM dir>
# RoboTwin rewrote its history in 2026. ad8d425 has the same files as the commit we evaluated on (2eeec32).
set -e
here=$(cd "$(dirname "$0")" && pwd)
apply() {  # <checkout> <patch> <accepted commits...>
  local dir=$1 patch=$2; shift 2
  local head; head=$(git -C "$dir" rev-parse --short=7 HEAD)
  [[ " $* " == *" $head "* ]] || { echo "$dir is at $head, expected $1"; exit 1; }
  git -C "$dir" apply --check "$patch" && git -C "$dir" apply "$patch" && echo "patched $dir"
}
apply "$1" "$here/robotwin_ad8d425.diff" ad8d425 2eeec32
apply "$2" "$here/zero_wam_08e2c4a.diff" 08e2c4a
