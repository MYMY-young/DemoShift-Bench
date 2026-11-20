#!/bin/bash
# Apply the benchmark changes to clean checkouts of RoboTwin (commit 2eeec32) and Zero-WAM (commit 08e2c4a).
#   bash setup/apply_patches.sh <RoboTwin dir> <Zero-WAM dir>
set -e
here=$(cd "$(dirname "$0")" && pwd)
apply() {  # <checkout> <commit> <patch>
  [ "$(git -C "$1" rev-parse --short=7 HEAD)" = "$2" ] || { echo "$1 is not at commit $2"; exit 1; }
  git -C "$1" apply --check "$3" && git -C "$1" apply "$3" && echo "patched $1"
}
apply "$1" 2eeec32 "$here/robotwin_2eeec32.diff"
apply "$2" 08e2c4a "$here/zero_wam_08e2c4a.diff"
