# Default locations, sourced by the run scripts. Set any of these yourself to use another checkout.
_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-$_repo/third_party/RoboTwin}
export ZERO_WAM_ROOT=${ZERO_WAM_ROOT:-$_repo/third_party/Zero-WAM}
export ZW_ATTN_MODE=${ZW_ATTN_MODE:-torch}                     # flash_attn is not installed by setup/install.sh
# OIDN 2.3.3 is installed only on Blackwell GPUs (see setup/install.sh)
[ -z "$SAPIEN_OIDN_DIR" ] && [ -d "$_repo/third_party/oidn/lib" ] && export SAPIEN_OIDN_DIR=$_repo/third_party/oidn/lib
unset _repo
