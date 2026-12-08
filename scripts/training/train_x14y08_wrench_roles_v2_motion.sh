#!/usr/bin/env bash
# Usage: bash scripts/training/train_x14y08_wrench_roles_v2_motion.sh [test|train] [10|50] [extra CLI args...]
# Full role-preserving v2 (Motion-CVAE, action-only posterior): defaults to bounded test mode.
set -euo pipefail
run_mode="${1:-test}"
history_ms="${2:-10}"
case "$run_mode" in test|train) ;; *) echo 'Mode must be test or train' >&2; exit 2 ;; esac
case "$history_ms" in 10|50) ;; *) echo 'History interval must be 10 or 50 ms' >&2; exit 2 ;; esac
task_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
output_root="${FORCEACT_OUTPUT_ROOT:-$task_repo_root/outputs/1mm_x14y08_55_wrench_roles_v2_motion_h${history_ms}ms_v1}"
if [[ "$run_mode" == test ]]; then
  output="$output_root/checks/motion_fullnet"
else
  output="$output_root/runs/motion_wrench6_roles_v2_h${history_ms}ms_ah20_fh20_seed0_b8_es3000_p20_r001"
fi
if [[ "$history_ms" == 50 ]]; then
  launcher=("$task_repo_root/scripts/training/train_x14y08_history50ms.sh" wrench6 motion "$run_mode")
else
  launcher=("$task_repo_root/scripts/training/train_x14y08_wrench6.sh" motion "$run_mode")
fi
exec bash "${launcher[@]}" "${@:3}" --output-dir "$output" \
  --force-architecture roles_v2 --force-normalization-mode role_zero_preserving_isotropic
