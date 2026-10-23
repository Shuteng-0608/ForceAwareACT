#!/usr/bin/env bash
# Usage: bash scripts/training/train_x14y08_wrench_roles.sh [test|train] [10|50] [extra CLI args...]
# Contact-prior only. All loss/optimizer/sampling/selection settings come from the existing profile.
set -euo pipefail
run_mode="${1:-test}"
history_ms="${2:-10}"
case "$run_mode" in test|train) ;; *) echo 'Mode must be test or train' >&2; exit 2 ;; esac
case "$history_ms" in 10|50) ;; *) echo 'History interval must be 10 or 50 ms' >&2; exit 2 ;; esac
task_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export FORCEACT_OUTPUT_ROOT="${FORCEACT_OUTPUT_ROOT:-$task_repo_root/outputs/1mm_x14y08_55_wrench_roles_prior_h${history_ms}ms_v1}"
exec bash "$task_repo_root/scripts/training/train_x14y08_contact_prior.sh" wrench6 "$history_ms" "$run_mode" \
  "${@:3}" --force-architecture roles
