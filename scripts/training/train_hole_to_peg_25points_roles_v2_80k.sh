#!/usr/bin/env bash
# Four-way comparison on hole-to-peg-25points-50 (Scheme A: 20 train / 5 unseen val points, no deadband):
#   act                     - Pure visual ACT baseline
#   contact_joint           - Contact-zero Flat-6D baseline (per_axis_zscore)
#   contact_roles_v2_iso    - Contact-zero Role-v2 full B-tier (role_zero_preserving_isotropic)
#   contact_roles_v2_zscore - Contact-zero Role-v2 normalization ablation (per_axis_zscore)
#
# Usage:
#   FORCEACT_CONDA_SH=/opt/anaconda3/etc/profile.d/conda.sh \
#   FORCEACT_DATA_ROOT=/path/to/hole-to-peg-25points-50-hdf5_raw_v3 \
#   FORCEACT_OUTPUT_ROOT=/path/to/experiment_root \
#   bash scripts/training/train_hole_to_peg_25points_roles_v2_80k.sh <variant> <test|train|monitor> [extra CLI args...]
set -euo pipefail

variant="${1:?variant must be act|contact_joint|contact_roles_v2_iso|contact_roles_v2_zscore}"
phase="${2:?phase must be test|train|monitor}"
shift 2

case "$variant" in
  act|contact_joint|contact_roles_v2_iso|contact_roles_v2_zscore) ;;
  *) printf 'Unknown variant: %s\n' "$variant" >&2; exit 2 ;;
esac
case "$phase" in
  test|train|monitor) ;;
  *) printf 'phase must be test, train, or monitor\n' >&2; exit 2 ;;
esac

seed="${FORCEACT_SEED:-0}"
run_audit="${FORCEACT_RUN_AUDIT:-1}"

source "${FORCEACT_CONDA_SH:?set FORCEACT_CONDA_SH to the host Conda activation script}"
conda activate forceact

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"

data_root="${FORCEACT_DATA_ROOT:?set FORCEACT_DATA_ROOT to hole-to-peg-25points-50-hdf5_raw_v3}"
output_root="${FORCEACT_OUTPUT_ROOT:?set FORCEACT_OUTPUT_ROOT to an independent output root}"

export PYTHONPATH="$repo/src:$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPYCACHEPREFIX="$output_root/cache/pycache"
export XDG_CACHE_HOME="$output_root/cache/xdg"
export TORCH_HOME="${FORCEACT_TORCH_HOME:-$output_root/cache/torch}"
export HF_HOME="$output_root/cache/huggingface"
export MPLCONFIGDIR="$output_root/cache/matplotlib"
export TORCHINDUCTOR_CACHE_DIR="$output_root/cache/inductor"
export TRITON_CACHE_DIR="$output_root/cache/triton"
export CUDA_CACHE_PATH="$output_root/cache/cuda"
export TMPDIR="$output_root/tmp"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

mkdir -p "$output_root/logs" "$output_root/runs" "$TMPDIR" "$TORCH_HOME/hub/checkpoints"
if [[ -d "${HOME:-}/.cache/torch/hub/checkpoints" ]]; then
  for ckpt in "$HOME/.cache/torch/hub/checkpoints"/*.pth; do
    [[ -e "$ckpt" ]] || continue
    target="$TORCH_HOME/hub/checkpoints/$(basename "$ckpt")"
    [[ -e "$target" ]] || ln -s "$ckpt" "$target"
  done
fi

run_name="${variant}_seed${seed}"
run_dir="$output_root/runs/$run_name"
if [[ "$phase" == test ]]; then
  run_dir="$output_root/tests/$run_name"
fi

if [[ "$phase" == monitor ]]; then
  exec python scripts/monitor_real_robot_training.py --run-dir "$run_dir" "$@"
fi

mkdir -p "$run_dir"
status_file="$run_dir/job_status.json"

write_status() {
  local st_phase="$1"
  local st_rc="$2"
  python3 - "$status_file" "$run_name" "$variant" "$seed" "$st_phase" "$st_rc" "$$" <<'PY'
import datetime, json, os, pathlib, sys
p, run_name, variant, seed, st_phase, st_rc, pid = sys.argv[1:]
payload = {
    "run": run_name,
    "variant": variant,
    "seed": int(seed),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    "phase": st_phase,
    "exit_code": int(st_rc),
    "pid": int(pid),
    "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
pathlib.Path(p).write_text(json.dumps(payload, indent=2) + "\n")
PY
}

common_args=(
  --data-root "$data_root"
  --data-config configs/real_robot/right_arm_wrench6.json
  --optimization-config configs/experiments/hole_to_peg_25points_50_unseen5pts_v1/optimization.json
  --lr-schedule-config configs/experiments/hole_to_peg_25points_50_unseen5pts_v1/lr.json
  --split configs/datasets/hole_to_peg_25points_50_unseen5pts_v1/split.json
  --batch-size 8
  --chunk-len 100
  --seed "$seed"
  --train-sampling-mode episodic_uniform
  --validation-anchor-stride 10
  --selection-metric episode_macro_action_mae_rad
  --early-stop-metrics multi
  --early-stop-patience 0
  --record-timing
  --device cuda
  --threads 4
  --output-dir "$run_dir"
)

variant_args=()
is_contact=0
case "$variant" in
  act)
    variant_args=(--model act)
    ;;
  contact_joint)
    is_contact=1
    variant_args=(
      --model contact
      --contact-latent-mode zero
      --force-architecture joint
      --force-normalization-mode per_axis_zscore
      --force-prediction-steps 20
      --strict-force-horizon
    )
    ;;
  contact_roles_v2_iso)
    is_contact=1
    variant_args=(
      --model contact
      --contact-latent-mode zero
      --force-architecture roles_v2
      --force-normalization-mode role_zero_preserving_isotropic
      --force-prediction-steps 20
      --strict-force-horizon
    )
    ;;
  contact_roles_v2_zscore)
    is_contact=1
    variant_args=(
      --model contact
      --contact-latent-mode zero
      --force-architecture roles_v2
      --force-normalization-mode per_axis_zscore
      --force-prediction-steps 20
      --strict-force-horizon
    )
    ;;
esac

if [[ "$phase" == test ]]; then
  budget_args=(
    --mode test
    --steps 2
    --minimum-sampling-epochs 0
    --validation-interval 2
    --checkpoint-interval 2
  )
  joint_args=()
  if [[ "$is_contact" -eq 1 ]]; then
    joint_args=(
      --joint-selection
      --joint-selection-min-step 1
      --joint-selection-max-force-degradation 0.20
      --joint-selection-max-moment-degradation 0.20
      --joint-selection-contact-force-threshold-n 1.5
      --joint-selection-free-weight 0.5
      --joint-selection-contact-weight 0.5
      --joint-selection-top-k 3
      --joint-selection-min-step-gap 1
    )
  fi
else
  budget_args=(
    --mode train
    --steps 80000
    --validation-interval 500
    --checkpoint-interval 500
    --milestone-interval 10000
  )
  joint_args=()
  if [[ "$is_contact" -eq 1 ]]; then
    joint_args=(
      --joint-selection
      --joint-selection-min-step 20000
      --joint-selection-max-force-degradation 0.20
      --joint-selection-max-moment-degradation 0.20
      --joint-selection-contact-force-threshold-n 1.5
      --joint-selection-free-weight 0.5
      --joint-selection-contact-weight 0.5
      --joint-selection-top-k 3
      --joint-selection-min-step-gap 3000
    )
  fi
fi

write_status "training" 0

set +e
python -u scripts/train_real_robot.py \
  "${common_args[@]}" \
  "${variant_args[@]}" \
  "${budget_args[@]}" \
  "${joint_args[@]}" \
  "$@"
train_rc=$?
set -e

if [[ "$train_rc" -ne 0 ]]; then
  write_status "training_failed" "$train_rc"
  exit "$train_rc"
fi

if [[ "$phase" == train && "$is_contact" -eq 1 && "$run_audit" == "1" ]]; then
  write_status "stage3_audit" 0
  set +e
  python -u scripts/select_contact_checkpoint.py \
    --run-dir "$run_dir" \
    --data-root "$data_root" \
    --batch-size 32 \
    --compute-jacobian \
    --jacobian-max-windows 64 \
    --device cuda \
    --threads 4 \
    --output "$run_dir/joint_selection_report.json"
  audit_rc=$?
  set -e
  if [[ "$audit_rc" -ne 0 ]]; then
    write_status "audit_failed" "$audit_rc"
    exit "$audit_rc"
  fi
fi

write_status "completed" 0
