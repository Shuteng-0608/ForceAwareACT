#!/usr/bin/env bash
# Dual-granularity role-preserving ContACT v3 (mean state + zero-mean residual + 1st-order temporal diff
# + sequence-level role-preserving Contact Posterior + tight nominal future slot capacity).
#
# Usage:
#   FORCEACT_CONDA_SH=/opt/anaconda3/etc/profile.d/conda.sh \
#   FORCEACT_DATA_ROOT=/path/to/raw_v3_dataset \
#   FORCEACT_OUTPUT_ROOT=/path/to/experiment_root \
#   FORCEACT_SPLIT=/path/to/split.json \
#   bash scripts/training/train_wrench_roles_v3.sh <20ms|50ms|h20_f50|h50_f20> <test|train|monitor> [extra CLI args...]
set -euo pipefail

layout="${1:-20ms}"
phase="${2:-test}"
if [[ $# -ge 2 ]]; then
  shift 2
elif [[ $# -ge 1 ]]; then
  shift 1
fi

case "$layout" in
  20ms)
    data_config="configs/real_robot/right_arm_wrench6_dual_gran_20ms.json"
    future_steps=10
    ;;
  50ms)
    data_config="configs/real_robot/right_arm_wrench6_dual_gran_50ms.json"
    future_steps=4
    ;;
  h20_f50)
    data_config="configs/real_robot/right_arm_wrench6_dual_gran_h20_f50.json"
    future_steps=4
    ;;
  h50_f20)
    data_config="configs/real_robot/right_arm_wrench6_dual_gran_h50_f20.json"
    future_steps=10
    ;;
  *)
    printf 'layout must be 20ms, 50ms, h20_f50, or h50_f20\n' >&2
    exit 2
    ;;
esac

case "$phase" in
  test|train|monitor) ;;
  *) printf 'phase must be test, train, or monitor\n' >&2; exit 2 ;;
esac

seed="${FORCEACT_SEED:-0}"
model_kind="${FORCEACT_MODEL:-contact}"

source "${FORCEACT_CONDA_SH:?set FORCEACT_CONDA_SH to the host Conda activation script}"
conda activate forceact

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"

data_root="${FORCEACT_DATA_ROOT:?set FORCEACT_DATA_ROOT to the unchanged raw_v3 dataset}"
output_root="${FORCEACT_OUTPUT_ROOT:?set FORCEACT_OUTPUT_ROOT to an independent output root}"
split_path="${FORCEACT_SPLIT:-configs/datasets/hole_to_peg_25points_50_unseen5pts_v1/split.json}"
opt_cfg="${FORCEACT_OPT_CONFIG:-configs/experiments/hole_to_peg_25points_50_unseen5pts_v1/optimization.json}"
lr_cfg="${FORCEACT_LR_CONFIG:-configs/experiments/hole_to_peg_25points_50_unseen5pts_v1/lr.json}"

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

run_name="${model_kind}_roles_v3${FORCEACT_RUN_SUFFIX:-}_${layout}_seed${seed}"
run_dir="$output_root/runs/$run_name"
if [[ "$phase" == test ]]; then
  run_dir="$output_root/tests/$run_name"
fi

if [[ "$phase" == monitor ]]; then
  exec python scripts/monitor_real_robot_training.py --run-dir "$run_dir" "$@"
fi

if [[ "$phase" == test ]]; then
  budget_args=(
    --mode test --steps 2 --minimum-sampling-epochs 0
    --validation-interval 2 --checkpoint-interval 2
    --joint-selection --joint-selection-min-step 1
    --joint-selection-max-force-degradation 0.20
    --joint-selection-max-moment-degradation 0.20
    --joint-selection-contact-force-threshold-n 1.5
    --joint-selection-free-weight 0.5 --joint-selection-contact-weight 0.5
    --joint-selection-top-k 3 --joint-selection-min-step-gap 1
  )
else
  budget_args=(
    --mode train --steps 80000
    --validation-interval 500 --checkpoint-interval 500 --milestone-interval 10000
    --joint-selection --joint-selection-min-step 20000
    --joint-selection-max-force-degradation 0.20
    --joint-selection-max-moment-degradation 0.20
    --joint-selection-contact-force-threshold-n 1.5
    --joint-selection-free-weight 0.5 --joint-selection-contact-weight 0.5
    --joint-selection-top-k 3 --joint-selection-min-step-gap 3000
  )
fi

common_args=(
  --model "$model_kind"
  --data-root "$data_root"
  --data-config "$data_config"
  --optimization-config "$opt_cfg"
  --lr-schedule-config "$lr_cfg"
  --split "$split_path"
  --force-architecture roles_v3
  --force-normalization-mode role_zero_preserving_isotropic
  --future-force-target-mode interval_mean
  --force-prediction-steps "$future_steps"
  --strict-force-horizon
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
if [[ "$model_kind" == "contact" ]]; then
  common_args+=(--contact-latent-mode zero)
fi

exec python -u scripts/train_real_robot.py \
  "${common_args[@]}" \
  "${budget_args[@]}" \
  "$@"
