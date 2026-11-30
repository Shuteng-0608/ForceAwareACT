#!/usr/bin/env bash
# Six camera/history/future layouts; optional physical deadbands are saved in checkpoints.
set -euo pipefail
variant="${1:?dual_h20x10_f20x10|dual_h4x50_f20x10|dual_h4x50_f4x50|d455_h20x10_f20x10|d455_h4x50_f20x10|d455_h4x50_f4x50}"
phase="${2:?test|train|monitor}"
shift 2
case "$variant" in
  dual_h20x10_f20x10) config=configs/real_robot/right_arm_wrench6.json; future=20 ;;
  dual_h4x50_f20x10) config=configs/real_robot/right_arm_wrench6_history50ms.json; future=20 ;;
  dual_h4x50_f4x50) config=configs/real_robot/right_arm_wrench6_history50ms_future50ms.json; future=4 ;;
  d455_h20x10_f20x10) config=configs/real_robot/right_arm_wrench6_d455.json; future=20 ;;
  d455_h4x50_f20x10) config=configs/real_robot/right_arm_wrench6_d455_history50ms.json; future=20 ;;
  d455_h4x50_f4x50) config=configs/real_robot/right_arm_wrench6_d455_history50ms_future50ms.json; future=4 ;;
  *) printf 'Unknown variant: %s\n' "$variant" >&2; exit 2 ;;
esac
source "${FORCEACT_CONDA_SH:?set the host Conda activation script}"
conda activate forceact
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
data_root="${FORCEACT_DATA_ROOT:?set the unchanged dataset location}"
output_root="${FORCEACT_OUTPUT_ROOT:?set an independent output root}"
export PYTHONPYCACHEPREFIX="$output_root/cache/pycache"
export XDG_CACHE_HOME="$output_root/cache/xdg" TORCH_HOME="$output_root/cache/torch"
export HF_HOME="$output_root/cache/huggingface" MPLCONFIGDIR="$output_root/cache/matplotlib"
export TORCHINDUCTOR_CACHE_DIR="$output_root/cache/inductor" TRITON_CACHE_DIR="$output_root/cache/triton"
export CUDA_CACHE_PATH="$output_root/cache/cuda" TMPDIR="$output_root/tmp"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$output_root/logs" "$TMPDIR" "$TORCH_HOME/hub/checkpoints"
run="$output_root/runs/contact_zero_wrench6_${variant}_ah100_deadband_v1_seed0_b8_es3000_p20_r001_multi"
if [[ "$phase" == monitor ]]; then
  exec python scripts/monitor_real_robot_training.py --run-dir "$run" "$@"
fi
case "$phase" in
  test) budget=(--mode test --steps 2 --minimum-sampling-epochs 0 --early-stop-patience 0
                --validation-interval 2 --checkpoint-interval 2); run="$output_root/tests/$variant" ;;
  train) budget=(--mode train --max-sampling-epochs 20000 --minimum-sampling-epochs 3000
                 --early-stop-patience 20 --early-stop-min-relative-improvement 0.001
                 --validation-interval 250 --checkpoint-interval 250) ;;
  *) printf 'phase must be test, train, or monitor\n' >&2; exit 2 ;;
esac
read -r -a thresholds <<< "$(python -c 'import json; print(*json.load(open("configs/real_robot/right_arm_wrench6_deadband.json"))["force_deadband_thresholds"])')"
exec python -u scripts/train_real_robot.py \
  --model contact --data-root "$data_root" --data-config "$config" \
  --optimization-config configs/experiments/1mm_x14y08_55_wrench6_v1/optimization.json \
  --split configs/datasets/1mm_x14y08_55_wrench6_v1/split.json \
  --force-architecture joint --contact-latent-mode zero \
  --force-deadband-thresholds "${thresholds[@]}" \
  --chunk-len 100 --force-prediction-steps "$future" --strict-force-horizon \
  --train-sampling-mode episodic_uniform --batch-size 8 --seed 0 \
  --early-stop-metrics multi --validation-anchor-stride 10 \
  --selection-metric episode_macro_action_mae_rad \
  --record-timing --device cuda --threads 4 --output-dir "$run" "${budget[@]}" "$@"
