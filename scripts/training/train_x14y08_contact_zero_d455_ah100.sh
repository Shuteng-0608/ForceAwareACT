#!/usr/bin/env bash
# Contact-zero with native D455 anchors; two independent 200 ms history layouts.
set -euo pipefail
history="${1:?history: h20x10 or h4x50}"
phase="${2:-test}"
shift 2 || true
case "$history" in
    h20x10) data_config=configs/real_robot/right_arm_wrench6_d455.json ;;
    h4x50) data_config=configs/real_robot/right_arm_wrench6_d455_history50ms.json ;;
    *) printf 'history must be h20x10 or h4x50\n' >&2; exit 2 ;;
esac
source "${FORCEACT_CONDA_SH:-/home/shutiao/miniconda3/etc/profile.d/conda.sh}"
conda activate forceact
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
data_root="${FORCEACT_DATA_ROOT:-/home/shutiao/Downloads/1mm-x14y08_hdf5_raw_v3}"
output_root="${FORCEACT_OUTPUT_ROOT:?set a dedicated FORCEACT_OUTPUT_ROOT}"
export PYTHONPYCACHEPREFIX="$output_root/cache/pycache"
export XDG_CACHE_HOME="$output_root/cache/xdg"
export TORCH_HOME="$output_root/cache/torch"
export HF_HOME="$output_root/cache/huggingface"
export MPLCONFIGDIR="$output_root/cache/matplotlib"
export TMPDIR="$output_root/tmp"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$output_root/logs" "$TMPDIR" "$TORCH_HOME/hub/checkpoints"
run="$output_root/runs/contact_zero_wrench6_d455_${history}_ah100_fh20_seed0_b8_es3000_p20_r001_multi"
test_run="$output_root/tests/$history"
if [[ "$phase" == monitor ]]; then
    exec python scripts/monitor_real_robot_training.py --run-dir "$run" "$@"
fi
case "$phase" in test|train) ;; *) printf 'phase must be test, train, or monitor\n' >&2; exit 2 ;; esac
common=(--model contact --data-root "$data_root" --data-config "$data_config"
    --optimization-config configs/experiments/1mm_x14y08_55_wrench6_v1/optimization.json
    --split configs/datasets/1mm_x14y08_55_wrench6_v1/split.json
    --force-architecture joint --contact-latent-mode zero
    --chunk-len 100 --force-prediction-steps 20 --strict-force-horizon
    --train-sampling-mode episodic_uniform --batch-size 8 --seed 0
    --early-stop-metrics multi --selection-metric episode_macro_action_mae_rad
    --record-timing --device cuda --threads 4)
if [[ "$phase" == test ]]; then
    python -u scripts/train_real_robot.py "${common[@]}" --mode test --steps 2 \
        --minimum-sampling-epochs 0 --early-stop-patience 0 --output-dir "$test_run" \
        --validation-anchor-stride 10 --validation-interval 2 --checkpoint-interval 2
else
    # Require the full-network check, including the CLI's checkpoint round trip.
    python - "$test_run" "$history" <<'PY'
from pathlib import Path
import json, math, sys
test = Path(sys.argv[1]); history = sys.argv[2]
s = json.loads((test / "summary.json").read_text())
m = json.loads((test / "run_manifest.json").read_text())
c = m["model_config"]; run = m["run_config"]
assert s["checkpoint_round_trip"] == "passed" and s["completed_steps"] == 2
assert c["num_cameras"] == 1 and c["chunk_len"] == 100 and c["force_prediction_steps"] == 20
assert c["force_dim"] == 6 and c["strict_force_horizon"]
assert c["max_online_force_intervals"] == (20 if history == "h20x10" else 4)
assert m["data_config"]["camera_names"] == ["d455"]
assert run["contact_latent_config"]["evaluation"] == "zero" and "anchor_selection" not in run
assert run["validation_objectives"]["stop_rule"] == "all_objectives_stalled"
assert run["train_episode_valid_anchors"] and len(m["split_manifest"]["train_episode_ids"]) == 40
for line in (test / "metrics.jsonl").read_text().splitlines():
    assert all(math.isfinite(v) for v in json.loads(line)["train"].values())
print("FULL_NETWORK_TEST_PASSED", history, flush=True)
PY
    python -u scripts/train_real_robot.py "${common[@]}" --mode train --output-dir "$run" \
        --max-sampling-epochs 20000 --minimum-sampling-epochs 3000 \
        --early-stop-patience 20 --early-stop-min-relative-improvement 0.001 \
        --validation-anchor-stride 10 --validation-interval 250 --checkpoint-interval 250
fi
