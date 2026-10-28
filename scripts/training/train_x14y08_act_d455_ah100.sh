#!/usr/bin/env bash
# One-camera ACT ablation against the original two-camera chunk-100 run.
set -euo pipefail
phase="${1:-test}"
shift || true
source "${FORCEACT_CONDA_SH:-/home/shutiao/miniconda3/etc/profile.d/conda.sh}"
conda activate forceact
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
data_root="${FORCEACT_DATA_ROOT:-/home/shutiao/Downloads/1mm-x14y08_hdf5_raw_v3}"
output_root="${FORCEACT_OUTPUT_ROOT:?set a dedicated FORCEACT_OUTPUT_ROOT}"
reference="${FORCEACT_REFERENCE_RUN_DIR:-/home/shutiao/ForceAwareACT_workspace/model_library/1mm_x14y08_55_v3_20261026/07_act_chunk_ablation/24_act_chunk100}"
export PYTHONPYCACHEPREFIX="$output_root/cache/pycache"
export XDG_CACHE_HOME="$output_root/cache/xdg"
export TORCH_HOME="$output_root/cache/torch"
export HF_HOME="$output_root/cache/huggingface"
export MPLCONFIGDIR="$output_root/cache/matplotlib"
export TMPDIR="$output_root/tmp"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$output_root/configs" "$output_root/logs" "$TMPDIR" "$TORCH_HOME/hub/checkpoints"
run="$output_root/runs/act_d455_ah100_seed0_b8_es3000_p20_r001"
test_run="$output_root/tests/full_network"
if [[ "$phase" == monitor ]]; then
    exec python scripts/monitor_real_robot_training.py --run-dir "$run" "$@"
fi
case "$phase" in test|train) ;; *) printf 'phase must be test, train, or monitor\n' >&2; exit 2 ;; esac
if [[ ! -f "$output_root/configs/frozen_anchors.json" ]]; then
    python scripts/freeze_real_robot_anchors.py --data-root "$data_root" \
        --reference-run-manifest "$reference/run_manifest.json" \
        --output "$output_root/configs/frozen_anchors.json"
fi
common=(--model act --data-root "$data_root"
    --data-config configs/real_robot/right_arm_wrench6_d455.json
    --optimization-config configs/experiments/1mm_x14y08_55_wrench6_v1/optimization.json
    --split configs/datasets/1mm_x14y08_55_wrench6_v1/split.json
    --anchor-manifest "$output_root/configs/frozen_anchors.json"
    --train-sampling-mode episodic_uniform --batch-size 8 --chunk-len 100 --seed 0
    --early-stop-metrics action --validation-anchor-stride 10
    --selection-metric episode_macro_action_mae_rad --record-timing --device cuda --threads 4)
if [[ "$phase" == test ]]; then
    python -u scripts/train_real_robot.py "${common[@]}" --mode test --steps 2 \
        --minimum-sampling-epochs 0 --early-stop-patience 0 \
        --output-dir "$test_run" --validation-interval 2 --checkpoint-interval 2
    python -u scripts/train_real_robot.py "${common[@]}" --mode test --steps 3 \
        --minimum-sampling-epochs 0 --early-stop-patience 0 \
        --output-dir "$test_run" --resume "$test_run/last.pt" \
        --validation-interval 2 --checkpoint-interval 2
else
    # Verify that the test retained all original anchors and normalization.
    python - "$test_run" "$reference" <<'PY'
from pathlib import Path
import json, math, sys
test, reference = map(Path, sys.argv[1:])
s = json.loads((test / "summary.json").read_text())
m = json.loads((test / "run_manifest.json").read_text())
b = json.loads((reference / "run_manifest.json").read_text())
assert s["checkpoint_round_trip"] == "passed" and s["completed_steps"] == 3
assert m["model_config"]["num_cameras"] == 1 and m["model_config"]["chunk_len"] == 100
assert m["data_config"]["camera_names"] == ["d455"]
assert m["normalization"] == b["normalization"] and m["split_manifest"] == b["split_manifest"]
for key in ("training_config", "source_fingerprints"):
    assert m[key] == b[key], key
for key in ("train_episode_valid_anchors", "evaluation_config"):
    assert m["run_config"][key] == b["run_config"][key], key
assert s["final_metrics"]["held_out_validation"]["windows"] == 2505
for line in (test / "metrics.jsonl").read_text().splitlines():
    assert all(math.isfinite(v) for v in json.loads(line)["train"].values())
print("FULL_NETWORK_TEST_AND_COMPARISON_IDENTITY_PASSED", flush=True)
PY
    python -u scripts/train_real_robot.py "${common[@]}" --mode train \
        --output-dir "$run" --max-sampling-epochs 20000 --minimum-sampling-epochs 3000 \
        --early-stop-patience 20 --early-stop-min-relative-improvement 0.001 \
        --validation-interval 250 --checkpoint-interval 250
fi
