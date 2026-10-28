#!/usr/bin/env bash
# History and future force: 4 x 50 ms; actions: 100 x 10 ms.
set -euo pipefail
cameras="${1:?dual or d455}"
shift
phase="${1:-test}"
if (( $# )); then shift; fi
case "$cameras" in
    dual) config=configs/real_robot/right_arm_wrench6_history50ms_future50ms.json ;;
    d455) config=configs/real_robot/right_arm_wrench6_d455_history50ms_future50ms.json ;;
    *) printf 'cameras must be dual or d455\n' >&2; exit 2 ;;
esac
source "${FORCEACT_CONDA_SH:?set FORCEACT_CONDA_SH to the host Conda activation script}"
conda activate forceact
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
data_root="${FORCEACT_DATA_ROOT:?set FORCEACT_DATA_ROOT}"
output_root="${FORCEACT_OUTPUT_ROOT:?set an independent FORCEACT_OUTPUT_ROOT}"
export PYTHONPYCACHEPREFIX="$output_root/cache/pycache"
export XDG_CACHE_HOME="$output_root/cache/xdg"
export TORCH_HOME="$output_root/cache/torch"
export HF_HOME="$output_root/cache/huggingface"
export MPLCONFIGDIR="$output_root/cache/matplotlib"
export TMPDIR="$output_root/tmp"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$output_root/logs" "$TMPDIR" "$TORCH_HOME/hub/checkpoints"
run="$output_root/runs/contact_zero_wrench6_${cameras}_h4x50_f4x50_ah100_seed0_b8_es3000_p20_r001_multi"
test_run="$output_root/tests/$cameras"
if [[ "$phase" == monitor ]]; then
    exec python scripts/monitor_real_robot_training.py --run-dir "$run" "$@"
fi
case "$phase" in test|train) ;; *) printf 'phase must be test, train, or monitor\n' >&2; exit 2 ;; esac
common=(--model contact --data-root "$data_root" --data-config "$config"
    --optimization-config configs/experiments/1mm_x14y08_55_wrench6_v1/optimization.json
    --split configs/datasets/1mm_x14y08_55_wrench6_v1/split.json
    --force-architecture joint --contact-latent-mode zero
    --chunk-len 100 --force-prediction-steps 4 --strict-force-horizon
    --train-sampling-mode episodic_uniform --batch-size 8 --seed 0
    --early-stop-metrics multi --validation-anchor-stride 10
    --selection-metric episode_macro_action_mae_rad --record-timing --device cuda --threads 4)
if [[ "$phase" == test ]]; then
    python -u scripts/train_real_robot.py "${common[@]}" --mode test --steps 2 \
        --minimum-sampling-epochs 0 --early-stop-patience 0 \
        --output-dir "$test_run" --validation-interval 2 --checkpoint-interval 2
else
    python - "$test_run" "$cameras" <<'PY'
from pathlib import Path
import json, math, sys
test=Path(sys.argv[1]); cameras=sys.argv[2]
s=json.loads((test/'summary.json').read_text());m=json.loads((test/'run_manifest.json').read_text())
c=m['model_config'];h=m['prediction_horizons'];r=m['run_config']
assert s['checkpoint_round_trip']=='passed' and s['completed_steps']==2
assert c['chunk_len']==100 and c['force_prediction_steps']==4 and c['force_dim']==6
assert c['future_force_interval_duration_s']==.05 and c['max_force_samples_per_interval']==20
assert c['max_online_force_intervals']==4 and c['online_force_interval_duration_s']==.05
assert c['num_cameras']==(2 if cameras=='dual' else 1)
assert h['force_prediction_duration_s']==.2 and h['force_nominal_samples']==60
assert h['force_decoder_action_indices']==[0,5,10,15]
assert r['contact_latent_config']['evaluation']=='zero' and 'anchor_selection' not in r
assert r['validation_objectives']['stop_rule']=='all_objectives_stalled'
for line in (test/'metrics.jsonl').read_text().splitlines():
    assert all(math.isfinite(v) for v in json.loads(line)['train'].values())
print('FULL_NETWORK_TEST_PASSED',cameras,flush=True)
PY
    python -u scripts/train_real_robot.py "${common[@]}" --mode train --output-dir "$run" \
        --max-sampling-epochs 20000 --minimum-sampling-epochs 3000 \
        --early-stop-patience 20 --early-stop-min-relative-improvement 0.001 \
        --validation-interval 250 --checkpoint-interval 250
fi
