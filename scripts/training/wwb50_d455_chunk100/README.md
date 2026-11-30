# Five-position whiteboard training with D455

This recipe records D455-only ACT and Contact-zero training for seeds 0 and 1. It uses the same 40 training and 10 validation recordings, ordered training anchors, and 29,669 full-validation windows as the five-position dual-camera experiment. Contact-zero uses 20 ten-millisecond blocks for force history and prediction, no force deadband or clipping, and a zero latent at evaluation. Both models predict 100 actions and use batch size 8 with episodic-uniform sampling.

Supply the completed dual-camera experiment directory with its plan, reviewed commands, configurations, frozen code manifest, and seed 0 and 1 ACT logs. The plan determines the data path. The materializer checks the repository files against the frozen code manifest before copying them into the new run directory.

```bash
conda activate forceact
python scripts/training/wwb50_d455_chunk100/materialize.py \
  --baseline /path/to/dual_camera_experiment \
  --output /path/to/new_single_camera_experiment
cd /path/to/new_single_camera_experiment
export PYTHONPATH="$PWD/code/src"
python -B prepare.py
python -B -m unittest discover -s tests -v
nohup python -B experiment.py > queue.log 2>&1 < /dev/null &
```

Preparation verifies the training and validation anchor hashes, then probes a batch with image shape [8, 1, 3, 480, 640], joint positions [8, 7], and actions [8, 100, 7]. Each sampling epoch has five optimizer updates. The recipe saves the best action checkpoint within each of the 20,000, 50,000, and 100,000 update budgets and at the early-stop decision. Runs execute at least 100,000 and at most 150,000 updates. Each model validates macro action MAE over the same 2,980 selection windows every 500 updates. The first 60,000 updates are protected from early stopping. The patience is 50 validation checks and the relative improvement threshold is 0.001.

The supervisor starts seed 0 on GPUs 0 and 1, then starts seed 1 on GPUs 2 and 3 when both are idle. It can also reuse GPUs 0 and 1 once the seed 0 pair verifies. It keeps GPUs assigned through full validation and records the queue state in `queue_state.json`. Results include the 100 ms, 500 ms, and 1 s action errors by board position, plus sampled-window checks between models and against the matching dual-camera run.

Run the materialization tests from the repository checkout with `python -m unittest discover -s scripts/training/wwb50_d455_chunk100/tests -p test_materialize.py -v`.
