# Native D455-only Contact-zero, action chunk 100

Two runs use sensor `observations/ee_wrench` (Fx/Fy/Fz/Tx/Ty/Tz), ordinary
joint six-channel encoding, and one RGB input: D455. They differ only in
historical force grouping: h20x10 uses 20 x 10 ms bins, h4x50 uses 4 x 50 ms bins.
Both observe 200 ms of force history and supervise 20 x 10 ms future force bins.
Pooling remains mean/max/last. Action prediction remains 100 x 10 ms (1 second).

Training starts from new policy initialization and ImageNet ResNet18 weights,
with posterior sampling and all existing Contact loss terms. Validation,
early stopping, and deployment use the zero latent, not the conditional prior.
This retains prior matching as an auxiliary training objective, as in previous
Contact-zero runs. No future labels are supplied to validation inference.

Use all native D455-valid anchors. Do not supply `--anchor-manifest`; D405 timing
or RGB is not required for eligibility or model input. Original HDF5 files stay
untouched. Keep the existing 40/10/5 split, native-stream normalization, seed 0,
batch 8, episodic-uniform sampling, LR 1e-5 for both parameter groups, weight decay
1e-4, and gradient clipping 1. Loss weights remain action 1, endpoint 1,
interval 0.5, posterior KL 10, and prior matching 1.

Each run has a maximum of 20,000 epochs (100,000 updates). Validate and save every
250 updates. Multi-metric stopping starts after epoch 3000; each objective uses
patience 20 and minimum relative improvement 0.001. Stop only when all objectives
stall; save best.pt, best_force.pt, best_moment.pt, and last.pt separately.

The launcher accepts history and phase arguments. Set a dedicated
`FORCEACT_OUTPUT_ROOT` and run both full-network tests before starting the queue:

```bash
bash scripts/training/train_x14y08_contact_zero_d455_ah100.sh h20x10 test
bash scripts/training/train_x14y08_contact_zero_d455_ah100.sh h4x50 test
bash scripts/training/train_x14y08_contact_zero_d455_ah100.sh h20x10 train
bash scripts/training/train_x14y08_contact_zero_d455_ah100.sh h4x50 train
```

Replace `train` with `monitor --watch --interval 5` to inspect either formal run.
Optional settings: FORCEACT_CONDA_SH and FORCEACT_DATA_ROOT. All dependencies
are taken from the forceact Conda environment.

The focused single-camera tests exercise both history shapes, action/force output
shapes, finite gradients through force encoding, and independence of zero-latent
inference from future action and force labels. Run them with:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python -m pytest \
  tests/test_real_robot_single_camera.py tests/test_real_robot_history50ms.py \
  tests/test_real_robot_wrench6.py tests/test_force_prediction_horizon.py -q
```
