# D455-only ACT, action chunk 100

This experiment changes the selected image inputs of the original x14y08
two-camera ACT chunk-100 run. The raw 55-episode dataset is not rewritten.

- Selected camera: `d455`; input `[B, 1, 3, 480, 640]`.
- Output: `[B, 100, 7]`, 100 Hz joint-position commands.
- Original 40/10/5 recording split, native-stream normalization, seed 0,
  batch 8, and episodic-uniform sampling.
- ImageNet ResNet18, learning rates 1e-5, weight decay 1e-4, gradient clip 1.
- Objective: action L1 + 10 KL; zero latent for validation and deployment.
- Maximum 20,000 sampling epochs; five updates per epoch.
- Validate/checkpoint every 250 updates. Action-only early stopping:
  minimum 3000 epochs, patience 20 validations, relative improvement 0.001.

## Fixed observation anchors

Selecting one camera can otherwise admit anchors that the two-camera reader
excluded. `freeze_real_robot_anchors.py` recreates the original reference
configuration's valid grid indices, validates source fingerprints, and writes
an immutable selection file. Training applies this selection before constructing
its sampler. It fails if any frozen anchor is no longer valid.

The new reader only loads selected camera timestamps and RGB. Constructing the
reference selection reads both cameras' timestamps and image metadata, but not
their RGB pixels. Existing datasets and checkpoints keep their default two-camera
behavior when no camera selection or frozen anchor file is supplied.

`run_config.anchor_selection` records the selection hash, reference configuration,
and counts. Resume requires the same selection. `validation_indices.json` must
have the same 2505 observations and digest as the reference run. The launcher's
train phase verifies the full-network test's source identities, normalization,
split, training counts, and validation digest against the reference.

## Run on the 4090

Activate the forceact environment through the launcher. Set a dedicated output
directory, then execute test and train in sequence:

```bash
export FORCEACT_OUTPUT_ROOT=/path/to/a/new/experiment
export CUDA_VISIBLE_DEVICES=0
bash scripts/training/train_x14y08_act_d455_ah100.sh test
bash scripts/training/train_x14y08_act_d455_ah100.sh train
bash scripts/training/train_x14y08_act_d455_ah100.sh monitor --watch --interval 5
```

Optional environment settings: `FORCEACT_CONDA_SH`, `FORCEACT_DATA_ROOT`, and
`FORCEACT_REFERENCE_RUN_DIR`. The default reference is archived model 24,
the original two-camera ACT chunk-100 run. Test runs the full network for two
updates and resumes it for a third, with full held-out validation.

## Verification

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python -m pytest \
  tests/test_real_robot_single_camera.py tests/test_real_robot_data.py \
  tests/test_real_robot_training.py tests/test_real_robot_model_contract.py \
  tests/test_real_robot_cli.py -q
```

The tests cover missing unused camera data, selected camera validation, fixed
anchor identity/counts, rejection of invalid anchors, source identity, selection
serialization, and single-camera checkpoint/resume. After training, compare both
models on the same first step, first 10 steps, and full 100-step action metrics.
