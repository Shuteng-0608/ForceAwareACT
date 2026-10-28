# Contact-zero: 4 x 50 ms history and future force

The two six-axis sensor experiments select either D455+D405 or only D455. Both
use the original 40/10/5 split, native valid anchors, batch 8, seed 0, pretrained
ResNet18, and ordinary six-channel force encoding with mean/max/last pooling.
Action prediction stays 100 x 10 ms (1 second). Neither experiment uses the
conditional prior for validation or deployment: contact latent is zero there,
while training keeps posterior sampling and the existing auxiliary prior match.

## Prediction and label times

- Historical force: four 50 ms bins ending at the observation anchor.
- Future force: four bins (t,t+50], (t+50,t+100], (t+100,t+150], (t+150,t+200] ms.
- Endpoint output `[B,4,6]`: targets at t+[50,100,150,200] ms (20 Hz).
- Interval output `[B,4,20,6]`: the first 15 slots of each bin have nominal
  300 Hz supervision; five extra capacity slots are masked. Missing source
  samples retain their original slots and masks. The complete future window
  has 60 nominal samples, covering the same 200 ms as the old 20 x 10 ms labels.
- Capacity padding is never treated as a zero target or exported prediction.
  Offline inference exports `[4,15,6]` and corresponding source-grid timestamps.
- Labels strictly exclude sources after the anchor+200 ms boundary.

The force heads use decoder action indices [0,5,10,15], corresponding to the
starts of the four 50 ms intervals. They do not use the first four consecutive
10 ms decoder positions. For the contact posterior, each encoded future-force
token is repeated over its five corresponding action starts. The posterior
still has CLS, qpos, and 100 action tokens (102 total). Force features cover
action indices 0..19; indices 20..99 carry action only. Padding is applied per
action after expansion. No future labels enter zero-latent inference.

## Compatibility and optimization

`future_force_interval_ms` and `future_force_max_samples_per_interval` are opt-in
data settings. `future_force_interval_duration_s` is recorded in model config.
Missing/None fields retain the old 10 ms behavior and checkpoint state shapes.
Canonical model metadata maps omitted values to the old action period.
Source traces and evaluation metadata record the actual future force duration;
resume refuses a changed sampling or model contract.

Loss weights remain action 1, endpoint 1, interval 0.5, KL 10, prior match 1.
Endpoint supervision has four positions instead of twenty; interval supervision
groups the same 60 nominal samples into four bins instead of twenty. Both losses
keep their existing valid-element/interval-balanced reductions. Their effective
training signals can change with grouping even though coefficients are fixed.

Maximum budget is 20,000 epochs; validate and save every 250 updates (50 epochs).
Multi-metric early stopping uses minimum 3000 epochs, patience 20 validations,
relative improvement 0.001, and stops only when all objectives stall. Separate
best action, force, moment and last checkpoints are preserved.

Set FORCEACT_CONDA_SH, FORCEACT_DATA_ROOT and a new FORCEACT_OUTPUT_ROOT, then run:

```bash
bash scripts/training/train_x14y08_contact_zero_future50ms.sh dual test
bash scripts/training/train_x14y08_contact_zero_future50ms.sh dual train
# On another free GPU, replace dual with d455 and use the same output root.
```

The tests in `tests/test_future_force_50ms.py` verify the 60-slot identity against
old labels, 50/100/150/200 ms endpoints, masks/strict boundaries, decoder feature
selection, posterior alignment, finite gradients, causal zero inference, output
timestamps, legacy serialization, and checkpoint resume identity.
