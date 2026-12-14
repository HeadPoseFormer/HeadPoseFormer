# Adapted baselines

Three published predictors were re-implemented for this task: head orientation only, quaternions at 100 Hz in,
the next 20 orientations (200 ms) out. The originals use other inputs (full-body poses, IMU, translation or SLAM
covariance) and other horizons, so these are **architectural adaptations, not numerical reproductions** of the
original papers. All three share one training script (`train/train_<name>.py`), the same user-disjoint split as
every other model, the geodesic challenge loss with an auxiliary all-horizon term (weight 0.25), AdamW with a
cosine schedule, and the same ONNX export.

## QuaterNet (`train/train_quaternet.py`)

Pavllo et al., BMVC 2018; IJCV 2020 (arXiv:1901.07677).

* Kept: a two-layer GRU velocity model that composes predictions by quaternion products and feeds each
  prediction back as the next input.
* Changed: one head joint instead of a full skeleton; 128 hidden units instead of 1,000; inputs relative to the
  last pose; 100 Hz with 20 outputs; geodesic loss instead of the full-body losses.
* Scheduled sampling (teacher forcing decaying from 0.5) is used only in training; evaluation is free-running.

## MOUNT (`train/train_mount.py`)

Chen et al., IEEE TVCG 30(7), 2024, doi:10.1109/TVCG.2022.3228807.

* Kept: motion-pattern encoders, skips from recent values, and separate decoders for the relative pose and its
  log-variance.
* Changed: angular motion derived from the quaternions replaces the unavailable IMU branch; the measured SLAM
  covariance and the temporal smoothing are omitted.
* Uncertainty is trained with a tangent-space Gaussian negative log-likelihood (weight 0.01) next to the
  geodesic loss; it is never used as an oracle gate.

## Controlled residual learning (`train/train_controlled_residual.py`)

Yoon et al., IEEE ICCE 2022, doi:10.1109/ICCE53296.2022.9730327.

* Kept: three stacked LSTMs encoding four blocks of the history; an observed historical forecast error controls
  a residual angular velocity at each future horizon and axis.
* Changed: no raw IMU or translation; angular motion is derived from the quaternions. The historical candidate
  is ungated, which avoids a recursive gate.
* `--gate adaptive|fixed|off` selects the gating ablation; `scripts/reproduce_paper.sh` uses the default (`adaptive`).

## Running and packaging

```bash
python train/train_quaternet.py --self-test                      # fast unit checks
python train/train_quaternet.py --data <corpus> --smoke          # tiny end-to-end run
python train/train_quaternet.py --data <corpus> --seed 0 --test --export --out runs/quaternet
python scripts/package_adaptations.py runs/quaternet             # adds model_fp32.onnx + metrics.json
```

`scripts/package_adaptations.py` makes these runs readable by `evaluate/compare_all.py`. It counts MACs with the
same forward-hook rule as the other training scripts. The packaging step used for the paper was not kept; its
MAC values in Table 1 differ from this counter by less than 0.4 %. Parameter counts match Table 1 exactly.
