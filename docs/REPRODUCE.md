# Reproducing the paper

Everything below runs from the repository root. `scripts/reproduce_paper.sh` runs all of it in order.

```bash
pip install -r requirements.txt
DATA=data/processed/corpus bash scripts/reproduce_paper.sh
```

## 1. Data

Build the corpus as described in [`DATA.md`](DATA.md). Every training script takes the corpus folder that
contains `users/` with `--data` (for example `--data data/processed/corpus`).

## 2. Training runs

Seventeen trained runs appear in the paper. The run folder name matters: `evaluate/compare_all.py` uses it to
label variants (for example `GRU [gru_aux]`).

| Paper name | Run folder | Command (add `--data <corpus> --seed 0`) | Settings |
|---|---|---|---|
| HeadPoseFormer (submitted) | `transformer_40k` | `train/train_transformer.py --steps 40000 --aux 0.1 --eval-every 1000 --patience 8 --min-delta 0.002` | saved |
| HeadPoseFormer, initial run | `transformer` | `train/train_transformer.py --aux 0.1` | reconstructed |
| HeadPoseFormer-200 | `transformer_best` | as submitted, plus `--context 200 --blocks 4` | architecture verified, schedule reconstructed |
| HeadPoseFormer-200 (raw) | `transformer_raw` | as HeadPoseFormer-200, plus `--features raw` | architecture verified, schedule reconstructed |
| GRU, LSTM, TCN, SSM | `gru`, `lstm`, `tcn`, `ssm` | `train/train_seq.py --model <name>` | reconstructed |
| GRU, auxiliary loss | `gru_aux` | `train/train_seq.py --model gru --aux 0.1` | reconstructed |
| GRU (raw input) | `gru_raw` | `train/train_seq.py --model gru --aux 0.1 --features raw` | reconstructed |
| GRU-128 | `gru128_aux` | `train/train_seq.py --model gru --aux 0.1 --hidden 128` | reconstructed |
| GRU-128-200 | `gru128_aux_context_200` | `train/train_seq.py --model gru --aux 0.1 --hidden 128 --context 200` | reconstructed |
| KalmanNet | `kalmannet` | `train/train_kalmannet.py` | script defaults |
| Large transformer (GRT-style) | `posegrt` | `train/train_posegrt.py` | script defaults |
| QuaterNet (adapted) | `quaternet` | `train/train_quaternet.py --test --export` | script defaults |
| MOUNT (adapted) | `mount` | `train/train_mount.py --test --export` | script defaults |
| Controlled residual (adapted) | `controlled_residual` | `train/train_controlled_residual.py --test --export` | script defaults |

After training the three adapted predictors, run
`python scripts/package_adaptations.py runs/quaternet runs/mount runs/controlled_residual` so that the comparison
can read them (see [`adaptations.md`](adaptations.md)).

Every training script has a `--smoke` option for a short end-to-end check before a full run. KalmanNet's
smoke run (30 steps, with the learning rate reaching its peak within three steps) can diverge to NaN, because
a small change in its gain network gives a large Kalman gain; the full run warms up over 400 of 4,000 steps.

### What "saved", "verified" and "reconstructed" mean

* **Saved.** The submitted model's full configuration was kept (`model/weights/config.json`), and its checkpoint
  and ONNX graph are in `model/`. The released checkpoint reproduces the released ONNX outputs to within
  6 × 10⁻⁸.
* **Architecture verified.** The configuration files of the other runs were not kept. Instead, every model is
  rebuilt from the command above and its parameter count and MACs per forecast are compared with Table 1:
  `python scripts/verify_architectures.py`. All 17 runs match. MACs are not checked for the three adapted
  predictors, whose training scripts have no MAC counter.
* **Reconstructed.** Training-schedule settings (steps, learning rate, auxiliary-loss weight) do not change a
  model's size, so they cannot be verified that way. They come from the paper and from each script's defaults,
  and the results support them: GRU, LSTM, TCN and SSM all score exactly 2.787° at 100 ms, which only happens
  with endpoint-only training (auxiliary weight 0), while the GRU variants and the initial HeadPoseFormer run
  score below that, so they used the auxiliary loss. Retraining with reconstructed schedules may land slightly
  away from the reported numbers.

## 3. Comparison

```bash
python evaluate/compare_all.py --out results/comparison_rerun
```

The script scores every `runs/*` folder that holds `model_fp32.onnx` and `metrics.json`, plus the
last-orientation, constant-velocity and damped-velocity baselines, on the same test windows, through each run's
ONNX graph on one CPU thread. By default it uses every test window, as in the paper; `--max-windows N` gives a
quicker check. It writes:

| file | content | in the paper |
|---|---|---|
| `comparison.csv` | error at 200 ms and 100 ms, median and p95, parameters, MACs, latency, context | Table 1, Table 2, Figure 2 |
| `bootstrap.csv` | per-user bootstrap 95 % intervals (1,000 resamples) for paired differences | Sections 5 and 5.1 |
| `by_regime.csv` | error at 200 ms by head speed at prediction time | Figure 4, Section 6.1 |
| `by_predictability.csv` | error by recent-trajectory entropy class | Figure 5, Section 6.1 |
| `per_horizon.csv` | mean error at each of the 20 predicted samples | Figure 3 |

The paper's files are in `results/comparison/`. Row names there are the code names (see "Names used in the
code" in the main README).

Test users are fixed by the user-ID hash, so a rebuilt corpus gives the same 1,330 test users. The exact windows
within each user depend on the cache built by the first training run (files are read in parallel), so a rebuilt
cache can differ slightly from the paper's 46,474 windows; comparisons between models on one cache remain fair.
Latency depends on the machine, so compare models measured on the same machine only.

## 4. Figures

```bash
python evaluate/make_paper_figures.py --comparison results/comparison_rerun --out results/figures_rerun
```

Run on `results/comparison/`, this reproduces Figures 2–5 of the paper exactly. Figure 1
(`results/figures/fig_architecture.pdf`) is a drawing.
