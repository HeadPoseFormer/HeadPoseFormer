#!/usr/bin/env bash
# Reproduce every trained model, table and figure of the paper, from the repository root:
#
#     DATA=data/processed/corpus bash scripts/reproduce_paper.sh
#
# DATA is the corpus folder that contains users/ (built by data_pipeline/build_corpus_full.py).
# Each block below is one row of Table 1 or Table 2. Run folders land in runs/<name>; the folder names
# matter, because evaluate/compare_all.py uses them to label variants (e.g. "GRU [gru_aux]").
#
# Settings marked [saved] come from the run's saved config.json. Settings marked [reconstructed] come from the
# paper and the script defaults (the original configs were not kept); every model's architecture is verified
# against Table 1 by scripts/verify_architectures.py. See docs/REPRODUCE.md.
#
# Training needs a CUDA GPU for reasonable run times; all scripts also run on CPU.
set -euo pipefail

DATA=${DATA:-data/processed/corpus}
TEAM=${TEAM:-HeadVane}
COMMON=(--data "$DATA" --team "$TEAM" --seed 0)
LONG=(--steps 40000 --aux 0.1 --eval-every 1000 --patience 8 --min-delta 0.002)

# 0. sanity check: every architecture matches Table 1 (seconds, no data needed)
python scripts/verify_architectures.py

# 1. HeadPoseFormer, the submitted model                                          [saved]
python train/train_transformer.py "${COMMON[@]}" "${LONG[@]}" --out runs/transformer_40k

# 2. HeadPoseFormer, initial run (Table 2)                                        [reconstructed]
python train/train_transformer.py "${COMMON[@]}" --aux 0.1 --out runs/transformer

# 3. HeadPoseFormer-200: 200-sample context, four blocks (Table 2)               [architecture verified; schedule reconstructed]
python train/train_transformer.py "${COMMON[@]}" "${LONG[@]}" --context 200 --blocks 4 --out runs/transformer_best

# 4. HeadPoseFormer-200 on raw quaternions (representation ablation)             [architecture verified; schedule reconstructed]
python train/train_transformer.py "${COMMON[@]}" "${LONG[@]}" --context 200 --blocks 4 --features raw --out runs/transformer_raw

# 5. sequence baselines with endpoint-only loss (all four score 2.787 deg at 100 ms, so aux = 0)   [reconstructed]
for m in gru lstm tcn ssm; do
    python train/train_seq.py --model "$m" "${COMMON[@]}" --out "runs/$m"
done

# 6. GRU variants (Table 2)                                                       [reconstructed]
python train/train_seq.py --model gru "${COMMON[@]}" --aux 0.1 --out runs/gru_aux
python train/train_seq.py --model gru "${COMMON[@]}" --aux 0.1 --features raw --out runs/gru_raw
python train/train_seq.py --model gru "${COMMON[@]}" --aux 0.1 --hidden 128 --out runs/gru128_aux
python train/train_seq.py --model gru "${COMMON[@]}" --aux 0.1 --hidden 128 --context 200 --out runs/gru128_aux_context_200

# 7. KalmanNet                                                                    [script defaults]
python train/train_kalmannet.py "${COMMON[@]}" --out runs/kalmannet

# 8. large transformer (GRT-style), model-size experiment                         [script defaults]
python train/train_posegrt.py "${COMMON[@]}" --out runs/posegrt

# 9. orientation-only adaptations of published predictors, then package them for the comparison   [script defaults]
for m in quaternet mount controlled_residual; do
    python "train/train_$m.py" --data "$DATA" --seed 0 --test --export --out "runs/$m"
done
python scripts/package_adaptations.py runs/quaternet runs/mount runs/controlled_residual

# 10. one fair comparison on every test window (Table 1, bootstrap, regimes, predictability, horizons)
python evaluate/compare_all.py --out results/comparison_rerun

# 11. paper figures 2-5 from the new comparison
python evaluate/make_paper_figures.py --comparison results/comparison_rerun --out results/figures_rerun
