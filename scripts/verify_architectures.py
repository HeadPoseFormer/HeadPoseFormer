#!/usr/bin/env python
"""verify_architectures.py — rebuild every trained model of the paper and check its size against Table 1.

    python scripts/verify_architectures.py

For each of the 17 trained runs, the model is built (untrained, on CPU) with exactly the settings listed in
scripts/reproduce_paper.sh, and its trainable-parameter count and MACs per forecast are compared with the
values in results/comparison/comparison.csv. No data, GPU or checkpoint is needed; it takes a few seconds.

Exit code 0 when every parameter count matches and every MAC count that the training script can compute
matches. The three paper adaptations (QuaterNet, MOUNT, controlled residual) have no MAC counter in their
training scripts, so only their parameter counts are checked here (see docs/REPRODUCE.md).
"""
import importlib.util
import sys
import types
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE = pd.read_csv(ROOT / "results" / "comparison" / "comparison.csv", index_col=0)


def load(name):
    """Import a training script as a module without running its main()."""
    path = ROOT / "train" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, [str(path)]
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.argv = argv
        sys.path.pop(0)
    return module


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    T, S = load("train_transformer"), load("train_seq")
    P, K = load("train_posegrt"), load("train_kalmannet")

    def adaptation(script):
        module = load(script)
        args = types.SimpleNamespace(context=100, hidden=128, gate="adaptive", loss="hybrid", nll_weight=0.01,
                                     teacher_forcing_start=0.5, aux=0.25)
        return lambda: module.PaperModel(args)

    # (paper name, row in comparison.csv, builder, MAC counter or None)
    checks = [
        ("HeadPoseFormer", "Transformer [transformer_40k]",
         lambda: T.TransformerModel(100), lambda m: T.count_macs(m, 100)),
        ("HeadPoseFormer (initial run)", "Transformer",
         lambda: T.TransformerModel(100), lambda m: T.count_macs(m, 100)),
        ("HeadPoseFormer-200", "Transformer [transformer_best]",
         lambda: T.TransformerModel(200, layers=4), lambda m: T.count_macs(m, 200)),
        ("HeadPoseFormer-200 (raw)", "Transformer [transformer_raw]",
         lambda: T.TransformerModel(200, layers=4, features="raw"), lambda m: T.count_macs(m, 200)),
        ("GRU", "GRU", lambda: S.MODELS["gru"](100), lambda m: S.count_macs(m, 100)),
        ("GRU, auxiliary loss", "GRU [gru_aux]", lambda: S.MODELS["gru"](100), lambda m: S.count_macs(m, 100)),
        ("GRU (raw input)", "GRU [gru_raw]",
         lambda: S.MODELS["gru"](100, features="raw"), lambda m: S.count_macs(m, 100)),
        ("GRU-128", "GRU [gru128_aux]", lambda: S.MODELS["gru"](100, hidden=128), lambda m: S.count_macs(m, 100)),
        ("GRU-128-200", "GRU [gru128_aux_context_200]",
         lambda: S.MODELS["gru"](200, hidden=128), lambda m: S.count_macs(m, 200)),
        ("LSTM", "LSTM", lambda: S.MODELS["lstm"](100), lambda m: S.count_macs(m, 100)),
        ("TCN", "TCN", lambda: S.MODELS["tcn"](100), lambda m: S.count_macs(m, 100)),
        ("SSM (S4D)", "SSM", lambda: S.MODELS["ssm"](100), lambda m: S.count_macs(m, 100)),
        ("Large transformer (GRT-style)", "PoseGRT",
         lambda: P.MODELS["posegrt"](200), lambda m: P.count_macs(m, 200)),
        # KalmanNet: MACs per streaming step x 100 context steps + forecast
        ("KalmanNet", "KalmanNet", lambda: K.KalmanNet(out_mult=40),
         lambda m: (lambda step, fc: step * 100 + fc)(*K.count_macs(m))),
        ("QuaterNet (adapt.)", "QuaterNet", adaptation("train_quaternet"), None),
        ("MOUNT (adapt.)", "MOUNT", adaptation("train_mount"), None),
        ("Ctrl. residual (adapt.)", "ControlledResidual [controlled_residual]",
         adaptation("train_controlled_residual"), None),
    ]

    failed = 0
    print(f"{'model':32s} {'params':>10s} {'table':>10s}   {'MACs':>11s} {'table':>11s}   result")
    for name, row, build, macs in checks:
        model = build().eval()
        want_p = int(TABLE.loc[row, "parameters"])
        want_m = int(TABLE.loc[row, "MACs per call"])
        got_p = n_params(model)
        got_m = macs(model) if macs else None
        ok = got_p == want_p and (got_m is None or got_m == want_m)
        failed += not ok
        shown_m = f"{got_m:>11,}" if got_m is not None else f"{'n/a':>11s}"
        print(f"{name:32s} {got_p:>10,} {want_p:>10,}   {shown_m} {want_m:>11,}   {'OK' if ok else 'MISMATCH'}")
    print(f"\n{len(checks) - failed}/{len(checks)} runs match Table 1.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
