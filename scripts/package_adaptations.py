#!/usr/bin/env python
"""package_adaptations.py — make a QuaterNet / MOUNT / controlled-residual run readable by evaluate/compare_all.py.

    python scripts/package_adaptations.py runs/quaternet runs/mount runs/controlled_residual

The three paper adaptations (train/train_quaternet.py, train_mount.py, train_controlled_residual.py) write
`model.onnx` and a provenance `config.json`. compare_all.py expects every run folder to hold
`model_fp32.onnx` and a `metrics.json` with the model name, parameter count and MACs per forecast. This script
adds those two files (and a top-level "context" entry in config.json); it never changes the trained model.

MACs are counted with the same forward-hook rule as the other training scripts (Linear, Conv1d, GRU/LSTM and
their cells). The original packaging step for the paper was not kept; its MAC values in Table 1 differ from this
counter by less than 0.4 % (QuaterNet 17.75 M vs 17.74 M, MOUNT 20.37 M vs 20.41 M, controlled residual
2.09 M vs 2.09 M). Parameter counts are exact.
"""
import argparse
import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = {"quaternet": ("train_quaternet", "QuaterNet"),
           "mount": ("train_mount", "MOUNT"),
           "controlled_residual": ("train_controlled_residual", "ControlledResidual")}


def load(name):
    path = ROOT / "train" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, [str(path)]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.argv = argv
    return module


def count_macs(model):
    """MACs of one forecast from a [1, 400, 4] context, counted with forward hooks."""
    total = [0]

    def linear(m, i, o):
        total[0] += m.in_features * m.out_features * (o.numel() // o.shape[-1])

    def conv(m, i, o):
        total[0] += (m.in_channels // m.groups) * m.out_channels * m.kernel_size[0] * o.shape[-1]

    def rnn(m, i, o):
        x = i[0]
        steps = 1 if x.dim() == 2 else (x.shape[1] if m.batch_first else x.shape[0])
        gates = 3 if isinstance(m, nn.GRU) else 4
        for layer in range(m.num_layers):
            n_in = m.input_size if layer == 0 else m.hidden_size
            total[0] += steps * gates * m.hidden_size * (n_in + m.hidden_size)

    def cell(m, i, o):
        gates = 3 if isinstance(m, nn.GRUCell) else 4
        total[0] += gates * m.hidden_size * (m.input_size + m.hidden_size)

    hooks = []
    for module in model.modules():
        if isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear))
        elif isinstance(module, nn.Conv1d):
            hooks.append(module.register_forward_hook(conv))
        elif isinstance(module, (nn.GRU, nn.LSTM)):
            hooks.append(module.register_forward_hook(rnn))
        elif isinstance(module, (nn.GRUCell, nn.LSTMCell)):
            hooks.append(module.register_forward_hook(cell))
    q = torch.zeros(1, 400, 4)
    q[..., 0] = 1.0
    with torch.no_grad():
        model.eval()(q)
    for h in hooks:
        h.remove()
    return total[0]


def package(run):
    run = Path(run)
    if run.name not in SCRIPTS:
        raise SystemExit(f"{run}: folder name must be one of {sorted(SCRIPTS)}")
    script, name = SCRIPTS[run.name]
    cfg_path = run / "config.json"
    cfg = json.loads(cfg_path.read_text())
    args = types.SimpleNamespace(**cfg["args"])
    model = load(script).PaperModel(args)
    params = sum(p.numel() for p in model.parameters())
    if "parameters" in cfg and cfg["parameters"] != params:
        raise SystemExit(f"{run}: rebuilt model has {params:,} parameters, run recorded {cfg['parameters']:,}")
    onnx_path = run / "model.onnx"
    if not onnx_path.exists():
        raise SystemExit(f"{run}: no model.onnx (train with --export)")
    shutil.copy2(onnx_path, run / "model_fp32.onnx")
    metrics = {"model": name, "efficiency": {"parameters": params, "macs_per_call": count_macs(model)},
               "note": "written by scripts/package_adaptations.py"}
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))
    cfg.setdefault("context", cfg["args"]["context"])
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"{run}: {name}, {params:,} parameters, {metrics['efficiency']['macs_per_call']:,} MACs per forecast")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders named quaternet, mount or controlled_residual")
    for r in ap.parse_args().runs:
        package(r)
