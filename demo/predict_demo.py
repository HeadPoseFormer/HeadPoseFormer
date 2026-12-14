#!/usr/bin/env python
"""predict_demo.py — watch HeadPoseFormer forecast head motion 200 ms ahead, with no dataset needed.

    pip install -r model/requirements.txt matplotlib
    python demo/predict_demo.py                      # prints the errors and writes docs/images/prediction_demo.gif
    python demo/predict_demo.py --seed 3 --no-gif    # errors only, on another synthetic stream

The head motion is synthetic: minimum-jerk head turns between random targets, with pauses, a slow sway,
drift and sensor noise, sampled at 100 Hz. It is not BOXRR-23 data and is not used anywhere in the paper; it
only lets anyone run the released ONNX model end to end. At every step the model gets the last 400
orientations (4 s) and returns the next 20 (200 ms); it is compared with constant-velocity extrapolation of
the last angular velocity.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from run_inference import load_model, predict  # noqa: E402

FS = 100                     # samples per second
CONTEXT, HORIZON = 400, 20   # 4 s in, 200 ms out
HPF_COLOR, CV_COLOR = "#d64541", "#3b75af"


# ---------------------------------------------------------------- quaternions (w, x, y, z), y is world up
def qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def qconj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def axis_angle(angle, axis):
    q = np.zeros(np.shape(angle) + (4,))
    q[..., 0] = np.cos(angle / 2)
    q[..., 1:] = np.sin(angle / 2)[..., None] * np.asarray(axis, dtype=float)
    return q


def log_q(q):
    q = q * np.where(q[..., :1] < 0, -1.0, 1.0)
    v = q[..., 1:]
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return 2 * np.arctan2(n, q[..., :1]) * v / np.maximum(n, 1e-12)


def exp_q(r):
    theta = np.linalg.norm(r, axis=-1, keepdims=True)
    return np.concatenate([np.cos(theta / 2), np.sin(theta / 2) * r / np.maximum(theta, 1e-12)], -1)


def angle_deg(a, b):
    """Geodesic angle between orientations, in degrees (atan2 form: accurate for tiny angles too)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    b = b * np.where(np.sum(a * b, -1, keepdims=True) < 0, -1.0, 1.0)
    return np.degrees(2 * np.arctan2(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1)))


def view_direction(q):
    """Yaw and pitch (degrees) of the head's forward axis, for plotting."""
    f = qmul(qmul(q, np.array([0.0, 0.0, 0.0, 1.0])), qconj(q))[..., 1:]
    return np.degrees(np.arctan2(f[..., 0], f[..., 2])), np.degrees(np.arcsin(np.clip(-f[..., 1], -1, 1)))


# ---------------------------------------------------------------- synthetic head motion
def synthetic_head_motion(seconds, seed):
    """[N, 4] float32 unit quaternions at 100 Hz."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    ang = np.zeros((n, 3))                                   # yaw, pitch, roll in radians
    cur, i = np.zeros(3), 0
    while i < n:
        hold = int(rng.uniform(0.15, 0.6) * FS)              # fixation
        ang[i:i + hold] = cur
        i += hold
        target = np.array([rng.uniform(-0.9, 0.9), rng.uniform(-0.35, 0.35), rng.uniform(-0.15, 0.15)])
        steps = int(max(0.18, 0.25 + 0.45 * np.linalg.norm(target - cur)) * FS)
        s = np.linspace(0, 1, steps)[:, None]
        turn = cur + (target - cur) * (10 * s**3 - 15 * s**4 + 6 * s**5)   # minimum-jerk head turn
        ang[i:i + steps] = turn[:max(0, min(steps, n - i))]
        i += steps
        cur = target
    t = np.arange(n) / FS
    ang += 0.03 * np.sin(2 * np.pi * 0.3 * t)[:, None] * np.array([1.0, 0.5, 0.2])   # slow sway
    ang += 0.2 * np.cumsum(rng.normal(0, 0.0008, (n, 3)), 0)                       # drift
    ang += rng.normal(0, 0.0005, (n, 3))                                           # sensor noise
    q = qmul(qmul(axis_angle(ang[:, 0], [0, 1, 0]), axis_angle(ang[:, 1], [1, 0, 0])), axis_angle(ang[:, 2], [0, 0, 1]))
    return q.astype(np.float32)


def constant_velocity(context):
    """Repeat the last per-step rotation for 20 steps."""
    step = log_q(qmul(qconj(context[-2]), context[-1]))
    return np.stack([qmul(context[-1], exp_q(step * h)) for h in range(1, HORIZON + 1)])


# ---------------------------------------------------------------- evaluation and animation
def evaluate(model, q, stride=1):
    """Forecasts and 200 ms errors at every `stride`-th step that has a full context and future."""
    ts = np.arange(CONTEXT, len(q) - HORIZON + 1, stride)
    hpf = np.stack([predict(model, q[t - CONTEXT:t]) for t in ts])
    cv = np.stack([constant_velocity(q[t - CONTEXT:t]) for t in ts])
    truth = np.stack([q[t:t + HORIZON] for t in ts])
    return ts, hpf, cv, angle_deg(hpf[:, -1], truth[:, -1]), angle_deg(cv[:, -1], truth[:, -1])


def make_gif(q, ts, hpf, cv, e_hpf, e_cv, path, start, seconds, speed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    yaw, pitch = view_direction(q.astype(np.float64))
    pick = np.where((ts >= start * FS) & (ts < (start + seconds) * FS))[0][::4]   # one frame per 40 ms of motion
    # fixed axes covering the clip, its past trails and every forecast drawn
    shown = np.arange(ts[pick[0]] - 50, ts[pick[-1]] + HORIZON)
    fy, fp = view_direction(np.concatenate([hpf[pick], cv[pick]]).reshape(-1, 4).astype(np.float64))
    xs, ys = np.concatenate([yaw[shown], fy]), np.concatenate([pitch[shown], fp])
    pad = 5
    lims = (xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad)
    window = slice(pick[0], pick[-1] + 1)
    emax = max(e_hpf[window].max(), e_cv[window].max()) * 1.1
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    frames = []
    for k in pick:
        t = ts[k]
        fig = plt.figure(figsize=(9.0, 3.6), dpi=100)
        ax = fig.add_axes([0.065, 0.25, 0.56, 0.6])
        ax.plot(yaw[t - 50:t], pitch[t - 50:t], color="0.7", lw=2, solid_capstyle="round", label="past 0.5 s")
        ax.plot(yaw[t - 1:t + HORIZON], pitch[t - 1:t + HORIZON], color="black", lw=2, ls=(0, (2, 1.5)), label="true next 200 ms")
        for pred, color, name in ((cv[k], CV_COLOR, "constant velocity"), (hpf[k], HPF_COLOR, "HeadPoseFormer")):
            py, pp = view_direction(np.concatenate([q[t - 1:t], pred]).astype(np.float64))
            ax.plot(py, pp, color=color, lw=2.4, label=name)
            ax.plot(py[-1], pp[-1], "o", color=color, ms=6)
        ax.plot(yaw[t + HORIZON - 1], pitch[t + HORIZON - 1], "o", mfc="white", mec="black", ms=7, mew=1.6)
        ax.plot(yaw[t - 1], pitch[t - 1], "o", color="0.35", ms=5)
        ax.set_xlim(lims[0], lims[1]); ax.set_ylim(lims[2], lims[3]); ax.set_aspect("equal", adjustable="box", anchor="C")
        ax.set_xlabel("yaw (°)"); ax.set_ylabel("pitch (°)")
        ax.set_title("where the head points", fontsize=10, color="0.25")
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=4,
                   frameon=False, fontsize=9, handlelength=1.8, columnspacing=1.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        bx = fig.add_axes([0.695, 0.25, 0.28, 0.6])
        seen = slice(pick[0], k + 1)
        secs = (ts[seen] - ts[pick[0]]) / FS
        bx.fill_between(secs, e_cv[seen], color=CV_COLOR, alpha=0.18, lw=0)
        bx.plot(secs, e_cv[seen], color=CV_COLOR, lw=1.4)
        bx.fill_between(secs, e_hpf[seen], color=HPF_COLOR, alpha=0.18, lw=0)
        bx.plot(secs, e_hpf[seen], color=HPF_COLOR, lw=1.6)
        bx.set_xlim(0, seconds); bx.set_ylim(0, emax)
        bx.set_xlabel("time (s)"); bx.set_ylabel("error at 200 ms (°)")
        bx.set_title(f"mean so far:  {e_hpf[seen].mean():.1f}°  vs  {e_cv[seen].mean():.1f}°", fontsize=10, color="0.25")
        for side in ("top", "right"):
            bx.spines[side].set_visible(False)
        fig.text(0.5, 0.93, "HeadPoseFormer forecasting head orientation 200 ms ahead", ha="center", fontsize=12.5,
                 weight="bold")
        fig.text(0.5, 0.012, f"Synthetic head motion, not BOXRR-23 data · played at {speed:g}× speed · demo/predict_demo.py",
                 ha="center", fontsize=8, color="0.45")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    palette = frames[-1].quantize(colors=128, method=Image.Quantize.FASTOCTREE)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [round(40 / speed)] * len(frames)
    durations[-1] = 2500
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print(f"wrote {path} ({Path(path).stat().st_size / 1024:.0f} KiB, {len(frames)} frames)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model_dir", default=str(ROOT / "model"))
    ap.add_argument("--seed", type=int, default=0, help="seed of the synthetic head motion")
    ap.add_argument("--seconds", type=float, default=60.0, help="length of the synthetic stream")
    ap.add_argument("--gif", default=str(ROOT / "docs" / "images" / "prediction_demo.gif"))
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--start", type=float, default=8.0, help="start of the animated clip (s)")
    ap.add_argument("--clip", type=float, default=6.0, help="length of the animated clip (s)")
    ap.add_argument("--speed", type=float, default=0.5, help="playback speed of the GIF")
    a = ap.parse_args()

    model = load_model(a.model_dir)
    q = synthetic_head_motion(a.seconds, a.seed)
    ts, hpf, cv, e_hpf, e_cv = evaluate(model, q)
    print(f"{len(ts)} forecasts on {a.seconds:g} s of synthetic head motion (seed {a.seed})")
    print(f"  mean angular error at 200 ms:  HeadPoseFormer {e_hpf.mean():.2f}°   constant velocity {e_cv.mean():.2f}°")
    print(f"  90th percentile:               HeadPoseFormer {np.percentile(e_hpf, 90):.2f}°   "
          f"constant velocity {np.percentile(e_cv, 90):.2f}°")
    if not a.no_gif:
        make_gif(q, ts, hpf, cv, e_hpf, e_cv, a.gif, a.start, a.clip, a.speed)


if __name__ == "__main__":
    main()
