# Model card: HeadPoseFormer

Predicts the next 20 head orientations (200 ms at 100 Hz) from the last 400 (4 s), for users not seen in
training, without fine-tuning. Submitted to the 9th ABC Challenge as *HeadFormer* by team *HeadVane*.

Try it without installing anything: the [project page](https://headposeformer.github.io) runs this model in the browser.

## Interface

| item | value |
|---|---|
| file | `model_fp32.onnx` (ONNX opset 17) |
| input | `context`, float32 `[1, 400, 4]`: unit quaternions (w, x, y, z), oldest first, 100 Hz |
| output | `prediction`, float32 `[1, 20, 4]`: the next 20 orientations (w, x, y, z), 10 ms apart, unit-normalised |
| samples actually read | the newest 100 of the 400 (1 s) |
| state | none: every call is independent, nothing to reset between sessions or users |
| Python API | `run_inference.py`: `load_model(model_dir)`, `predict(model, context)` |

## Architecture

1. **Heading-invariant features (10 per step, 99 steps).** Head-frame angular velocity from consecutive
   quaternions, ω ≈ 2·Δw·Δv·f_s (unchanged by quaternion sign flips), the world "up" direction seen from the
   head (tilt), speed |ω| and angular acceleration Δω; per-step LayerNorm.
2. **Tokens.** The newest 95 steps form 19 non-overlapping 50 ms patch tokens (Conv1d, kernel = stride = 5,
   width 64) with learned recency embeddings; the oldest 4 steps are dropped. A readout token is built from the
   newest step.
3. **Encoder.** Three pre-norm transformer blocks, 4 heads, feed-forward 64→128→64 with GELU. Attention is
   written as explicit MatMul + Softmax, so the graph has no fused kernels and no recurrence.
4. **Forecast.** q̂(t+h) = q(t) ⊗ Exp(g_h·ω_t + 0.1·c_h), h = 1…20: a learned per-horizon gain g_h on the latest
   angular velocity plus a correction c_h from the readout token (Linear 64→128, GELU, Linear 128→60). The last
   layer is zero-initialised, so training starts from a velocity extrapolator.

| item | value |
|---|---|
| trainable parameters | 121,892 (0.49 MB in float32) |
| MACs per forecast | 2,202,344 |
| ONNX operators | Add, Concat, Constant, ConstantOfShape, Conv, Div, Equal, Erf, Expand, Gather, Gemm, LayerNormalization, MatMul, Mul, Pow, ReduceL2, ReduceSum, Reshape, ScatterND, Slice, Softmax, Split, Sqrt, Squeeze, Sub, Transpose, Unsqueeze, Where |
| PyTorch ↔ ONNX difference | ≤ 1.2 × 10⁻⁷ on checked inputs |

## Training

* **Data:** BOXRR-23 (Nair et al., IEEE TVCG 2024), filtered with the challenge rules and preprocessed by
  `data_pipeline/` (startup trimming, sampling-rate and motion filters, unit quaternions, hemisphere
  alignment, gaps longer than 100 ms split rather than interpolated, SLERP to 100 Hz).
* **Split:** by a SHA-256 hash of the user ID, 80/10/10: 10,677 training users, 1,357 validation users
  (checkpoint selection) and 1,330 test users (reported once). No user is in two splits.
* **Objective:** mean geodesic error at the 20th sample + 0.1 × mean over all 20 horizons, computed as
  2·atan2(‖v‖, |w|) of the relative error quaternion.
* **Optimisation:** AdamW, one-cycle schedule with peak learning rate 10⁻³, batch 256, gradient clipping 1.0,
  up to 40,000 steps, validation every 1,000 steps with patience 8; the best validation checkpoint is kept.
  Seed 0, PyTorch 2.11.0 with CUDA. The full configuration is in `weights/config.json`.

## Results

Held-out test users, 46,474 windows, all models scored through their ONNX graphs on the same windows:

| model | mean error @200 ms (°) | median (°) | p95 (°) |
|---|---:|---:|---:|
| constant velocity | 7.479 | 5.710 | 19.19 |
| last orientation | 6.618 | 5.094 | 16.82 |
| damped velocity (β = 0.9) | 5.584 | 4.372 | 13.95 |
| **HeadPoseFormer** | **4.517** | **3.608** | **11.09** |

* **Latency:** 0.246 ms per forecast (median, ONNX Runtime, one desktop CPU thread). Timings on other machines
  ranged from 0.23 to 0.30 ms; compare models on one machine only.
* **Official challenge evaluation:** 4.65° on the organisers' hidden real-world test set (outside BOXRR-23),
  1.2 ms per window on a Qualcomm NPU; second overall, joint first for innovation.

## Limitations

* Trained on Beat Saber sessions only; other applications may move differently.
* Largest errors are at motion onsets and abrupt reversals: nothing in the past second announces a movement
  that has not started.
* Assumes clean, uniformly sampled 100 Hz input; gaps or duplicated samples look like sudden velocity changes.
* Users are identified by account, so one person with several accounts could appear in two splits.

## License

CC BY-NC-SA 4.0, following the BOXRR-23 license and data use agreement; see [`LICENSE.md`](LICENSE.md).
