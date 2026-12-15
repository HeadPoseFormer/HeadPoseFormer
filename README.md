# HeadPoseFormer

<p align="center">
  <a href="https://headposeformer.github.io"><img src="https://img.shields.io/badge/%E2%96%B6%20Interactive%20project%20page-headposeformer.github.io-d64541?style=for-the-badge" alt="Interactive project page: headposeformer.github.io"></a>
</p>

[![CI](https://github.com/HeadPoseFormer/HeadPoseFormer/actions/workflows/ci.yml/badge.svg)](https://github.com/HeadPoseFormer/HeadPoseFormer/actions/workflows/ci.yml)
[![9th ABC Challenge](https://img.shields.io/badge/9th_ABC_Challenge-2nd_overall_%C2%B7_joint_1st_for_innovation-d64541)](#results)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](requirements.txt)
[![ONNX](https://img.shields.io/badge/ONNX-opset_17-005CED?logo=onnx&logoColor=white)](model/model_fp32.onnx)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![Weights: CC BY-NC-SA 4.0](https://img.shields.io/badge/weights-CC_BY--NC--SA_4.0-lightgrey)](model/LICENSE.md)

**A Compact Motion-Token Transformer for Low-Latency Head-Pose Prediction on XR Edge Devices**

Chaitanya Peshin\*, Upendra Yanamandra Seetharaman\*, Aakash Namboodiri, Devansh Jain
Carnegie Mellon University · \*equal contribution · Team HeadVane

*International Journal of Activity and Behavior Computing (IJABC), 9th ABC Challenge.*
**[Project page](https://headposeformer.github.io)** · Paper and arXiv links will be added on publication.

<p align="center">
  <a href="https://headposeformer.github.io">
    <img src="docs/images/website.png" width="900" alt="The HeadPoseFormer project page: a 3D head wearing a headset, with the model's 200 ms forecast running live in the browser. Click to open.">
  </a>
  <br>
  <sub><b><a href="https://headposeformer.github.io">headposeformer.github.io</a></b>: the released model runs live in your browser. Watch it forecast, steer the head yourself, and step through every stage of the architecture.</sub>
</p>

---

Extended-reality (XR) headsets render each frame for a head pose that is already out of date by the time
it is displayed. HeadPoseFormer predicts where the head will point **200 ms ahead**, for users it has never
seen, using a model small enough for an XR edge device.

* **Accurate:** 4.52° mean error at 200 ms on 1,330 held-out BOXRR-23 users, 19.1 % below tuned damped
  velocity and 39.6 % below constant velocity.
* **Small and fast:** 121,892 parameters, 2.2 M multiply–accumulates and 0.246 ms per forecast
  (one desktop CPU thread), as one stateless ONNX graph.
* **Validated on target hardware:** on the organisers' hidden real-world test set it scored 4.65° at 1.2 ms
  per window on a Qualcomm NPU, ranking **second overall** and **joint first for innovation** in the
  9th ABC Challenge.

![HeadPoseFormer architecture, stage by stage](docs/images/architecture.gif)

<sub>Still version: [`docs/images/architecture.png`](docs/images/architecture.png) (vector: [`results/figures/fig_architecture.pdf`](results/figures/fig_architecture.pdf)).</sub>

**How it works.** The model reads the newest 100 of the 400 provided orientations (1 s at 100 Hz) and turns
them into ten heading-invariant features per step: head-frame angular velocity, tilt relative to gravity,
speed and angular acceleration. A strided convolution groups these into 19 tokens of 50 ms, plus one readout
token for the newest step. Three small transformer blocks encode the 20 tokens, and the readout predicts a
residual correction to a learned velocity extrapolation:
`q̂(t+h) = q(t) ⊗ Exp(g_h·ω_t + 0.1·c_h)`, h = 1…20.

## Results

All models are scored through their exported ONNX graphs on the same 46,474 test windows from 1,330 users
that were never used for training or model selection. Error is the challenge metric: mean geodesic error of
the 20th predicted orientation. Latency is the median single-call ONNX Runtime time on one CPU thread.

| Model | Error @200 ms (°) | @100 ms (°) | p95 (°) | Params | MACs | ms |
|---|---:|---:|---:|---:|---:|---:|
| Last orientation | 6.618 | 3.777 | 16.82 | 0 | 0 | – |
| Constant velocity | 7.479 | 3.227 | 19.19 | 0 | 620 | – |
| Damped velocity | 5.584 | 2.771 | 13.95 | 2 | 680 | – |
| KalmanNet | 5.131 | 2.581 | 12.74 | 140k | 13.7M | 7.42 |
| QuaterNet (adapted) | 4.903 | 2.463 | 12.01 | 151k | 17.7M | 1.61 |
| Controlled residual (adapted) | 4.788 | 2.417 | 11.75 | 270k | 2.1M | 0.92 |
| TCN | 4.702 | 2.787 | 11.51 | 49k | 3.7M | 0.25 |
| SSM (S4D) | 4.688 | 2.787 | 11.52 | 34k | 2.1M | 0.40 |
| LSTM | 4.676 | 2.787 | 11.46 | 83k | 6.5M | 0.34 |
| GRU | 4.639 | 2.787 | 11.37 | 66k | 4.9M | 0.33 |
| MOUNT (adapted) | 4.598 | 2.250 | 11.26 | 294k | 20.4M | 0.82 |
| GRU-128-200 | 4.506 | 2.246 | 11.07 | 223k | 39.3M | 1.43 |
| **HeadPoseFormer** | **4.517** | **2.237** | **11.09** | **122k** | **2.2M** | **0.246** |
| Large transformer (GRT-style) | 4.413 | 2.203 | 10.75 | 1.34M | 78.2M | 2.11 |

The large transformer is a model-size experiment: it lowers error by 0.10° but needs 11× the parameters,
35.5× the MACs and 8.6× the latency.

![Accuracy versus latency](docs/images/tradeoff.png)

Full tables, bootstrap intervals and breakdowns by head speed, predictability and horizon are in
[`results/comparison/`](results/comparison).

## Quick start: run the trained model

```bash
pip install -r model/requirements.txt          # numpy + onnxruntime
cd model
python run_inference.py --model_dir . --input sample_input.npy --output prediction.npy
```

```python
from run_inference import load_model, predict
model = load_model("model")                     # loads model_fp32.onnx
prediction = predict(model, context)            # context: float32 [400, 4] (w, x, y, z), oldest first
                                                # prediction: float32 [20, 4], the next 20 orientations (10 ms apart)
```

The model is stateless (nothing is carried between calls) and runs offline. See the
[model card](model/MODEL_CARD.md) for details and limitations.

### See it forecast (no dataset needed)

The quickest way needs no install at all: **[open the project page](https://headposeformer.github.io)**, where
the same model runs in your browser. To run the demo locally instead:

```bash
pip install -r model/requirements.txt matplotlib
python demo/predict_demo.py                     # prints the errors and redraws the animation below
```

![HeadPoseFormer forecasting 200 ms ahead on synthetic head motion](docs/images/prediction_demo.gif)

The demo feeds the released ONNX model a stream of **synthetic** head motion (minimum-jerk head turns
between random targets, pauses, sway, drift and sensor noise) and forecasts 200 ms ahead at every 10 ms step.
On the default 60 s stream HeadPoseFormer's mean error at 200 ms is 4.6° against 5.8° for constant velocity.
These numbers are only a sanity check: the synthetic motion is not BOXRR-23 and is not used in the paper,
whose results are in the table above.

### Tested properties

`pytest tests` (run by CI on every push, CPU only, no data) checks that the released model:

* returns 20 unit quaternions for a `[400, 4]` context, is deterministic and keeps no state between calls;
* uses only the newest 100 samples of the context;
* is **heading-equivariant**: turning the whole context about the vertical axis turns the forecast by the
  same rotation (to within 0.01°), because every input feature is independent of where the user faces;
* matches the PyTorch checkpoint in [`model/weights/`](model/weights) to within 0.001°;
* beats constant velocity on synthetic head motion.

CI also rebuilds all 17 trained architectures and checks their parameter and MAC counts against Table 1
([`scripts/verify_architectures.py`](scripts/verify_architectures.py)).

## Repository layout

```
model/                     the trained HeadPoseFormer
  model_fp32.onnx            ONNX graph used in the paper and the challenge
  run_inference.py           load_model() / predict() and a command-line entry point
  weights/                   PyTorch checkpoint and its training configuration
demo/predict_demo.py       forecasts synthetic head motion and draws the animation above
tests/                     tests of the released model (run by CI)
data_pipeline/             builds the training corpus from BOXRR-23
train/                     one training script per model family in the paper
  train_transformer.py       HeadPoseFormer and its variants
  train_seq.py               GRU, LSTM, TCN and SSM baselines
  train_kalmannet.py         KalmanNet
  train_posegrt.py           large GRT-style transformer (model-size experiment)
  train_quaternet.py, train_mount.py, train_controlled_residual.py   adapted published predictors
evaluate/
  compare_all.py             scores every run on the same test windows (Table 1 and analyses)
  make_paper_figures.py      Figures 2–5
scripts/
  reproduce_paper.sh         every run, table and figure, in order
  verify_architectures.py    checks every trained model's size against Table 1
  package_adaptations.py     prepares the adapted-predictor runs for compare_all.py
results/                   the paper's result tables (comparison/) and figures (figures/)
docs/                      data, reproduction and adapted-baseline notes; images/ and the script that
                           animates the architecture figure (make_architecture_gif.py)
```

## Reproducing the paper

1. **Get the data.** Accept the BOXRR-23 license and data use agreement at
   <https://rdi.berkeley.edu/metaverse/boxrr-23/>, then build the corpus (≈ 4,595 h of head motion from
   13,364 users). The script reads the same snapshot that we used and applies the challenge filters:
   ```bash
   pip install -r requirements.txt
   python data_pipeline/build_corpus_full.py --workers 8
   ```
   Details: [`docs/DATA.md`](docs/DATA.md).
2. **Check the architectures** (seconds, no data needed). Every trained model in the paper is rebuilt and its
   size compared with Table 1:
   ```bash
   python scripts/verify_architectures.py
   ```
3. **Train, compare and plot:**
   ```bash
   DATA=data/processed/corpus bash scripts/reproduce_paper.sh
   ```

[`docs/REPRODUCE.md`](docs/REPRODUCE.md) lists every run with its settings and explains which settings were
saved and which were reconstructed.

## Names used in the code

The paper and the code were written at different times, so a few names differ:

| Paper | Code and result files |
|---|---|
| HeadPoseFormer | `Transformer`, run `transformer_40k`; submitted to the challenge as *HeadFormer* by team *HeadVane* |
| HeadPoseFormer, initial run | `Transformer`, run `transformer` |
| HeadPoseFormer-200 | `Transformer [transformer_best]` |
| HeadPoseFormer-200 (raw) | `Transformer [transformer_raw]` |
| GRU-128-200 | `GRU [gru128_aux_context_200]` |
| Large transformer (GRT-style) | `PoseGRT`, `train_posegrt.py` |
| Controlled residual (adapted) | `ControlledResidual [controlled_residual]` |

## License

* **Code:** MIT ([`LICENSE`](LICENSE)).
* **Trained model weights** in `model/`: CC BY-NC-SA 4.0 ([`model/LICENSE.md`](model/LICENSE.md)), because they
  are derived from BOXRR-23, which is licensed under CC BY-NC-SA 4.0 and an ethical data use agreement.
* **Data:** not redistributed here. Obtain BOXRR-23 from its authors and rebuild the corpus with
  `data_pipeline/`.

## Citation

```bibtex
@article{peshin2026headposeformer,
  title   = {{HeadPoseFormer}: A Compact Motion-Token Transformer for Low-Latency Head-Pose Prediction on {XR} Edge Devices},
  author  = {Peshin, Chaitanya and Yanamandra Seetharaman, Upendra and Namboodiri, Aakash and Jain, Devansh},
  journal = {International Journal of Activity and Behavior Computing},
  year    = {2026},
  note    = {9th ABC Challenge}
}
```

Project page: <https://headposeformer.github.io>

## Acknowledgments

We thank the organisers of the 9th ABC Challenge for the task, the hidden-test evaluation and the NPU
measurements, and the authors of BOXRR-23 (Nair et al., IEEE TVCG 2024) for the dataset.
