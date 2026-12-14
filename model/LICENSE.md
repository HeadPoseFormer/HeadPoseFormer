# License for the trained model

The trained model files in this folder (`model_fp32.onnx` and `weights/headposeformer.pt`)
are licensed under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International** license
(CC BY-NC-SA 4.0): <https://creativecommons.org/licenses/by-nc-sa/4.0/>.

They were trained on data derived from the Berkeley Open Extended Reality Recordings 2023 (BOXRR-23)
dataset (Nair et al., IEEE TVCG 2024, doi:10.25350/B5NP4V), which is licensed under CC BY-NC-SA 4.0 and an
ethical data use agreement. Any use of these weights must respect both. In particular, do not use them in
attempts to identify the people whose motion was recorded.

Attribution: Peshin, Yanamandra Seetharaman, Namboodiri and Jain, "HeadPoseFormer: A Compact Motion-Token
Transformer for Low-Latency Head-Pose Prediction on XR Edge Devices", IJABC, 2026.

The inference script `run_inference.py` is code and is covered by the MIT license in the repository root.
