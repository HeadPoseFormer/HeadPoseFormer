"""Tests for the released model (run with `pytest`). Needs model/requirements.txt; the checkpoint test also needs
torch, h5py and pandas and is skipped without them. No data or GPU needed."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "demo"))
from run_inference import load_model, predict  # noqa: E402
from predict_demo import angle_deg, axis_angle, constant_velocity, qmul, synthetic_head_motion  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return load_model(str(ROOT / "model"))


@pytest.fixture(scope="module")
def stream():
    return synthetic_head_motion(20.0, seed=1)


def contexts(stream, n=8):
    starts = np.linspace(0, len(stream) - 400, n).astype(int)
    return [stream[s:s + 400] for s in starts]


def test_output_shape_dtype_and_unit_norm(model, stream):
    for ctx in contexts(stream):
        out = predict(model, ctx)
        assert out.shape == (20, 4) and out.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)


def test_sample_input(model):
    out = predict(model, np.load(ROOT / "model" / "sample_input.npy"))
    assert out.shape == (20, 4) and np.isfinite(out).all()


def test_stateless_and_deterministic(model, stream):
    a, b = contexts(stream, 2)
    first = predict(model, a)
    predict(model, b)                                    # an unrelated call in between changes nothing
    np.testing.assert_array_equal(first, predict(model, a))


def test_input_not_modified_and_batch_axis_accepted(model, stream):
    ctx = stream[:400].copy()
    before = ctx.copy()
    np.testing.assert_allclose(predict(model, ctx[None]), predict(model, ctx), atol=1e-7)
    np.testing.assert_array_equal(ctx, before)


def test_wrong_shape_rejected(model):
    with pytest.raises(ValueError):
        predict(model, np.zeros((399, 4), np.float32))


def test_only_last_100_samples_used(model, stream):
    ctx = stream[:400].copy()
    scrambled = ctx.copy()
    scrambled[:300] = ctx[:300][::-1]                     # older history is ignored (context 100)
    np.testing.assert_allclose(predict(model, scrambled), predict(model, ctx), atol=1e-6)


def test_heading_equivariance(model, stream):
    """The input features are heading-invariant, so turning the whole context about the vertical (y) axis
    turns the forecast by the same rotation."""
    for yaw in (0.7, -2.1, np.pi):
        r = axis_angle(np.array(yaw), [0, 1, 0]).astype(np.float32)
        for ctx in contexts(stream, 4):
            turned = predict(model, qmul(r, ctx).astype(np.float32))
            expected = qmul(r, predict(model, ctx))
            assert angle_deg(turned, expected).max() < 0.01


def test_beats_constant_velocity_on_synthetic_motion(model, stream):
    idx = range(400, len(stream) - 20, 5)
    hpf = [angle_deg(predict(model, stream[t - 400:t])[-1], stream[t + 19]) for t in idx]
    cv = [angle_deg(constant_velocity(stream[t - 400:t])[-1], stream[t + 19]) for t in idx]
    assert np.mean(hpf) < 0.9 * np.mean(cv)


def test_checkpoint_matches_onnx(model, stream):
    torch = pytest.importorskip("torch")
    pytest.importorskip("h5py")
    pytest.importorskip("pandas")
    path = ROOT / "train" / "train_transformer.py"
    spec = importlib.util.spec_from_file_location("train_transformer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net = module.TransformerModel(100)
    net.load_state_dict(torch.load(ROOT / "model" / "weights" / "headposeformer.pt", map_location="cpu"))
    net.eval()
    for ctx in contexts(stream, 4):
        with torch.no_grad():
            ref = net(torch.from_numpy(ctx)[None]).numpy()[0]
        assert angle_deg(ref, predict(model, ctx)).max() < 1e-3
