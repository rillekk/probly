from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from probly_segbench.datasets.synthetic import SYNTHETIC_CATEGORIES, SyntheticPanopticDataset  # noqa: E402
from probly_segbench.methods.base import MethodError  # noqa: E402
from probly_segbench.methods.mc_dropout import MCDropoutMethod, probly_dropout_shielded  # noqa: E402
from probly_segbench.methods.native import NativeMethod  # noqa: E402
from probly_segbench.models.base import ModelCapabilities, SegmentationModelAdapter  # noqa: E402
from probly_segbench.models.toy import ToyMaskClassifierAdapter  # noqa: E402


@pytest.fixture
def adapter():
    a = ToyMaskClassifierAdapter()
    a.bind_categories(SYNTHETIC_CATEGORIES)
    a.load()
    return a


@pytest.fixture
def image():
    return SyntheticPanopticDataset(splits={"e": 2}).load("e_0001").image


class BlackBoxAdapter(SegmentationModelAdapter):
    name: ClassVar[str] = "blackbox"

    @property
    def capabilities(self):
        return ModelCapabilities(architecture="unknown")

    def bind_categories(self, categories):
        return []

    def load(self):
        pass

    def predict(self, image):
        raise NotImplementedError


def _state(adapter):
    return {k: v.clone() for k, v in adapter.module.state_dict().items()}


def test_native_scores(adapter, image):
    prediction = NativeMethod().predict(adapter, image, 0)
    for s in prediction.segments:
        assert s.confidence is not None
        assert s.uncertainty == pytest.approx(1 - s.confidence)
        assert "mean_pixel_entropy" in s.components
    assert prediction.pixel_uncertainty is not None
    assert "pixel_entropy" in prediction.pixel_uncertainty
    plain = NativeMethod(pixel_entropy=False).predict(adapter, image, 0)
    assert "mean_pixel_entropy" not in plain.segments[0].components
    assert plain.pixel_uncertainty is None


def test_mc_dropout_parameter_validation():
    with pytest.raises(MethodError):
        MCDropoutMethod(num_samples=1)
    with pytest.raises(MethodError):
        MCDropoutMethod(dropout_rate=1.5)
    with pytest.raises(MethodError):
        MCDropoutMethod(strategy="existing", dropout_rate=0.1)
    with pytest.raises(MethodError):
        MCDropoutMethod(primary_score="foo")


def test_mc_dropout_compatibility(adapter):
    assert MCDropoutMethod().check_compatibility(adapter).runnable
    blackbox = MCDropoutMethod().check_compatibility(BlackBoxAdapter())
    assert blackbox.status == "unsupported"
    assert MCDropoutMethod(target_modules=["other"]).check_compatibility(adapter).status == "unsupported"


def test_mc_dropout_varies_and_keeps_baseline(adapter, image):
    native_before = NativeMethod().predict(adapter, image, 0)
    state = _state(adapter)
    method = MCDropoutMethod(num_samples=4, dropout_rate=0.1, strategy="insert")
    info = method.prepare(adapter)
    assert info["inserted_dropout_layers"] > 0
    prediction = method.predict(adapter, image, seed=3)
    diag = prediction.metadata["mc_dropout"]
    assert diag["variation_detected"]
    assert diag["class_logit_std_max"] > 0
    # The evaluated mask is the native mask; MC adds uncertainty only.
    np.testing.assert_array_equal(prediction.segment_map, native_before.segment_map)
    for s in prediction.segments:
        assert s.components["total_entropy"] == pytest.approx(
            s.components["expected_entropy"] + s.components["mutual_information"], abs=1e-4
        )
        assert s.components["mutual_information"] >= -1e-6
        assert s.uncertainty == s.components["total_entropy"]
    method.cleanup(adapter)
    # Native model unchanged: same weights, no dropout layers, eval mode, same predictions.
    for k, v in adapter.module.state_dict().items():
        torch.testing.assert_close(v, state[k])
    assert not any(isinstance(m, nn.Dropout) for m in adapter.module.modules())
    assert not any(m.training for m in adapter.module.modules())
    native_after = NativeMethod().predict(adapter, image, 0)
    np.testing.assert_array_equal(native_after.segment_map, native_before.segment_map)


def test_mc_dropout_seed_reproducibility(adapter, image):
    method = MCDropoutMethod(num_samples=3, dropout_rate=0.1, strategy="insert")
    method.prepare(adapter)
    a = method.predict(adapter, image, seed=1)
    b = method.predict(adapter, image, seed=1)
    c = method.predict(adapter, image, seed=2)
    ua = [s.uncertainty for s in a.segments]
    assert ua == [s.uncertainty for s in b.segments]
    assert ua != [s.uncertainty for s in c.segments]


def test_mc_dropout_existing_requires_trained_dropout(adapter):
    with pytest.raises(MethodError, match="requires adaptation"):
        MCDropoutMethod(strategy="existing").prepare(adapter)


def test_mc_dropout_existing_uses_model_dropout(adapter, image):
    # Give the toy head a trained-looking dropout layer and check that "auto" activates it without inserting.
    adapter.module.head.class_mlp.insert(1, nn.Dropout(0.3))
    method = MCDropoutMethod(num_samples=3)
    with pytest.raises(MethodError, match="evaluation mode"):
        method.prepare(adapter)  # a freshly constructed layer is in training mode
    adapter.module.eval()
    info = method.prepare(adapter)
    assert info["strategy"] == "existing"
    prediction = method.predict(adapter, image, 0)
    assert prediction.metadata["mc_dropout"]["variation_detected"]
    assert not adapter.module.head.class_mlp[1].training


def test_no_variation_is_reported(adapter, image):
    method = MCDropoutMethod(num_samples=3, dropout_rate=1e-9, strategy="insert")
    method.prepare(adapter)
    prediction = method.predict(adapter, image, 0)
    assert not prediction.metadata["mc_dropout"]["variation_detected"]


def test_shielded_dropout_keeps_multihead_attention_working():
    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inp = nn.Linear(8, 8)
            self.attn = nn.MultiheadAttention(8, 2)
            self.ffn = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8))

        def forward(self, x):
            x = self.inp(x)
            x = self.attn(x, x, x)[0]
            return self.ffn(x)

    block = Block().eval()
    transformed = probly_dropout_shielded(block, 0.5)
    assert transformed.attn is block.attn
    assert isinstance(transformed.attn.out_proj, nn.Linear)
    assert any(isinstance(m, nn.Dropout) for m in transformed.modules())  # probly flattens Sequentials
    assert not any(isinstance(m, nn.Dropout) for m in block.modules())
    transformed(torch.randn(3, 1, 8))
