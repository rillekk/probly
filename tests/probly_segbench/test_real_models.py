"""Smoke tests with the real Hugging Face checkpoints.

Skipped unless the checkpoints (and the OneFormer demo image) are already in the local Hugging Face cache, so the
regular test suite never downloads gigabytes. Enable them by downloading once, e.g.
``huggingface-cli download facebook/mask2former-swin-small-cityscapes-panoptic``. They run on CPU at reduced
resolution (about 10-30 s per model). Set ``SEGBENCH_SKIP_REAL_MODELS=1`` to skip them explicitly.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
hub = pytest.importorskip("huggingface_hub")

from probly_segbench.datasets.cityscapes import CITYSCAPES_CATEGORIES  # noqa: E402
from probly_segbench.methods.mc_dropout import MCDropoutMethod  # noqa: E402
from probly_segbench.methods.native import NativeMethod  # noqa: E402

CHECKPOINTS = {
    "mask2former": "facebook/mask2former-swin-small-cityscapes-panoptic",
    "oneformer": "shi-labs/oneformer_cityscapes_swin_large",
}
DEMO = ("shi-labs/oneformer_demo", "cityscapes.png")


def _cached(repo: str, filename: str, repo_type: str = "model") -> str | None:
    path = hub.try_to_load_from_cache(repo, filename, repo_type=repo_type)
    return path if isinstance(path, str) else None


if os.environ.get("SEGBENCH_SKIP_REAL_MODELS"):
    pytest.skip("SEGBENCH_SKIP_REAL_MODELS is set", allow_module_level=True)


@pytest.fixture(scope="module")
def image() -> np.ndarray:
    path = _cached(*DEMO, repo_type="dataset")
    if path is None:
        pytest.skip("demo image shi-labs/oneformer_demo/cityscapes.png not cached")
    from PIL import Image  # noqa: PLC0415

    return np.asarray(Image.open(path).convert("RGB"))[::2, ::2].copy()  # 1024x512 to keep CPU time low


def _adapter(name: str):
    if _cached(CHECKPOINTS[name], "config.json") is None:
        pytest.skip(f"checkpoint {CHECKPOINTS[name]} not cached")
    from probly_segbench.registry import MODELS  # noqa: PLC0415

    adapter = MODELS.create(name, device="cpu", input_short_side=384, max_long_side=768)
    adapter.bind_categories(CITYSCAPES_CATEGORIES)
    adapter.load()
    return adapter


@pytest.fixture(scope="module", params=sorted(CHECKPOINTS))
def adapter(request):
    a = _adapter(request.param)
    yield a
    a.unload()


def test_encode_decode_matches_full_forward(adapter, image):
    _, outputs, prepared = adapter.predict_with_details(image)
    with torch.inference_mode():
        full = adapter.module(**prepared.tensors)
    torch.testing.assert_close(full.class_queries_logits[0], outputs.class_logits, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(full.masks_queries_logits[0], outputs.mask_logits, atol=1e-4, rtol=1e-4)


def test_native_prediction_is_plausible(adapter, image):
    prediction = NativeMethod().predict(adapter, image, 0)
    prediction.validate(*image.shape[:2], CITYSCAPES_CATEGORIES)
    names = {CITYSCAPES_CATEGORIES.by_id(s.category_id).name for s in prediction.segments}
    # Class-order check: a street scene must contain road and car; a swapped mapping would break this.
    assert {"road", "car"} <= names
    road = CITYSCAPES_CATEGORIES.by_name("road").id
    road_pixels = np.zeros(image.shape[:2], bool)
    for s in prediction.segments:
        if s.category_id == road:
            road_pixels |= prediction.segment_map == s.segment_id
    h = image.shape[0]
    assert road_pixels[h // 2 :].mean() > road_pixels[: h // 4].mean()  # road is in the lower image half


def test_mc_dropout_on_real_model(adapter, image):
    method = MCDropoutMethod(num_samples=2)
    info = method.prepare(adapter)
    expected = "insert" if adapter.name == "mask2former" else "existing"
    assert info["strategy"] == expected
    try:
        prediction = method.predict(adapter, image, seed=0)
    finally:
        method.cleanup(adapter)
    assert prediction.metadata["mc_dropout"]["class_logit_std_max"] > 0
    assert not any(m.training for m in adapter.module.modules())
