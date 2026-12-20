from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from probly_segbench.datasets.synthetic import SYNTHETIC_CATEGORIES, SyntheticPanopticDataset  # noqa: E402
from probly_segbench.models.base import ModelError  # noqa: E402
from probly_segbench.models.mask_classification import (  # noqa: E402
    PreparedInput,
    QueryOutputs,
    queries_to_panoptic,
    semantic_probabilities,
)
from probly_segbench.models.toy import ToyMaskClassifierAdapter  # noqa: E402
from probly_segbench.structures import CategoryInfo, CategorySet  # noqa: E402


@pytest.fixture
def adapter():
    a = ToyMaskClassifierAdapter()
    a.bind_categories(SYNTHETIC_CATEGORIES)
    a.load()
    return a


def _prepared(h=8, w=8):
    return PreparedInput({}, (h, w), (h, w), (h, w))


def test_adapter_contract(adapter):
    ds = SyntheticPanopticDataset(splits={"e": 4})
    for sample in ds.iter_split("e"):
        prediction = adapter.predict(sample.image)
        prediction.validate(sample.height, sample.width, SYNTHETIC_CATEGORIES)
        assert prediction.segment_map.dtype == np.int32
        for segment in prediction.segments:
            assert 0.0 <= segment.confidence <= 1.0
            assert segment.is_thing == SYNTHETIC_CATEGORIES.by_id(segment.category_id).is_thing
        assert {"preprocess", "encode", "decode", "postprocess", "total"} <= set(prediction.timings)


def test_odd_resolution_and_determinism(adapter):
    image = SyntheticPanopticDataset(splits={"e": 1}, height=67, width=91).load("e_0000").image
    a, b = adapter.predict(image), adapter.predict(image)
    assert a.segment_map.shape == (67, 91)
    np.testing.assert_array_equal(a.segment_map, b.segment_map)


def test_class_mapping_errors():
    a = ToyMaskClassifierAdapter()
    other = CategorySet((CategoryInfo(0, "ground", False), CategoryInfo(1, "sky", False)))
    with pytest.raises(ModelError, match="no benchmark category"):
        a.bind_categories(other)
    dropped = ToyMaskClassifierAdapter(class_name_map={"car": None, "person": None})
    assert dropped.bind_categories(other) == []
    warnings = ToyMaskClassifierAdapter(class_name_map={"person": None}).bind_categories(SYNTHETIC_CATEGORIES)
    assert "cannot predict" in warnings[0]


def test_predict_requires_load():
    a = ToyMaskClassifierAdapter()
    a.bind_categories(SYNTHETIC_CATEGORIES)
    with pytest.raises(ModelError, match="not loaded"):
        a.predict(np.zeros((8, 8, 3), np.uint8))


def test_empty_prediction():
    outputs = QueryOutputs(torch.tensor([[0.0, 0.0, 5.0]]), torch.zeros(1, 4, 4))  # only "no object"
    result = queries_to_panoptic(outputs, _prepared(), {0: 0, 1: 1}, set())
    assert result.prediction.segments == []
    assert (result.prediction.segment_map == 0).all()


def test_fused_stuff_confidence_is_pixel_weighted():
    # Two queries of the same stuff class (0) with different scores and disjoint masks of 48 and 16 pixels.
    class_logits = torch.tensor([[8.0, -8.0, -8.0], [3.0, -8.0, -8.0]])
    masks = torch.full((2, 8, 8), -10.0)
    masks[0, :6] = 10.0
    masks[1, 6:] = 10.0
    result = queries_to_panoptic(QueryOutputs(class_logits, masks), _prepared(), {0: 0, 1: 1}, set(), 0.5)
    (segment,) = result.prediction.segments
    scores = class_logits.softmax(-1).max(-1).values.numpy()
    assert segment.source_queries == (0, 1)
    assert segment.area == 64
    assert segment.confidence == pytest.approx((48 * scores[0] + 16 * scores[1]) / 64, rel=1e-5)


def test_things_are_not_fused():
    class_logits = torch.tensor([[-8.0, 8.0, -8.0], [-8.0, 8.0, -8.0]])
    masks = torch.full((2, 8, 8), -10.0)
    masks[0, :4], masks[1, 4:] = 10.0, 10.0
    result = queries_to_panoptic(QueryOutputs(class_logits, masks), _prepared(), {0: 0, 1: 1}, {1}, 0.5)
    assert len(result.prediction.segments) == 2


def test_semantic_probabilities_normalized(adapter):
    image = SyntheticPanopticDataset(splits={"e": 1}).load("e_0000").image
    _, outputs, prepared = adapter.predict_with_details(image)
    probs = semantic_probabilities(outputs, prepared, adapter.num_classes)
    assert probs.shape[-1] == 4
    torch.testing.assert_close(probs.sum(-1), torch.ones(probs.shape[:-1]))
