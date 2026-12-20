from __future__ import annotations

import numpy as np
import pytest

from probly_segbench.structures import CategoryInfo, CategorySet, DatasetSample
from probly_segbench.values import MetricValue

from .helpers import CATS, base_scene, gt, pred


def test_category_set_rejects_duplicates():
    with pytest.raises(ValueError, match="unique"):
        CategorySet((CategoryInfo(0, "a", False), CategoryInfo(0, "b", False)))


def test_category_lookup():
    assert CATS.by_name("CAR").id == 2
    assert CATS.thing_ids == {2, 3}
    with pytest.raises(KeyError):
        CATS.by_id(42)


def test_prediction_validation():
    m, segs = base_scene()
    p = pred(m, {k: v[0] for k, v in segs.items()})
    p.validate(10, 10, CATS)
    with pytest.raises(ValueError, match="does not match"):
        p.validate(5, 10, CATS)
    p.segments[0].confidence = 1.5
    with pytest.raises(ValueError, match="outside"):
        p.validate(10, 10, CATS)


def test_reserved_and_duplicate_ids():
    m, segs = base_scene()
    p = pred(m, {k: v[0] for k, v in segs.items()})
    p.segments.append(p.segments[0])
    with pytest.raises(ValueError, match="Duplicate"):
        p.validate(10, 10, CATS)


def test_sample_validation():
    m, segs = base_scene()
    sample = DatasetSample("x", np.zeros((10, 10, 3), np.uint8), gt(m, segs))
    sample.validate()
    sample.image = np.zeros((10, 11, 3), np.uint8)
    with pytest.raises(ValueError, match="does not match"):
        sample.validate()
    sample.image = np.zeros((10, 10), np.uint8)
    with pytest.raises(ValueError, match="uint8"):
        sample.validate()


def test_metric_value_distinguishes_zero_and_missing():
    assert MetricValue.ok(0.0).value == 0.0
    assert MetricValue.undefined("x").value is None
    with pytest.raises(ValueError, match="finite value"):
        MetricValue(None, "ok")
    with pytest.raises(ValueError, match="must not carry"):
        MetricValue(1.0, "undefined")
    assert MetricValue.from_dict(MetricValue.not_available("y").to_dict()).status == "not_available"
