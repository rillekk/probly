from __future__ import annotations

import numpy as np
import pytest

from probly_segbench.evaluation.panoptic import PanopticAccumulator, match_image

from .helpers import CATS, base_scene, gt, pred


def evaluate(g, p):
    acc = PanopticAccumulator(CATS)
    match = match_image(g, p, CATS)
    acc.add(match)
    return match, acc.summary()


def test_perfect_prediction_gives_pq_one():
    m, segs = base_scene()
    match, summary = evaluate(gt(m, segs), pred(m, {k: v[0] for k, v in segs.items()}))
    assert summary.overall["pq"].value == pytest.approx(1.0)
    assert summary.things["pq"].value == pytest.approx(1.0)
    assert summary.stuff["pq"].value == pytest.approx(1.0)
    assert all(p.status == "tp" for p in match.predictions)


def test_missing_object_is_false_negative():
    m, segs = base_scene()
    p = m.copy()
    p[p == 4] = 2  # person predicted as road
    _, summary = evaluate(gt(m, segs), pred(p, {1: 1, 2: 0, 3: 2}))
    assert summary.per_category[3]["fn"].value == 1
    assert summary.per_category[3]["tp"].value == 0
    assert summary.per_category[3]["sq"].status == "undefined"
    assert summary.detection["fn"].value == 1


def test_extra_object_is_false_positive():
    m, segs = base_scene()
    p = m.copy()
    p[1:3, 1:3] = 9  # a car in the sky
    match, summary = evaluate(gt(m, segs), pred(p, {1: 1, 2: 0, 3: 2, 4: 3, 9: 2}))
    assert summary.per_category[2]["fp"].value == 1
    assert {x.segment_id: x.status for x in match.predictions}[9] == "fp"


def test_wrong_class_gives_fp_and_fn():
    m, segs = base_scene()
    _, summary = evaluate(gt(m, segs), pred(m, {1: 1, 2: 0, 3: 3, 4: 3}))  # car predicted as person
    assert summary.per_category[2]["fn"].value == 1
    assert summary.per_category[3]["fp"].value == 1
    assert summary.per_category[3]["tp"].value == 1


def test_wrong_boundary_changes_sq():
    m, segs = base_scene()
    p = m.copy()
    p[6:9, 4] = 3  # car grows by 3 pixels: IoU = 9 / 12
    _, summary = evaluate(gt(m, segs), pred(p, {1: 1, 2: 0, 3: 2, 4: 3}))
    assert summary.per_category[2]["sq"].value == pytest.approx(9 / 12)
    assert summary.per_category[2]["rq"].value == pytest.approx(1.0)


def test_merged_objects():
    m = np.zeros((4, 8), dtype=np.int32)
    m[:, :4], m[:, 4:] = 1, 2
    g = gt(m, {1: (2, False), 2: (2, False)})
    _, summary = evaluate(g, pred(np.full((4, 8), 5), {5: 2}))
    # IoU of the merged segment with each car is exactly 0.5, not > 0.5: no match.
    assert summary.per_category[2]["tp"].value == 0
    assert summary.per_category[2]["fn"].value == 2
    assert summary.per_category[2]["fp"].value == 1


def test_split_object():
    m = np.full((4, 8), 1, dtype=np.int32)
    p = np.zeros((4, 8), dtype=np.int32)
    p[:, :5], p[:, 5:] = 1, 2
    _, summary = evaluate(gt(m, {1: (2, False)}), pred(p, {1: 2, 2: 2}))
    assert summary.per_category[2]["tp"].value == 1
    assert summary.per_category[2]["fp"].value == 1
    assert summary.per_category[2]["sq"].value == pytest.approx(20 / 32)


def test_crowd_and_void_are_ignored():
    m, segs = base_scene()
    m[0, :] = 0  # void row
    segs[4] = (3, True)  # person region is crowd
    p = m.copy()
    p[0, :3] = 7  # predicted car on void
    p[p == 0] = 1
    p[p == 4] = 8  # person prediction on the crowd region
    match, summary = evaluate(gt(m, segs), pred(p, {1: 1, 2: 0, 3: 2, 7: 2, 8: 3}))
    status = {x.segment_id: x.status for x in match.predictions}
    assert status[7] == "ignored"
    assert status[8] == "ignored"
    assert summary.per_category[3]["fn"].value == 0  # crowd is never a false negative
    assert summary.per_category[1]["tp"].value == 1  # void pixels are removed from the union


def test_no_predictions():
    m, segs = base_scene()
    _, summary = evaluate(gt(m, segs), pred(np.zeros_like(m), {}))
    assert summary.overall["pq"].value == 0.0
    assert summary.detection["precision"].status == "undefined"
    assert summary.detection["recall"].value == 0.0


def test_category_without_instances_is_excluded():
    m = np.ones((4, 4), dtype=np.int32)
    _, summary = evaluate(gt(m, {1: (1, False)}), pred(m, {1: 1}))
    assert summary.overall["n_categories"].value == 1
    assert summary.per_category[2]["pq"].status == "undefined"
    assert summary.things["pq"].status == "undefined"


def test_shape_mismatch_raises():
    m, segs = base_scene()
    with pytest.raises(ValueError, match="shape"):
        match_image(gt(m, segs), pred(np.ones((5, 5)), {1: 1}), CATS)


def test_segment_ids_without_info_raise():
    m, segs = base_scene()
    p = pred(m, {1: 1, 2: 0, 3: 2, 4: 3})
    p.segments = p.segments[:-1]
    with pytest.raises(ValueError, match="without info"):
        match_image(gt(m, segs), p, CATS)
