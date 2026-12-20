from __future__ import annotations

import json

import numpy as np
from PIL import Image
import pytest

from probly_segbench.datasets import (
    CITYSCAPES_CATEGORIES,
    CityscapesPanopticDataset,
    DatasetError,
    SyntheticPanopticDataset,
    check_disjoint_splits,
)
from probly_segbench.datasets.cityscapes import panoptic_from_instance_ids


def test_synthetic_is_deterministic_and_valid():
    ds = SyntheticPanopticDataset(splits={"a": 3, "b": 2})
    first = ds.load("a_0001")
    again = SyntheticPanopticDataset(splits={"a": 3, "b": 2}).load("a_0001")
    np.testing.assert_array_equal(first.image, again.image)
    for sample in ds.iter_split("a"):
        sample.validate()
        assert sample.metadata.split == "a"
    assert ds.sample_ids("b") == ["b_0000", "b_0001"]
    check_disjoint_splits(ds, ["a", "b"])


def test_synthetic_errors():
    ds = SyntheticPanopticDataset(splits={"a": 1})
    with pytest.raises(DatasetError):
        ds.load("a_0005")
    with pytest.raises(DatasetError):
        ds.sample_ids("missing")


def test_synthetic_contains_void_and_crowd():
    ds = SyntheticPanopticDataset(splits={"a": 30}, crowd_prob=1.0)
    sample = ds.load("a_0000")
    assert (sample.ground_truth.segment_map == 0).any()
    assert any(s.is_crowd for s in sample.ground_truth.segments)


def test_cityscapes_categories_are_train_ids():
    assert CITYSCAPES_CATEGORIES.ids == list(range(19))
    assert CITYSCAPES_CATEGORIES.by_name("person").id == 11
    assert CITYSCAPES_CATEGORIES.thing_ids == set(range(11, 19))


def test_instance_ids_conversion():
    ids = np.array(
        [
            [7, 7, 26001, 26001],
            [7, 0, 26002, 26],  # 0 unlabeled -> void, 26 car without instance -> crowd
            [24000 + 5, 24005, 4, 9],  # 4 static, 9 parking are ignoreInEval -> void
        ]
    )
    annotation = panoptic_from_instance_ids(ids)
    infos = {s.segment_id: s for s in annotation.segments}
    assert annotation.segment_map[1, 1] == 0
    assert annotation.segment_map[2, 2] == 0
    assert annotation.segment_map[2, 3] == 0
    assert infos[7].category_id == 0
    assert not infos[7].is_thing
    assert infos[26001].category_id == 13
    assert infos[26001].is_thing
    assert not infos[26001].is_crowd
    assert infos[26].is_crowd
    assert infos[24005].category_id == 11
    annotation.validate()
    with pytest.raises(DatasetError, match="Unknown"):
        panoptic_from_instance_ids(np.array([[77]]))


def _fake_cityscapes(root, cities=(("frankfurt", 2), ("lindau", 1), ("munster", 1)), split="val"):
    rng = np.random.default_rng(0)
    for city, n in cities:
        (root / "leftImg8bit" / split / city).mkdir(parents=True, exist_ok=True)
        (root / "gtFine" / split / city).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            stem = f"{city}_{i:06d}_000019"
            img = rng.integers(0, 255, (16, 32, 3), dtype=np.uint8)
            Image.fromarray(img).save(root / "leftImg8bit" / split / city / f"{stem}_leftImg8bit.png")
            ids = np.full((16, 32), 23, dtype=np.uint16)  # sky (16-bit PNG as in Cityscapes)
            ids[8:] = 7  # road
            ids[10:14, 2:8] = 26000 + i  # car instance
            ids[10:14, 20:24] = 24  # person crowd
            ids[0, :] = 1  # ego vehicle -> void
            Image.fromarray(ids).save(root / "gtFine" / split / city / f"{stem}_gtFine_instanceIds.png")


def test_cityscapes_adapter(tmp_path):
    _fake_cityscapes(tmp_path)
    ds = CityscapesPanopticDataset(tmp_path)
    assert ds.sample_ids("calibration") == ["frankfurt_000000_000019", "frankfurt_000001_000019"]
    assert len(ds.sample_ids("evaluation")) == 2
    check_disjoint_splits(ds, ["calibration", "evaluation"])
    sample = ds.load("lindau_000000_000019")
    sample.validate()
    assert sample.metadata.scenario == "lindau"
    assert sample.metadata.sequence_id == "lindau_000000"
    cats = {s.segment_id: s for s in sample.ground_truth.segments}
    assert cats[26000].category_id == 13
    assert cats[24].is_crowd
    assert (sample.ground_truth.segment_map[0] == 0).all()


def test_cityscapes_split_leakage_detected(tmp_path):
    _fake_cityscapes(tmp_path)
    ds = CityscapesPanopticDataset(
        tmp_path,
        splits={
            "calibration": {"split": "val", "cities": ["frankfurt"]},
            "evaluation": {"split": "val", "cities": ["frankfurt", "lindau"]},
        },
    )
    with pytest.raises(DatasetError, match="leakage"):
        check_disjoint_splits(ds, ["calibration", "evaluation"])


def test_cityscapes_missing_data(tmp_path):
    with pytest.raises(DatasetError, match="not found"):
        CityscapesPanopticDataset(tmp_path).sample_ids("evaluation")
    _fake_cityscapes(tmp_path)
    (tmp_path / "gtFine" / "val" / "lindau" / "lindau_000000_000019_gtFine_instanceIds.png").unlink()
    with pytest.raises(DatasetError, match="Missing annotation"):
        CityscapesPanopticDataset(tmp_path).sample_ids("evaluation")
    with pytest.raises(DatasetError, match="Cities"):
        CityscapesPanopticDataset(tmp_path, splits={"e": {"split": "val", "cities": ["paris"]}}).sample_ids("e")


def test_official_converter_output_matches_instance_ids(tmp_path):
    converter = pytest.importorskip("cityscapesscripts.preparation.createPanopticImgs")
    _fake_cityscapes(tmp_path)
    converter.convert2panoptic(str(tmp_path / "gtFine"), str(tmp_path / "gtFine"), useTrainId=True, setNames=["val"])
    assert json.loads((tmp_path / "gtFine" / "cityscapes_panoptic_val_trainId.json").read_text())["annotations"]
    ours = CityscapesPanopticDataset(tmp_path)
    official = CityscapesPanopticDataset(tmp_path, annotation_format="official_panoptic")
    for sample_id in ours.sample_ids("evaluation"):
        a, b = ours.load(sample_id).ground_truth, official.load(sample_id).ground_truth
        np.testing.assert_array_equal(a.segment_map, b.segment_map)
        key = lambda s: s.segment_id  # noqa: E731
        assert [(s.segment_id, s.category_id, s.is_crowd, s.area) for s in sorted(a.segments, key=key)] == [
            (s.segment_id, s.category_id, s.is_crowd, s.area) for s in sorted(b.segments, key=key)
        ]
