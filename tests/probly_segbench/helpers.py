"""Helpers to build small panoptic maps for tests."""

from __future__ import annotations

import numpy as np

from probly_segbench.structures import (
    CategoryInfo,
    CategorySet,
    PanopticAnnotation,
    PanopticPrediction,
    PredictedSegment,
    SegmentInfo,
)

CATS = CategorySet(
    (
        CategoryInfo(0, "road", is_thing=False),
        CategoryInfo(1, "sky", is_thing=False),
        CategoryInfo(2, "car", is_thing=True),
        CategoryInfo(3, "person", is_thing=True),
    )
)


def gt(segment_map: np.ndarray, segments: dict[int, tuple[int, bool]]) -> PanopticAnnotation:
    """Ground truth from a map and ``{segment_id: (category_id, is_crowd)}``."""
    infos = [
        SegmentInfo(sid, cid, CATS.by_id(cid).is_thing, int((segment_map == sid).sum()), crowd)
        for sid, (cid, crowd) in segments.items()
    ]
    return PanopticAnnotation(segment_map.astype(np.int32), infos)


def pred(segment_map: np.ndarray, segments: dict[int, int], confidence: float | None = 0.9) -> PanopticPrediction:
    """Prediction from a map and ``{segment_id: category_id}``."""
    infos = [
        PredictedSegment(
            sid,
            cid,
            CATS.by_id(cid).is_thing,
            int((segment_map == sid).sum()),
            confidence=confidence,
            uncertainty=None if confidence is None else 1 - confidence,
        )
        for sid, cid in segments.items()
    ]
    return PanopticPrediction(segment_map.astype(np.int32), infos)


def base_scene() -> tuple[np.ndarray, dict[int, tuple[int, bool]]]:
    """10x10 scene: sky (id 1) on top, road (id 2) below, a car (id 3) and a person (id 4)."""
    m = np.ones((10, 10), dtype=np.int32)
    m[5:] = 2
    m[6:9, 1:4] = 3
    m[6:9, 6:8] = 4
    return m, {1: (1, False), 2: (0, False), 3: (2, False), 4: (3, False)}
