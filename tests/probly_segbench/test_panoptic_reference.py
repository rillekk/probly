"""Cross-check of the in-memory PQ implementation against the official Cityscapes/COCO code."""

from __future__ import annotations

import numpy as np
import pytest

from probly_segbench.evaluation.panoptic import PanopticAccumulator, match_image

from .helpers import CATS, gt, pred

official = pytest.importorskip("cityscapesscripts.evaluation.evalPanopticSemanticLabeling")
Image = pytest.importorskip("PIL.Image")


def _random_maps(rng: np.random.Generator) -> tuple[np.ndarray, dict, np.ndarray, dict]:
    h, w = 40, 60
    g = np.where(np.arange(h)[:, None] < 15, 1, 2) * np.ones((1, w), dtype=np.int64)
    g_info = {1: (1, False), 2: (0, False)}
    p = g.copy()
    p_info = {1: 1, 2: 0}
    next_g, next_p = 3, 3
    for _ in range(rng.integers(2, 7)):
        cid = int(rng.choice([2, 3]))
        y, x = int(rng.integers(0, h - 8)), int(rng.integers(0, w - 8))
        hh, ww = int(rng.integers(3, 12)), int(rng.integers(3, 12))
        crowd = bool(rng.random() < 0.15)
        g[y : y + hh, x : x + ww] = next_g
        g_info[next_g] = (cid, crowd)
        next_g += 1
        if rng.random() < 0.85:
            dy, dx = rng.integers(-3, 4, size=2)
            pcid = cid if rng.random() < 0.8 else 5 - cid
            p[max(y + dy, 0) : y + dy + hh, max(x + dx, 0) : x + dx + ww] = next_p
            p_info[next_p] = pcid
            next_p += 1
    for _ in range(rng.integers(0, 3)):
        y, x = int(rng.integers(0, h - 5)), int(rng.integers(0, w - 5))
        p[y : y + 4, x : x + 4] = next_p
        p_info[next_p] = int(rng.choice([2, 3]))
        next_p += 1
    void = rng.random((h, w)) < 0.05
    g[void] = 0
    g[:2] = 0
    g_present = set(np.unique(g).tolist())
    g_info = {k: v for k, v in g_info.items() if k in g_present}
    p_present = set(np.unique(p).tolist())
    p_info = {k: v for k, v in p_info.items() if k in p_present}
    return g, g_info, p, p_info


def _write_png(path, segment_map: np.ndarray) -> None:
    rgb = np.stack([segment_map % 256, segment_map // 256 % 256, segment_map // 65536], axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(path)


def test_matches_official_pq_compute(tmp_path):
    rng = np.random.default_rng(0)
    categories = {c.id: {"id": c.id, "name": c.name, "isthing": int(c.is_thing)} for c in CATS}
    annotation_set = []
    ours = PanopticAccumulator(CATS)
    for i in range(30):
        g, g_info, p, p_info = _random_maps(rng)
        _write_png(tmp_path / f"gt_{i}.png", g)
        _write_png(tmp_path / f"pred_{i}.png", p)
        gt_ann = {
            "image_id": str(i),
            "file_name": f"gt_{i}.png",
            "segments_info": [
                {"id": k, "category_id": c, "iscrowd": int(cr), "area": int((g == k).sum())}
                for k, (c, cr) in g_info.items()
            ],
        }
        pred_ann = {
            "image_id": str(i),
            "file_name": f"pred_{i}.png",
            "segments_info": [{"id": k, "category_id": c, "area": int((p == k).sum())} for k, c in p_info.items()],
        }
        annotation_set.append((gt_ann, pred_ann))
        ours.add(match_image(gt(g, g_info), pred(p, p_info), CATS))
    stat = official.pq_compute_single_core(0, annotation_set, str(tmp_path), str(tmp_path), categories)
    summary = ours.summary()
    for cid in CATS.ids:
        assert ours.counts[cid].tp == stat.pq_per_cat[cid].tp
        assert ours.counts[cid].fp == stat.pq_per_cat[cid].fp
        assert ours.counts[cid].fn == stat.pq_per_cat[cid].fn
        assert ours.counts[cid].iou_sum == pytest.approx(stat.pq_per_cat[cid].iou)
    for name, isthing in (("overall", None), ("things", True), ("stuff", False)):
        reference, _ = stat.pq_average(categories, isthing=isthing)
        group = getattr(summary, name)
        for key in ("pq", "sq", "rq"):
            assert group[key].value == pytest.approx(reference[key])
