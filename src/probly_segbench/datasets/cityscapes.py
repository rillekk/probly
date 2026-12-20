"""Cityscapes panoptic dataset adapter.

Data access: Cityscapes requires a (free) account at https://www.cityscapes-dataset.com/. This adapter never
downloads anything. Download ``leftImg8bit_trainvaltest.zip`` and ``gtFine_trainvaltest.zip`` yourself and extract
both into one root directory::

    <root>/leftImg8bit/{train,val,test}/<city>/<city>_<seq>_<frame>_leftImg8bit.png
    <root>/gtFine/{train,val,test}/<city>/<city>_<seq>_<frame>_gtFine_instanceIds.png

Two ground-truth formats are supported (parameter ``annotation_format``):

* ``"instance_ids"`` (default): panoptic ground truth is derived on the fly from ``*_gtFine_instanceIds.png`` with
  the exact rules of the official converter ``cityscapesscripts/preparation/createPanopticImgs.py``:
  a value ``v >= 1000`` is instance ``v % 1000`` of label id ``v // 1000``; a value ``v < 1000`` is the label id
  ``v`` itself, which for classes with instances (``hasInstances``) denotes a *crowd* region; pixels of labels with
  ``ignoreInEval`` become void (segment id ``0``). Segment ids are the original ``instanceIds`` values.
* ``"official_panoptic"``: reads the output of the official converter
  (``<root>/gtFine/cityscapes_panoptic_<split>[_trainId].json`` and the PNG folder of the same name,
  segment id ``= R + 256 * G + 256**2 * B``). Category ids in the JSON may be label ids or train ids
  (``--use-train-id``); they are mapped by category name.

ID conventions (never mixed):

* *label id* (``id`` in ``labels.py``, 0..33): the raw Cityscapes class id stored in the annotation files.
* *train id* (0..18, 255 = ignore): the 19 evaluated classes. **Benchmark category ids are the train ids.**
* *model class index*: index into a model's classifier output; mapped to benchmark ids in the model adapter.
* *segment id*: identifies a segment inside one map; unrelated to class ids.

Splits: the official test split has no public annotations, and the reference checkpoints were trained on the
official ``train`` split. Benchmark splits are therefore built from the official ``val`` split by **city**, which
keeps all images of a recording sequence in one split. Default: ``calibration`` = frankfurt (267 images),
``evaluation`` = lindau + munster (233 images). This is a local evaluation protocol and not the official benchmark;
results are not comparable to leaderboard numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from PIL import Image

from probly_segbench.datasets.base import DatasetError, SegmentationDataset
from probly_segbench.structures import (
    CategoryInfo,
    CategorySet,
    DatasetSample,
    PanopticAnnotation,
    SampleMetadata,
    SegmentInfo,
)


@dataclass(frozen=True, slots=True)
class CityscapesLabel:
    """One row of the official Cityscapes label table (``cityscapesscripts/helpers/labels.py``)."""

    name: str
    id: int
    train_id: int
    has_instances: bool
    ignore_in_eval: bool
    color: tuple[int, int, int]


# fmt: off
CITYSCAPES_LABELS: tuple[CityscapesLabel, ...] = (
    CityscapesLabel("unlabeled",             0, 255, False, True,  (0, 0, 0)),
    CityscapesLabel("ego vehicle",           1, 255, False, True,  (0, 0, 0)),
    CityscapesLabel("rectification border",  2, 255, False, True,  (0, 0, 0)),
    CityscapesLabel("out of roi",            3, 255, False, True,  (0, 0, 0)),
    CityscapesLabel("static",                4, 255, False, True,  (0, 0, 0)),
    CityscapesLabel("dynamic",               5, 255, False, True,  (111, 74, 0)),
    CityscapesLabel("ground",                6, 255, False, True,  (81, 0, 81)),
    CityscapesLabel("road",                  7,   0, False, False, (128, 64, 128)),
    CityscapesLabel("sidewalk",              8,   1, False, False, (244, 35, 232)),
    CityscapesLabel("parking",               9, 255, False, True,  (250, 170, 160)),
    CityscapesLabel("rail track",           10, 255, False, True,  (230, 150, 140)),
    CityscapesLabel("building",             11,   2, False, False, (70, 70, 70)),
    CityscapesLabel("wall",                 12,   3, False, False, (102, 102, 156)),
    CityscapesLabel("fence",                13,   4, False, False, (190, 153, 153)),
    CityscapesLabel("guard rail",           14, 255, False, True,  (180, 165, 180)),
    CityscapesLabel("bridge",               15, 255, False, True,  (150, 100, 100)),
    CityscapesLabel("tunnel",               16, 255, False, True,  (150, 120, 90)),
    CityscapesLabel("pole",                 17,   5, False, False, (153, 153, 153)),
    CityscapesLabel("polegroup",            18, 255, False, True,  (153, 153, 153)),
    CityscapesLabel("traffic light",        19,   6, False, False, (250, 170, 30)),
    CityscapesLabel("traffic sign",         20,   7, False, False, (220, 220, 0)),
    CityscapesLabel("vegetation",           21,   8, False, False, (107, 142, 35)),
    CityscapesLabel("terrain",              22,   9, False, False, (152, 251, 152)),
    CityscapesLabel("sky",                  23,  10, False, False, (70, 130, 180)),
    CityscapesLabel("person",               24,  11, True,  False, (220, 20, 60)),
    CityscapesLabel("rider",                25,  12, True,  False, (255, 0, 0)),
    CityscapesLabel("car",                  26,  13, True,  False, (0, 0, 142)),
    CityscapesLabel("truck",                27,  14, True,  False, (0, 0, 70)),
    CityscapesLabel("bus",                  28,  15, True,  False, (0, 60, 100)),
    CityscapesLabel("caravan",              29, 255, True,  True,  (0, 0, 90)),
    CityscapesLabel("trailer",              30, 255, True,  True,  (0, 0, 110)),
    CityscapesLabel("train",                31,  16, True,  False, (0, 80, 100)),
    CityscapesLabel("motorcycle",           32,  17, True,  False, (0, 0, 230)),
    CityscapesLabel("bicycle",              33,  18, True,  False, (119, 11, 32)),
)
# fmt: on

LABEL_BY_ID: dict[int, CityscapesLabel] = {label.id: label for label in CITYSCAPES_LABELS}

CITYSCAPES_CATEGORIES = CategorySet(
    tuple(
        CategoryInfo(label.train_id, label.name, label.has_instances, label.color)
        for label in sorted(CITYSCAPES_LABELS, key=lambda lab: lab.train_id)
        if not label.ignore_in_eval
    )
)
"""The 19 evaluated Cityscapes classes; category id = train id."""

DEFAULT_SPLITS: dict[str, dict[str, Any]] = {
    "calibration": {"split": "val", "cities": ["frankfurt"]},
    "evaluation": {"split": "val", "cities": ["lindau", "munster"]},
}


def panoptic_from_instance_ids(instance_ids: np.ndarray) -> PanopticAnnotation:
    """Convert a Cityscapes ``instanceIds`` map into a panoptic annotation (official converter rules).

    Args:
        instance_ids: Integer array of shape ``(H, W)`` as stored in ``*_gtFine_instanceIds.png``.

    Returns:
        Panoptic annotation with benchmark (train id) categories; void pixels have segment id ``0``.

    Raises:
        DatasetError: If the map contains an unknown label id.
    """
    if instance_ids.ndim != 2:
        msg = f"instanceIds map must be 2D, got shape {instance_ids.shape}."
        raise DatasetError(msg)
    segment_map = np.zeros(instance_ids.shape, dtype=np.int32)
    segments: list[SegmentInfo] = []
    values, counts = np.unique(instance_ids, return_counts=True)
    for value, count in zip(values.tolist(), counts.tolist(), strict=True):
        label_id = value // 1000 if value >= 1000 else value
        label = LABEL_BY_ID.get(label_id)
        if label is None:
            msg = f"Unknown Cityscapes label id {label_id} (value {value}) in instanceIds map."
            raise DatasetError(msg)
        if label.ignore_in_eval:
            continue
        is_crowd = value < 1000 and label.has_instances
        segment_map[instance_ids == value] = value
        segments.append(SegmentInfo(int(value), label.train_id, label.has_instances, int(count), is_crowd))
    return PanopticAnnotation(segment_map, segments)


def read_official_panoptic(
    png_path: Path, segments_info: list[dict[str, Any]], category_map: dict[int, int]
) -> PanopticAnnotation:
    """Read a ground-truth PNG + JSON entry produced by the official ``createPanopticImgs.py``.

    Args:
        png_path: RGB PNG; segment id ``= R + 256 * G + 256**2 * B``.
        segments_info: The ``segments_info`` list of the image's JSON annotation.
        category_map: Mapping from JSON category id to benchmark category id.

    Returns:
        The panoptic annotation.
    """
    rgb = np.asarray(Image.open(png_path).convert("RGB"), dtype=np.int64)
    ids = rgb[..., 0] + 256 * rgb[..., 1] + 256 * 256 * rgb[..., 2]
    segment_map = np.zeros(ids.shape, dtype=np.int32)
    segments = []
    for info in segments_info:
        mask = ids == info["id"]
        if info["category_id"] not in category_map:
            continue
        category = category_map[info["category_id"]]
        segment_map[mask] = info["id"]
        segments.append(
            SegmentInfo(
                int(info["id"]),
                category,
                category in CITYSCAPES_CATEGORIES.thing_ids,
                int(mask.sum()),
                bool(info.get("iscrowd", 0)),
            )
        )
    return PanopticAnnotation(segment_map, [s for s in segments if s.area])


class CityscapesPanopticDataset(SegmentationDataset):
    """Cityscapes panoptic segmentation (fine annotations).

    Args:
        root: Directory containing ``leftImg8bit`` and ``gtFine``.
        splits: Mapping from benchmark split name to ``{"split": <official split>, "cities": [...] | None}``.
            ``cities: None`` selects all cities of the official split. Defaults to :data:`DEFAULT_SPLITS`.
        annotation_format: ``"instance_ids"`` or ``"official_panoptic"`` (see module documentation).
    """

    name: ClassVar[str] = "cityscapes"

    def __init__(
        self,
        root: str | Path,
        splits: dict[str, dict[str, Any]] | None = None,
        annotation_format: str = "instance_ids",
    ) -> None:
        """Initialize; files are indexed lazily on first access."""
        self.root = Path(root).expanduser()
        self.splits = {k: dict(v) for k, v in (splits or DEFAULT_SPLITS).items()}
        if annotation_format not in {"instance_ids", "official_panoptic"}:
            msg = f"annotation_format must be 'instance_ids' or 'official_panoptic', got {annotation_format!r}."
            raise DatasetError(msg)
        self.annotation_format = annotation_format
        self._index: dict[str, dict[str, Path]] = {}
        self._split_ids: dict[str, list[str]] = {}
        self._panoptic_json: dict[str, dict[str, Any]] = {}

    @property
    def categories(self) -> CategorySet:
        """The 19 evaluated classes with train ids as category ids."""
        return CITYSCAPES_CATEGORIES

    def split_names(self) -> list[str]:
        """Configured benchmark split names."""
        return list(self.splits)

    def _discover(self, official_split: str, cities: list[str] | None) -> list[str]:
        image_dir = self.root / "leftImg8bit" / official_split
        if not image_dir.is_dir():
            msg = (
                f"Cityscapes image directory {image_dir} not found. Download leftImg8bit_trainvaltest.zip from "
                "https://www.cityscapes-dataset.com/ and set dataset.params.root to the extraction directory."
            )
            raise DatasetError(msg)
        available = sorted(p.name for p in image_dir.iterdir() if p.is_dir())
        selected = available if cities is None else cities
        unknown = sorted(set(selected) - set(available))
        if unknown:
            msg = f"Cities {unknown} not found in {image_dir}; available: {available}."
            raise DatasetError(msg)
        ids = []
        for city in selected:
            for image_path in sorted((image_dir / city).glob("*_leftImg8bit.png")):
                stem = image_path.name.removesuffix("_leftImg8bit.png")
                gt_path = self.root / "gtFine" / official_split / city / f"{stem}_gtFine_instanceIds.png"
                if self.annotation_format == "instance_ids" and not gt_path.is_file():
                    msg = f"Missing annotation {gt_path} for image {image_path}."
                    raise DatasetError(msg)
                self._index[stem] = {"image": image_path, "instance_ids": gt_path, "split": Path(official_split)}
                ids.append(stem)
        return ids

    def sample_ids(self, split: str) -> list[str]:
        """Sample ids ``<city>_<sequence>_<frame>`` of a benchmark split."""
        if split not in self.splits:
            msg = f"Unknown split {split!r}; available: {self.split_names()}."
            raise DatasetError(msg)
        if split not in self._split_ids:
            spec = self.splits[split]
            self._split_ids[split] = sorted(self._discover(spec.get("split", "val"), spec.get("cities")))
        return self._split_ids[split]

    def sequence_id(self, sample_id: str) -> str:
        """``<city>_<sequence>``: all frames of one recording sequence."""
        city, sequence, _ = sample_id.rsplit("_", 2)
        return f"{city}_{sequence}"

    def _official_json(self, official_split: str) -> dict[str, Any]:
        if official_split not in self._panoptic_json:
            candidates = [
                self.root / "gtFine" / f"cityscapes_panoptic_{official_split}{suffix}.json"
                for suffix in ("", "_trainId")
            ]
            path = next((c for c in candidates if c.is_file()), None)
            if path is None:
                msg = (
                    f"None of {[str(c) for c in candidates]} found. Create it with the official converter: "
                    "python -m cityscapesscripts.preparation.createPanopticImgs "
                    f"--dataset-folder {self.root / 'gtFine'} --output-folder {self.root / 'gtFine'}"
                )
                raise DatasetError(msg)
            data = json.loads(path.read_text())
            data["_png_dir"] = str(path.with_suffix(""))
            category_map = {}
            for category in data["categories"]:
                try:
                    category_map[category["id"]] = CITYSCAPES_CATEGORIES.by_name(category["name"]).id
                except KeyError:
                    continue
            data["_category_map"] = category_map
            data["_by_image"] = {a["image_id"]: a for a in data["annotations"]}
            self._panoptic_json[official_split] = data
        return self._panoptic_json[official_split]

    def load(self, sample_id: str) -> DatasetSample:
        """Load image and panoptic ground truth of one sample."""
        if sample_id not in self._index:
            for split in self.split_names():
                self.sample_ids(split)
        if sample_id not in self._index:
            msg = f"Unknown Cityscapes sample {sample_id!r}."
            raise DatasetError(msg)
        entry = self._index[sample_id]
        image = np.asarray(Image.open(entry["image"]).convert("RGB"), dtype=np.uint8)
        official_split = str(entry["split"])
        if self.annotation_format == "instance_ids":
            ids = np.asarray(Image.open(entry["instance_ids"]), dtype=np.int64)
            gt = panoptic_from_instance_ids(ids)
            source = {"image": str(entry["image"]), "annotation": str(entry["instance_ids"])}
        else:
            data = self._official_json(official_split)
            annotation = data["_by_image"].get(sample_id)
            if annotation is None:
                msg = f"No panoptic annotation for {sample_id} in the official JSON."
                raise DatasetError(msg)
            png = Path(data["_png_dir"]) / annotation["file_name"]
            gt = read_official_panoptic(png, annotation["segments_info"], data["_category_map"])
            source = {"image": str(entry["image"]), "annotation": str(png)}
        if gt.segment_map.shape != image.shape[:2]:
            msg = f"{sample_id}: annotation shape {gt.segment_map.shape} differs from image shape {image.shape[:2]}."
            raise DatasetError(msg)
        city = sample_id.split("_", 1)[0]
        return DatasetSample(
            sample_id=sample_id,
            image=image,
            ground_truth=gt,
            metadata=SampleMetadata(sequence_id=self.sequence_id(sample_id), scenario=city, source=source),
        )

    def describe(self) -> dict[str, Any]:
        """Description including the split definition."""
        return super().describe() | {
            "root": str(self.root),
            "split_definition": self.splits,
            "annotation_format": self.annotation_format,
            "note": "Local protocol on the official val split, split by city; not the official test benchmark.",
        }


__all__ = [
    "CITYSCAPES_CATEGORIES",
    "CITYSCAPES_LABELS",
    "CityscapesPanopticDataset",
    "panoptic_from_instance_ids",
    "read_official_panoptic",
]
