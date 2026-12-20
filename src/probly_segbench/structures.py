"""Core data types shared by datasets, model adapters, methods and evaluators.

Conventions used throughout the benchmark:

* Images are ``numpy.ndarray`` of shape ``(H, W, 3)``, dtype ``uint8``, RGB channel order, values in ``[0, 255]``.
  Index convention is ``image[row, column]``, i.e. ``(y, x)``.
* Segment maps are ``numpy.ndarray`` of shape ``(H, W)``, dtype ``int32``. Each value is a *segment id*.
  The value ``0`` is reserved: in ground truth it marks void / unlabeled pixels, in predictions it marks pixels that
  were not assigned to any segment. Segment ids are only unique within one map; they carry no class information.
* Category ids are *benchmark category ids* defined by the dataset's :class:`CategorySet`. For Cityscapes these are
  the official 19 evaluation ``trainId`` values (0 = road, ..., 18 = bicycle). Model-internal class indices are
  mapped to benchmark category ids inside the model adapter and never leave it.
* Uncertainty scores follow "higher means more uncertain". Confidence scores are in ``[0, 1]`` and follow
  "higher means more confident". A missing value is ``None`` (or an absent dictionary key), never ``0``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

VOID_SEGMENT_ID = 0
"""Segment id reserved for void (ground truth) or unassigned (prediction) pixels."""


@dataclass(frozen=True, slots=True)
class CategoryInfo:
    """A benchmark category.

    Attributes:
        id: Benchmark category id (non-negative integer, unique within a :class:`CategorySet`).
        name: Human readable name, also used to map model classes onto benchmark categories.
        is_thing: ``True`` for countable object classes evaluated per instance, ``False`` for stuff classes.
        color: RGB color used for visualizations.
    """

    id: int
    name: str
    is_thing: bool
    color: tuple[int, int, int] = (128, 128, 128)


@dataclass(frozen=True)
class CategorySet:
    """An ordered collection of benchmark categories.

    Attributes:
        categories: The categories. Ids must be unique.
    """

    categories: tuple[CategoryInfo, ...]

    def __post_init__(self) -> None:
        """Validate that category ids and names are unique."""
        ids = [c.id for c in self.categories]
        if len(set(ids)) != len(ids):
            msg = f"Category ids must be unique, got {ids}."
            raise ValueError(msg)
        names = [c.name for c in self.categories]
        if len(set(names)) != len(names):
            msg = f"Category names must be unique, got {names}."
            raise ValueError(msg)

    def __iter__(self) -> Iterator[CategoryInfo]:
        """Iterate over the categories."""
        return iter(self.categories)

    def __len__(self) -> int:
        """Return the number of categories."""
        return len(self.categories)

    def __contains__(self, category_id: object) -> bool:
        """Return whether a category id is part of the set."""
        return any(c.id == category_id for c in self.categories)

    def by_id(self, category_id: int) -> CategoryInfo:
        """Return the category with the given id.

        Raises:
            KeyError: If no category has this id.
        """
        for category in self.categories:
            if category.id == category_id:
                return category
        msg = f"Unknown category id {category_id}."
        raise KeyError(msg)

    def by_name(self, name: str) -> CategoryInfo:
        """Return the category with the given (case-insensitive) name.

        Raises:
            KeyError: If no category has this name.
        """
        key = name.strip().lower()
        for category in self.categories:
            if category.name.lower() == key:
                return category
        msg = f"Unknown category name {name!r}."
        raise KeyError(msg)

    @property
    def ids(self) -> list[int]:
        """All category ids in order."""
        return [c.id for c in self.categories]

    @property
    def thing_ids(self) -> set[int]:
        """Ids of thing categories."""
        return {c.id for c in self.categories if c.is_thing}

    @property
    def stuff_ids(self) -> set[int]:
        """Ids of stuff categories."""
        return {c.id for c in self.categories if not c.is_thing}


@dataclass(slots=True)
class SegmentInfo:
    """Metadata of one ground-truth segment.

    Attributes:
        segment_id: Id of the segment in :attr:`PanopticAnnotation.segment_map` (``> 0``).
        category_id: Benchmark category id.
        is_thing: Whether the category is a thing category.
        area: Number of pixels of the segment, or ``None`` if not computed.
        is_crowd: Crowd regions (a group of things without individual instance annotation) are neither true
            positives nor false negatives; predictions overlapping them are not counted as false positives.
    """

    segment_id: int
    category_id: int
    is_thing: bool
    area: int | None = None
    is_crowd: bool = False


@dataclass(slots=True)
class PanopticAnnotation:
    """Ground-truth panoptic segmentation of one image.

    Attributes:
        segment_map: ``int32`` array of shape ``(H, W)``; ``0`` marks void pixels that are not evaluated.
        segments: One :class:`SegmentInfo` per non-zero segment id present in ``segment_map``.
    """

    segment_map: np.ndarray
    segments: list[SegmentInfo]

    def validate(self) -> None:
        """Check internal consistency.

        Raises:
            ValueError: If the map has a wrong shape/dtype or segment ids are inconsistent.
        """
        _validate_segment_map(self.segment_map, "ground truth")
        _validate_segment_ids(self.segment_map, [s.segment_id for s in self.segments], "ground truth")


@dataclass(slots=True)
class SampleMetadata:
    """Optional descriptive information about a sample.

    Attributes:
        split: Benchmark split name the sample belongs to (e.g. ``"evaluation"``).
        sequence_id: Identifier of a temporally/spatially correlated group (e.g. a Cityscapes city+sequence).
            Splits are checked to be disjoint with respect to this id.
        scenario: Free-form scenario label used to group results (e.g. a city or a weather condition).
        environment: Additional environment descriptors (weather, lighting, ...).
        ood_label: ``1`` if the image is considered out-of-distribution, ``0`` if in-distribution, ``None`` if
            unknown. Only used by the image-level OOD evaluation.
        source: Free-form provenance information (e.g. file paths).
    """

    split: str | None = None
    sequence_id: str | None = None
    scenario: str | None = None
    environment: dict[str, Any] = field(default_factory=dict)
    ood_label: int | None = None
    source: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class DatasetSample:
    """One benchmark sample.

    Attributes:
        sample_id: Identifier unique within the dataset.
        image: ``uint8`` RGB array of shape ``(H, W, 3)``.
        ground_truth: Panoptic ground truth with the same ``(H, W)`` as ``image``.
        metadata: Optional metadata.
    """

    sample_id: str
    image: np.ndarray
    ground_truth: PanopticAnnotation
    metadata: SampleMetadata = field(default_factory=SampleMetadata)

    @property
    def height(self) -> int:
        """Image height in pixels."""
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        """Image width in pixels."""
        return int(self.image.shape[1])

    def validate(self) -> None:
        """Validate image and ground truth.

        Raises:
            ValueError: If shapes, dtypes or ids are inconsistent.
        """
        if self.image.ndim != 3 or self.image.shape[2] != 3 or self.image.dtype != np.uint8:
            msg = (
                f"Sample {self.sample_id}: image must be uint8 of shape (H, W, 3), "
                f"got {self.image.dtype} {self.image.shape}."
            )
            raise ValueError(msg)
        self.ground_truth.validate()
        if self.ground_truth.segment_map.shape != self.image.shape[:2]:
            msg = (
                f"Sample {self.sample_id}: ground truth shape {self.ground_truth.segment_map.shape} does not match "
                f"image shape {self.image.shape[:2]}."
            )
            raise ValueError(msg)


@dataclass(slots=True)
class PredictedSegment:
    """One predicted panoptic segment.

    Attributes:
        segment_id: Id of the segment in :attr:`PanopticPrediction.segment_map` (``> 0``).
        category_id: Benchmark category id.
        is_thing: Whether the category is a thing category.
        area: Number of pixels of the segment.
        confidence: Confidence in ``[0, 1]`` that this segment is correct, as defined by the producing method,
            or ``None`` if the method provides none. Not necessarily calibrated.
        uncertainty: The method's primary segment-level uncertainty score (higher = more uncertain), or ``None``.
        components: Named uncertainty components (e.g. ``"total_entropy"``, ``"mutual_information"``). A component
            the method cannot provide is absent, never set to ``0``.
        source_queries: Indices of the model queries whose pixels form this segment (several for merged stuff).
    """

    segment_id: int
    category_id: int
    is_thing: bool
    area: int
    confidence: float | None = None
    uncertainty: float | None = None
    components: dict[str, float] = field(default_factory=dict)
    source_queries: tuple[int, ...] = ()


@dataclass(slots=True)
class PanopticPrediction:
    """Unified panoptic prediction format consumed by all evaluators.

    Attributes:
        segment_map: ``int32`` array of shape ``(H, W)`` in original image resolution. ``0`` = unassigned.
        segments: One entry per non-zero id present in ``segment_map``.
        pixel_uncertainty: Optional pixel-wise uncertainty maps of shape ``(H, W)``, ``float32``, keyed by
            component name. Only present when the method actually computes pixel-wise uncertainty.
        timings: Wall clock durations in seconds of the prediction phases (see :mod:`probly_segbench.runtime`).
        metadata: Method specific diagnostics (JSON serializable values only).
    """

    segment_map: np.ndarray
    segments: list[PredictedSegment]
    pixel_uncertainty: dict[str, np.ndarray] | None = None
    timings: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self, height: int, width: int, categories: CategorySet) -> None:
        """Check that the prediction follows the format contract.

        Args:
            height: Expected image height.
            width: Expected image width.
            categories: Benchmark categories the prediction may use.

        Raises:
            ValueError: If the prediction violates the contract.
        """
        _validate_segment_map(self.segment_map, "prediction")
        if self.segment_map.shape != (height, width):
            msg = f"Prediction shape {self.segment_map.shape} does not match image shape {(height, width)}."
            raise ValueError(msg)
        _validate_segment_ids(self.segment_map, [s.segment_id for s in self.segments], "prediction")
        for segment in self.segments:
            if segment.category_id not in categories:
                msg = f"Predicted segment {segment.segment_id} has unknown category id {segment.category_id}."
                raise ValueError(msg)
            if segment.confidence is not None and not (0.0 <= segment.confidence <= 1.0):
                msg = f"Segment {segment.segment_id}: confidence {segment.confidence} outside [0, 1]."
                raise ValueError(msg)
        for name, value in (self.pixel_uncertainty or {}).items():
            if value.shape != (height, width):
                msg = f"Pixel uncertainty {name!r} has shape {value.shape}, expected {(height, width)}."
                raise ValueError(msg)


def _validate_segment_map(segment_map: np.ndarray, what: str) -> None:
    if not isinstance(segment_map, np.ndarray) or segment_map.ndim != 2:
        msg = f"The {what} segment map must be a 2D numpy array."
        raise ValueError(msg)
    if not np.issubdtype(segment_map.dtype, np.integer):
        msg = f"The {what} segment map must have an integer dtype, got {segment_map.dtype}."
        raise ValueError(msg)
    if segment_map.size and segment_map.min() < 0:
        msg = f"The {what} segment map contains negative ids."
        raise ValueError(msg)


def _validate_segment_ids(segment_map: np.ndarray, listed_ids: Iterable[int], what: str) -> None:
    listed = list(listed_ids)
    if len(set(listed)) != len(listed):
        msg = f"Duplicate segment ids in the {what} segment list: {listed}."
        raise ValueError(msg)
    if VOID_SEGMENT_ID in listed:
        msg = f"Segment id {VOID_SEGMENT_ID} is reserved and must not be listed ({what})."
        raise ValueError(msg)
    present = {int(v) for v in np.unique(segment_map)} - {VOID_SEGMENT_ID}
    missing_info = present - set(listed)
    if missing_info:
        msg = f"The {what} segment map contains ids without segment info: {sorted(missing_info)}."
        raise ValueError(msg)
    missing_pixels = set(listed) - present
    if missing_pixels:
        msg = f"The {what} segment list contains ids without pixels: {sorted(missing_pixels)}."
        raise ValueError(msg)


__all__ = [
    "VOID_SEGMENT_ID",
    "CategoryInfo",
    "CategorySet",
    "DatasetSample",
    "PanopticAnnotation",
    "PanopticPrediction",
    "PredictedSegment",
    "SampleMetadata",
    "SegmentInfo",
]
