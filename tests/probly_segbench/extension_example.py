"""Minimal custom components, referenced from docs/segbench/extending.md (kept runnable by test_extension.py).

Importing this module registers ``stripes`` (dataset), ``color_rule`` (model adapter) and ``power_calibration``
(uncertainty method). From the CLI: ``python -m probly_segbench --plugin tests.probly_segbench.extension_example
run --config my_config.yaml``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from probly_segbench import (
    CategoryInfo,
    CategorySet,
    DatasetSample,
    PanopticAnnotation,
    PanopticPrediction,
    PredictedSegment,
    SampleMetadata,
    SegmentInfo,
    register_dataset,
    register_method,
    register_model,
)
from probly_segbench.datasets.base import DatasetError, SegmentationDataset
from probly_segbench.evaluation.panoptic import match_image
from probly_segbench.methods.base import Compatibility, UncertaintyMethod
from probly_segbench.models.base import ModelCapabilities, SegmentationModelAdapter

if TYPE_CHECKING:
    from collections.abc import Iterable

# --- 1. Dataset adapter -------------------------------------------------------------------------------------------

STRIPE_CATEGORIES = CategorySet(
    (
        CategoryInfo(0, "road", is_thing=False, color=(128, 64, 128)),
        CategoryInfo(1, "car", is_thing=True, color=(0, 0, 142)),
    )
)


@register_dataset("stripes")
class StripesDataset(SegmentationDataset):
    """Road images with 1-3 vertical cars; image i of a split is fully determined by (split, i)."""

    name: ClassVar[str] = "stripes"

    def __init__(self, sizes: dict[str, int] | None = None) -> None:
        """Number of images per split."""
        self.sizes = sizes or {"calibration": 4, "evaluation": 6}

    @property
    def categories(self) -> CategorySet:
        """Benchmark categories."""
        return STRIPE_CATEGORIES

    def split_names(self) -> list[str]:
        """Split names."""
        return list(self.sizes)

    def sample_ids(self, split: str) -> list[str]:
        """``<split>-<i>``."""
        if split not in self.sizes:
            msg = f"Unknown split {split!r}"
            raise DatasetError(msg)
        return [f"{split}-{i}" for i in range(self.sizes[split])]

    def load(self, sample_id: str) -> DatasetSample:
        """Image (H, W, 3) uint8 and panoptic ground truth (H, W) int32, 0 = void."""
        split, index = sample_id.rsplit("-", 1)
        if split not in self.sizes or not 0 <= int(index) < self.sizes[split]:
            msg = f"Unknown sample {sample_id!r}"
            raise DatasetError(msg)
        rng = np.random.default_rng([self.split_names().index(split), int(index)])
        image = np.full((32, 48, 3), 90, dtype=np.uint8)
        segment_map = np.full((32, 48), 1, dtype=np.int32)  # segment 1 = road
        segments = [SegmentInfo(1, 0, is_thing=False)]
        for k in range(int(rng.integers(1, 4))):
            x = 4 + 14 * k
            red = int(rng.integers(140, 256))  # dull red cars are harder for the color rule below
            image[8:24, x : x + 8] = (red, 20, 20)
            segment_map[8:24, x : x + 8] = k + 2
            segments.append(SegmentInfo(k + 2, 1, is_thing=True))
        for s in segments:
            s.area = int((segment_map == s.segment_id).sum())
        return DatasetSample(sample_id, image, PanopticAnnotation(segment_map, segments), SampleMetadata(split=split))


# --- 2. Model adapter (black box: only predict) -------------------------------------------------------------------


@register_model("color_rule")
class ColorRuleAdapter(SegmentationModelAdapter):
    """Toy black-box model: red pixels are cars, everything else is road.

    Confidence of a car = mean redness of its pixels. Any model that outputs a panoptic map and segment scores can be
    wrapped like this; methods that need internals (MC Dropout) will report it as unsupported.
    """

    name: ClassVar[str] = "color_rule"

    def __init__(self, red_threshold: int = 150, device: str = "cpu") -> None:
        """Store parameters; nothing to load."""
        super().__init__(checkpoint=None, device=device)
        self.red_threshold = red_threshold
        self.ids: dict[str, int] = {}

    @property
    def capabilities(self) -> ModelCapabilities:
        """Black box: no module, no feature caching."""
        return ModelCapabilities(architecture="rule", backend="numpy", native_confidence="mean redness")

    def bind_categories(self, categories: CategorySet) -> list[str]:
        """Map the model's classes to benchmark categories by name."""
        self.ids = {name: categories.by_name(name).id for name in ("road", "car")}
        return []

    def load(self) -> None:
        """Nothing to load."""

    def predict(self, image: np.ndarray) -> PanopticPrediction:
        """Connected red column blocks become car instances."""
        red = image[..., 0].astype(np.int32)
        car = red >= self.red_threshold
        segment_map = np.where(car | (red < 120), 1, 0).astype(np.int32)  # dull red -> unassigned (0)
        segments = [PredictedSegment(1, self.ids["road"], False, 0, confidence=0.9)]
        columns = np.flatnonzero(car.any(axis=0))
        if len(columns):
            groups = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
            for k, cols in enumerate(groups):
                mask = np.zeros_like(car)
                mask[:, cols] = car[:, cols]
                segment_map[mask] = k + 2
                confidence = float(red[mask].mean() / 255.0)
                segments.append(PredictedSegment(k + 2, self.ids["car"], True, 0, confidence=confidence))
        for s in segments:
            s.area = int((segment_map == s.segment_id).sum())
        return PanopticPrediction(segment_map, [s for s in segments if s.area > 0])


# --- 3. Uncertainty method using calibration data -----------------------------------------------------------------


@register_method("power_calibration")
class PowerCalibration(UncertaintyMethod):
    """Post-hoc recalibration ``confidence' = confidence ** a`` with ``a`` fitted on calibration data (Brier)."""

    name: ClassVar[str] = "power_calibration"
    requires_calibration_data: ClassVar[bool] = True

    def __init__(self, grid: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)) -> None:
        """Candidate exponents."""
        self.grid = grid
        self.exponent = 1.0

    def check_compatibility(self, adapter: SegmentationModelAdapter) -> Compatibility:
        """Works with every adapter whose native prediction has confidences."""
        if adapter.capabilities.native_confidence == "not provided":
            return Compatibility("unsupported", ("the model provides no segment confidence",))
        return Compatibility("supported")

    def prepare(
        self, adapter: SegmentationModelAdapter, calibration_samples: Iterable[DatasetSample] | None = None
    ) -> dict[str, Any]:
        """Fit the exponent on segment-level TP/FP labels of the calibration split."""
        confidence, correct = [], []
        categories = STRIPE_CATEGORIES  # in real code: the dataset categories bound to the adapter
        for sample in calibration_samples or []:
            prediction = adapter.predict(sample.image)
            match = match_image(sample.ground_truth, prediction, categories)
            by_id = {s.segment_id: s for s in prediction.segments}
            for m in match.predictions:
                if m.status != "ignored" and by_id[m.segment_id].confidence is not None:
                    confidence.append(by_id[m.segment_id].confidence)
                    correct.append(m.status == "tp")
        c, y = np.asarray(confidence), np.asarray(correct, dtype=float)
        if len(c):
            self.exponent = min(self.grid, key=lambda a: float(np.mean((c**a - y) ** 2)))
        return {"exponent": self.exponent, "num_calibration_segments": len(c)}

    def predict(self, adapter: SegmentationModelAdapter, image: np.ndarray, seed: int) -> PanopticPrediction:
        """Native prediction with recalibrated confidence; uncertainty = 1 - confidence."""
        del seed
        prediction = adapter.predict(image)
        for s in prediction.segments:
            if s.confidence is not None:
                s.confidence = float(s.confidence**self.exponent)
                s.uncertainty = 1.0 - s.confidence
        return prediction

    def describe(self) -> dict[str, Any]:
        """Score definitions shown in the report."""
        return {
            "name": self.name,
            "evaluated_mask": "native deterministic panoptic prediction",
            "confidence": f"native confidence ** a, a = {self.exponent} fitted on calibration data (Brier)",
            "uncertainty": "1 - confidence",
        }
