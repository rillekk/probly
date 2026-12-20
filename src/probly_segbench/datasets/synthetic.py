"""Small procedurally generated panoptic dataset for tests and demos.

The data is fully synthetic and only meant to exercise the benchmark pipeline without large downloads. Results on it
have no meaning for real-world perception.

Scene layout (``H x W`` image): sky (stuff) above a horizon, ground (stuff) below, and a few axis aligned rectangles
of the thing classes ``car`` and ``person``. Every thing instance is painted in one color "shade". Shades are
class specific, except for :data:`AMBIGUOUS_SHADES` which may be used by either class. This makes classification
errors of :class:`~probly_segbench.models.toy.ToyMaskClassifier` possible and predictable. Additional properties:

* a void border of ``void_border`` pixels (segment id ``0``),
* optionally a crowd region of the ``person`` class,
* two splits generated from independent random streams,
* a ``scenario`` per image: ``"clear"`` or ``"noisy"`` (additive Gaussian pixel noise).
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from probly_segbench.datasets.base import DatasetError, SegmentationDataset
from probly_segbench.structures import (
    CategoryInfo,
    CategorySet,
    DatasetSample,
    PanopticAnnotation,
    SampleMetadata,
    SegmentInfo,
)

SYNTHETIC_CATEGORIES = CategorySet(
    (
        CategoryInfo(0, "ground", is_thing=False, color=(128, 64, 128)),
        CategoryInfo(1, "sky", is_thing=False, color=(70, 130, 180)),
        CategoryInfo(2, "car", is_thing=True, color=(0, 0, 142)),
        CategoryInfo(3, "person", is_thing=True, color=(220, 20, 60)),
    )
)

STUFF_COLORS: dict[int, tuple[int, int, int]] = {0: (90, 90, 90), 1: (120, 170, 230)}
"""RGB colors of the stuff categories."""

CLASS_SHADES: dict[int, list[tuple[int, int, int]]] = {
    2: [(200, 30, 30), (230, 90, 40), (170, 20, 60), (240, 140, 20)],
    3: [(30, 60, 200), (20, 140, 210), (60, 30, 160), (10, 200, 170)],
}
"""Unambiguous instance colors per thing category."""

AMBIGUOUS_SHADES: list[tuple[int, int, int]] = [(150, 60, 170), (190, 90, 200)]
"""Instance colors used by both thing categories."""


def all_shades() -> list[tuple[int, int, int]]:
    """All thing shades in a fixed order (class shades first, then ambiguous shades)."""
    return [*CLASS_SHADES[2], *CLASS_SHADES[3], *AMBIGUOUS_SHADES]


class SyntheticPanopticDataset(SegmentationDataset):
    """Procedurally generated panoptic dataset.

    Args:
        splits: Mapping from split name to number of images, e.g. ``{"calibration": 8, "evaluation": 16}``.
        height: Image height in pixels.
        width: Image width in pixels.
        seed: Base random seed; every split uses an independent stream derived from it.
        max_objects: Maximum number of thing instances per image.
        ambiguous_prob: Probability that an instance uses an ambiguous shade.
        noise_prob: Probability that an image belongs to the ``"noisy"`` scenario.
        noise_std: Standard deviation of the pixel noise of noisy images (in ``uint8`` units).
        crowd_prob: Probability that an image contains a crowd region of persons.
        void_border: Width of the void border in pixels.
        ood_scenario: If set, images of this scenario get ``ood_label = 1`` and all others ``0``. Only for
            exercising the OOD evaluation; noise is a distribution shift, not a semantic novelty.
    """

    name: ClassVar[str] = "synthetic"

    def __init__(
        self,
        splits: dict[str, int] | None = None,
        height: int = 96,
        width: int = 128,
        seed: int = 0,
        max_objects: int = 5,
        ambiguous_prob: float = 0.25,
        noise_prob: float = 0.3,
        noise_std: float = 40.0,
        crowd_prob: float = 0.2,
        void_border: int = 2,
        ood_scenario: str | None = None,
    ) -> None:
        """Initialize the dataset; images are generated lazily and deterministically."""
        self.splits = dict(splits or {"calibration": 8, "evaluation": 16})
        if any(n < 0 for n in self.splits.values()):
            msg = "Split sizes must be non-negative."
            raise DatasetError(msg)
        if height < 32 or width < 32:
            msg = "Synthetic images must be at least 32x32 pixels."
            raise DatasetError(msg)
        self.height, self.width, self.seed = height, width, seed
        self.max_objects, self.ambiguous_prob = max_objects, ambiguous_prob
        self.noise_prob, self.noise_std, self.crowd_prob = noise_prob, noise_std, crowd_prob
        self.void_border, self.ood_scenario = void_border, ood_scenario

    @property
    def categories(self) -> CategorySet:
        """The four synthetic categories."""
        return SYNTHETIC_CATEGORIES

    def split_names(self) -> list[str]:
        """Configured split names."""
        return list(self.splits)

    def sample_ids(self, split: str) -> list[str]:
        """Ids ``<split>_<index>``."""
        if split not in self.splits:
            msg = f"Unknown split {split!r}; available: {self.split_names()}."
            raise DatasetError(msg)
        return [f"{split}_{i:04d}" for i in range(self.splits[split])]

    def sequence_id(self, sample_id: str) -> str | None:
        """Every synthetic image is independent; it forms its own sequence."""
        return sample_id

    def load(self, sample_id: str) -> DatasetSample:
        """Generate the sample deterministically from its id."""
        split, _, index_str = sample_id.rpartition("_")
        if split not in self.splits or not index_str.isdigit() or int(index_str) >= self.splits[split]:
            msg = f"Unknown sample id {sample_id!r}."
            raise DatasetError(msg)
        split_index = list(self.splits).index(split)
        rng = np.random.default_rng([self.seed, split_index, int(index_str)])
        return self._generate(sample_id, rng)

    def _generate(self, sample_id: str, rng: np.random.Generator) -> DatasetSample:
        h, w = self.height, self.width
        image = np.zeros((h, w, 3), dtype=np.float64)
        seg = np.zeros((h, w), dtype=np.int32)
        horizon = int(rng.integers(h // 3, h // 2))
        image[:horizon] = STUFF_COLORS[1]
        image[horizon:] = STUFF_COLORS[0]
        seg[:horizon] = 1
        seg[horizon:] = 2
        segments = [SegmentInfo(1, 1, is_thing=False), SegmentInfo(2, 0, is_thing=False)]
        next_id = 3

        if rng.random() < self.crowd_prob:
            ch, cw = int(rng.integers(h // 6, h // 4)), int(rng.integers(w // 5, w // 3))
            y0, x0 = int(rng.integers(horizon, h - ch)), int(rng.integers(0, w - cw))
            image[y0 : y0 + ch, x0 : x0 + cw] = CLASS_SHADES[3][0]
            seg[y0 : y0 + ch, x0 : x0 + cw] = next_id
            segments.append(SegmentInfo(next_id, 3, is_thing=True, is_crowd=True))
            next_id += 1

        for _ in range(int(rng.integers(1, self.max_objects + 1))):
            category = int(rng.choice([2, 3]))
            if rng.random() < self.ambiguous_prob:
                shade = AMBIGUOUS_SHADES[int(rng.integers(len(AMBIGUOUS_SHADES)))]
            else:
                shade = CLASS_SHADES[category][int(rng.integers(len(CLASS_SHADES[category])))]
            oh = int(rng.integers(h // 8, h // 3))
            ow = int(rng.integers(w // 10, w // 4)) if category == 3 else int(rng.integers(w // 6, w // 3))
            y0 = int(rng.integers(max(horizon - oh // 2, 0), h - oh))
            x0 = int(rng.integers(0, w - ow))
            image[y0 : y0 + oh, x0 : x0 + ow] = shade
            seg[y0 : y0 + oh, x0 : x0 + ow] = next_id
            segments.append(SegmentInfo(next_id, category, is_thing=True))
            next_id += 1

        noisy = rng.random() < self.noise_prob
        if noisy:
            image += rng.normal(0.0, self.noise_std, size=image.shape)
        b = self.void_border
        if b > 0:
            seg[:b], seg[-b:], seg[:, :b], seg[:, -b:] = 0, 0, 0, 0

        present = set(np.unique(seg).tolist())
        kept = []
        for s in segments:
            if s.segment_id in present:
                s.area = int((seg == s.segment_id).sum())
                kept.append(s)
        scenario = "noisy" if noisy else "clear"
        ood = None if self.ood_scenario is None else int(scenario == self.ood_scenario)
        return DatasetSample(
            sample_id=sample_id,
            image=np.clip(image, 0, 255).astype(np.uint8),
            ground_truth=PanopticAnnotation(seg, kept),
            metadata=SampleMetadata(sequence_id=sample_id, scenario=scenario, ood_label=ood),
        )

    def describe(self) -> dict[str, Any]:
        """Description including the generator parameters."""
        return super().describe() | {
            "parameters": {
                "height": self.height,
                "width": self.width,
                "seed": self.seed,
                "max_objects": self.max_objects,
                "ambiguous_prob": self.ambiguous_prob,
                "noise_prob": self.noise_prob,
                "noise_std": self.noise_std,
                "crowd_prob": self.crowd_prob,
                "void_border": self.void_border,
            },
            "note": "Procedurally generated test data; results carry no real-world meaning.",
        }


__all__ = ["SYNTHETIC_CATEGORIES", "SyntheticPanopticDataset", "all_shades"]
