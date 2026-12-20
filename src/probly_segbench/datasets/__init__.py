"""Dataset adapters."""

from probly_segbench.datasets.base import DatasetError, SegmentationDataset, check_disjoint_splits
from probly_segbench.datasets.cityscapes import CITYSCAPES_CATEGORIES, CityscapesPanopticDataset
from probly_segbench.datasets.synthetic import SYNTHETIC_CATEGORIES, SyntheticPanopticDataset

__all__ = [
    "CITYSCAPES_CATEGORIES",
    "SYNTHETIC_CATEGORIES",
    "CityscapesPanopticDataset",
    "DatasetError",
    "SegmentationDataset",
    "SyntheticPanopticDataset",
    "check_disjoint_splits",
]
