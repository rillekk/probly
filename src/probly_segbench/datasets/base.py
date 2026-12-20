"""Dataset adapter interface and split utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from probly_segbench.structures import CategorySet, DatasetSample


class DatasetError(ValueError):
    """Raised for missing, inconsistent or invalid dataset files and configurations."""


class SegmentationDataset(ABC):
    """Interface every dataset adapter implements.

    A dataset adapter converts a dataset's native storage format into :class:`~probly_segbench.structures.DatasetSample`
    objects. It defines the benchmark categories and a set of named splits (e.g. ``"calibration"`` and
    ``"evaluation"``). How splits are defined is adapter specific and configured through the adapter's parameters.

    Subclasses must implement :attr:`categories`, :meth:`split_names`, :meth:`sample_ids` and :meth:`load`.
    """

    name: ClassVar[str]

    @property
    @abstractmethod
    def categories(self) -> CategorySet:
        """Benchmark categories of this dataset."""

    @abstractmethod
    def split_names(self) -> list[str]:
        """Names of the configured splits."""

    @abstractmethod
    def sample_ids(self, split: str) -> list[str]:
        """Sorted sample ids of a split.

        Raises:
            DatasetError: If the split does not exist.
        """

    @abstractmethod
    def load(self, sample_id: str) -> DatasetSample:
        """Load one sample.

        Raises:
            DatasetError: If the sample cannot be loaded.
        """

    def sequence_id(self, sample_id: str) -> str | None:  # noqa: ARG002
        """Return the correlation group of a sample without loading it (``None`` if unknown)."""
        return None

    def validate(self) -> list[str]:
        """Check that the configured data is accessible. Returns a list of problems (empty if valid)."""
        problems = []
        for split in self.split_names():
            try:
                if not self.sample_ids(split):
                    problems.append(f"Split {split!r} of dataset {self.name!r} is empty.")
            except DatasetError as error:
                problems.append(str(error))
        return problems

    def iter_split(self, split: str, max_images: int | None = None) -> Iterator[DatasetSample]:
        """Load the samples of a split in sorted order, optionally only the first ``max_images``."""
        ids = self.sample_ids(split)
        if max_images is not None:
            ids = ids[:max_images]
        for sample_id in ids:
            sample = self.load(sample_id)
            sample.metadata.split = split
            sample.validate()
            yield sample

    def describe(self) -> dict[str, Any]:
        """JSON serializable description for the result files."""
        return {
            "name": self.name,
            "splits": {split: len(self.sample_ids(split)) for split in self.split_names()},
            "categories": [
                {"id": c.id, "name": c.name, "is_thing": c.is_thing, "color": list(c.color)} for c in self.categories
            ],
        }


def check_disjoint_splits(dataset: SegmentationDataset, splits: Sequence[str]) -> None:
    """Ensure that splits share neither sample ids nor sequence ids (prevents data leakage).

    Args:
        dataset: The dataset.
        splits: Split names that must be mutually disjoint, e.g. calibration and evaluation.

    Raises:
        DatasetError: If two splits overlap.
    """
    seen_ids: dict[str, str] = {}
    seen_sequences: dict[str, str] = {}
    for split in splits:
        ids = dataset.sample_ids(split)
        if len(set(ids)) != len(ids):
            msg = f"Split {split!r} contains duplicate sample ids."
            raise DatasetError(msg)
        split_sequences: set[str] = set()
        for sample_id in ids:
            if sample_id in seen_ids:
                msg = f"Sample {sample_id!r} is part of split {seen_ids[sample_id]!r} and {split!r} (data leakage)."
                raise DatasetError(msg)
            seen_ids[sample_id] = split
            sequence = dataset.sequence_id(sample_id)
            if sequence is not None:
                if sequence in seen_sequences:
                    msg = (
                        f"Sequence {sequence!r} occurs in split {seen_sequences[sequence]!r} and {split!r}; "
                        "correlated images must stay in one split (data leakage)."
                    )
                    raise DatasetError(msg)
                split_sequences.add(sequence)
        for sequence in split_sequences:
            seen_sequences[sequence] = split


__all__ = ["DatasetError", "SegmentationDataset", "check_disjoint_splits"]
