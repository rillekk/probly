"""Uncertainty method interface.

Methods differ in *when* they act, so the interface exposes separate phases instead of a single ``predict``:

1. :meth:`UncertaintyMethod.check_compatibility`: static check against the adapter's capabilities, before any
   weights are loaded (used by config validation and the compatibility matrix).
2. :meth:`UncertaintyMethod.prepare`: one-time work after the model is loaded, e.g. a probly model transformation,
   fitting on calibration data or fine-tuning. Methods that need labeled calibration data set
   :attr:`UncertaintyMethod.requires_calibration_data`; the engine then passes the calibration split.
3. :meth:`UncertaintyMethod.predict`: per-image inference; may run the model once or several times.
4. :meth:`UncertaintyMethod.cleanup`: undo all changes to the adapter so the next method sees the native model.

A transformation such as MC Dropout is applied in ``prepare`` and used in ``predict``, i.e. before the model
predictions it influences; a post-hoc calibration would fit in ``prepare`` and only rescale scores in ``predict``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy as np

    from probly_segbench.models.base import SegmentationModelAdapter
    from probly_segbench.structures import DatasetSample, PanopticPrediction

type CompatibilityStatus = Literal["supported", "requires_adaptation", "requires_fine_tuning", "unsupported"]


class MethodError(RuntimeError):
    """Raised when a method is misconfigured or cannot be applied to a model."""


@dataclass(frozen=True, slots=True)
class Compatibility:
    """Result of a static compatibility check.

    Attributes:
        status: ``supported`` means the method can run on the adapter without further changes. It does not mean
            that the method was verified experimentally; that is recorded by the benchmark run.
        reasons: Explanations, in particular for every non-supported status.
    """

    status: CompatibilityStatus
    reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def runnable(self) -> bool:
        """Whether the engine may run the combination."""
        return self.status == "supported"


class UncertaintyMethod(ABC):
    """Base class of uncertainty methods. Subclasses validate their parameters in ``__init__``."""

    name: ClassVar[str] = "method"
    requires_calibration_data: ClassVar[bool] = False

    @abstractmethod
    def check_compatibility(self, adapter: SegmentationModelAdapter) -> Compatibility:
        """Check statically (without loaded weights) whether the method can be applied to ``adapter``."""

    def prepare(
        self,
        adapter: SegmentationModelAdapter,
        calibration_samples: Iterable[DatasetSample] | None = None,
    ) -> dict[str, Any]:
        """One-time preparation after the model is loaded.

        Args:
            adapter: The loaded adapter.
            calibration_samples: Labeled calibration samples if :attr:`requires_calibration_data`, else ``None``.

        Returns:
            JSON serializable information about the preparation (recorded in the results).

        Raises:
            MethodError: If the method cannot be applied to the loaded model.
        """
        del adapter, calibration_samples
        return {}

    @abstractmethod
    def predict(self, adapter: SegmentationModelAdapter, image: np.ndarray, seed: int) -> PanopticPrediction:
        """Predict one image.

        Args:
            adapter: The loaded adapter.
            image: ``uint8`` RGB image of shape ``(H, W, 3)``.
            seed: Seed for stochastic methods; the engine derives it from the benchmark seed and the sample id.

        Returns:
            Prediction with segment confidences/uncertainties as defined by :meth:`describe`.
        """

    def cleanup(self, adapter: SegmentationModelAdapter) -> None:  # noqa: B027
        """Undo all changes made in :meth:`prepare` (default: nothing)."""

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """JSON serializable description: parameters, score definitions, evaluated mask, probly functions used."""


__all__ = ["Compatibility", "CompatibilityStatus", "MethodError", "UncertaintyMethod"]
