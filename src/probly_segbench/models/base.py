"""Model adapter interface.

The benchmark engine talks to every model through :class:`SegmentationModelAdapter`. Only the adapter knows how the
model is loaded, which inputs it expects and how its outputs map to benchmark categories. Uncertainty methods that
need more than a black-box ``predict`` (e.g. to transform layers) require the richer
:class:`~probly_segbench.models.mask_classification.MaskClassificationAdapter` interface; compatibility is checked
explicitly by each method.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    import numpy as np

    from probly_segbench.structures import CategorySet, PanopticPrediction


class ModelError(RuntimeError):
    """Raised when a model cannot be loaded or its outputs cannot be mapped to the benchmark format."""


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    """What an adapter offers to uncertainty methods.

    Attributes:
        architecture: Output family, e.g. ``"mask_classification"`` (queries with class logits and mask logits).
        backend: Deep learning backend of the underlying model (``"torch"``).
        exposes_module: Whether the underlying ``torch.nn.Module`` is accessible for transformations.
        feature_caching: Whether the forward pass is split into a deterministic ``encode`` and a ``decode`` step, so
            that stochastic methods can re-run only the decoder.
        stochastic_head: Dotted module path (relative to the adapter's module) of the decoder part that is re-run in
            ``decode`` and may be transformed by stochastic methods; ``None`` if not available.
        native_confidence: Description of the native per-segment confidence.
    """

    architecture: str
    backend: str = "torch"
    exposes_module: bool = False
    feature_caching: bool = False
    stochastic_head: str | None = None
    native_confidence: str = "not provided"

    def to_dict(self) -> dict[str, Any]:
        """JSON serializable representation."""
        return asdict(self)


class SegmentationModelAdapter(ABC):
    """Base class of all model adapters.

    Lifecycle used by the engine: ``__init__`` (cheap, no weights) -> :meth:`bind_categories` ->
    :meth:`load` -> any number of :meth:`predict` calls -> :meth:`unload`.

    Args:
        checkpoint: Model identifier or path (adapter specific).
        device: ``"auto"`` (CUDA if available, else CPU), ``"cpu"``, ``"cuda"`` or ``"cuda:<i>"``.
    """

    name: ClassVar[str] = "model"

    def __init__(self, checkpoint: str | None = None, device: str = "auto") -> None:
        """Store the configuration; weights are loaded in :meth:`load`."""
        self.checkpoint = checkpoint
        self.requested_device = device
        self.device = "cpu"
        self.categories: CategorySet | None = None

    @property
    @abstractmethod
    def capabilities(self) -> ModelCapabilities:
        """Capabilities of this adapter."""

    @abstractmethod
    def bind_categories(self, categories: CategorySet) -> list[str]:
        """Map the model's classes onto the benchmark categories of the dataset.

        Returns:
            Warnings, e.g. benchmark categories the model cannot predict.

        Raises:
            ModelError: If a model class cannot be mapped.
        """

    @abstractmethod
    def load(self) -> None:
        """Load weights and move the model to the device."""

    def unload(self) -> None:  # noqa: B027
        """Release the model (default: nothing to do)."""

    @abstractmethod
    def predict(self, image: np.ndarray) -> PanopticPrediction:
        """Native panoptic prediction for one ``uint8`` RGB image of shape ``(H, W, 3)``."""

    def describe(self) -> dict[str, Any]:
        """JSON serializable description (checkpoint, revision, parameters, score definition)."""
        return {
            "adapter": type(self).__name__,
            "name": self.name,
            "checkpoint": self.checkpoint,
            "device": self.device,
            "capabilities": self.capabilities.to_dict(),
        }


def resolve_device(device: str) -> str:
    """Resolve ``"auto"`` to ``"cuda"`` or ``"cpu"`` and validate explicit CUDA requests.

    Raises:
        ModelError: If CUDA is requested but unavailable.
    """
    import torch  # noqa: PLC0415

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        msg = f"Device {device!r} requested but CUDA is not available."
        raise ModelError(msg)
    return device


__all__ = ["ModelCapabilities", "ModelError", "SegmentationModelAdapter", "resolve_device"]
