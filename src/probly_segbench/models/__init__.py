"""Model adapters.

Only the framework-independent interface is imported here; concrete adapters (which import ``torch`` and
``transformers``) are imported from their modules or resolved through :mod:`probly_segbench.registry`.
"""

from probly_segbench.models.base import ModelCapabilities, ModelError, SegmentationModelAdapter

__all__ = ["ModelCapabilities", "ModelError", "SegmentationModelAdapter"]
