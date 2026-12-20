"""Native baseline: the unmodified model with its own scores.

* Mask: the model's regular panoptic output (adapter ``predict``).
* ``confidence``: the adapter's native segment score (for mask-classification models the query score, see
  :class:`~probly_segbench.models.mask_classification.MaskClassificationAdapter`).
* ``uncertainty`` (primary): ``1 - confidence``. This is an uncertainty *score*, not a calibrated probability and
  not an estimate of epistemic uncertainty.
* Component ``mean_pixel_entropy`` (mask-classification models only, optional): mean over the segment's pixels of
  the entropy (in nats) of the deterministic per-pixel class distribution
  (:func:`~probly_segbench.models.mask_classification.semantic_probabilities`), computed with
  :func:`probly.quantification.entropy`. It isolates how much of an MC method's gain stems from the pixel-wise score
  itself rather than from sampling.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from probly_segbench.methods.base import Compatibility, MethodError, UncertaintyMethod
from probly_segbench.runtime import timed

if TYPE_CHECKING:
    import torch

    from probly_segbench.models.base import SegmentationModelAdapter
    from probly_segbench.structures import PanopticPrediction


def segment_means(segment_map: np.ndarray, maps: dict[str, np.ndarray]) -> dict[int, dict[str, float]]:
    """Mean of each pixel map over the pixels of each segment.

    Args:
        segment_map: ``int`` array ``(H, W)``; ``0`` is skipped.
        maps: Float arrays of shape ``(H, W)``.

    Returns:
        ``{segment_id: {map_name: mean}}``.
    """
    flat = segment_map.ravel().astype(np.int64)
    counts = np.bincount(flat)
    result: dict[int, dict[str, float]] = {}
    sums = {
        name: np.bincount(flat, weights=value.ravel().astype(np.float64), minlength=len(counts))
        for name, value in maps.items()
    }
    for segment_id in np.nonzero(counts)[0].tolist():
        if segment_id == 0:
            continue
        result[segment_id] = {name: float(s[segment_id] / counts[segment_id]) for name, s in sums.items()}
    return result


def pixel_maps_to_image(maps: dict[str, torch.Tensor], prepared: Any) -> dict[str, np.ndarray]:  # noqa: ANN401
    """Upsample cropped low-resolution ``(h, w)`` maps to the original image size as ``float32`` numpy arrays."""
    import torch  # noqa: PLC0415

    from probly_segbench.models.mask_classification import upsample_to_image  # noqa: PLC0415

    names = list(maps)
    stacked = torch.stack([maps[n].float() for n in names])
    up = upsample_to_image(stacked, prepared, from_padded=False).cpu().numpy().astype(np.float32)
    return {n: up[i] for i, n in enumerate(names)}


class NativeMethod(UncertaintyMethod):
    """Native baseline.

    Args:
        pixel_entropy: Also compute the deterministic pixel entropy component (mask-classification models only).
    """

    name: ClassVar[str] = "native"

    def __init__(self, pixel_entropy: bool = True) -> None:
        """Store parameters."""
        if not isinstance(pixel_entropy, bool):
            msg = "native.pixel_entropy must be a boolean."
            raise MethodError(msg)
        self.pixel_entropy = pixel_entropy

    def check_compatibility(self, adapter: SegmentationModelAdapter) -> Compatibility:
        """Every adapter supports its native prediction."""
        del adapter
        return Compatibility("supported")

    def predict(self, adapter: SegmentationModelAdapter, image: np.ndarray, seed: int) -> PanopticPrediction:
        """Native prediction plus ``1 - confidence`` and optional pixel entropy."""
        del seed
        from probly_segbench.models.mask_classification import MaskClassificationAdapter  # noqa: PLC0415

        if not (self.pixel_entropy and isinstance(adapter, MaskClassificationAdapter)):
            prediction = adapter.predict(image)
            _apply_one_minus_confidence(prediction)
            return prediction

        import torch  # noqa: PLC0415

        from probly.quantification import entropy  # noqa: PLC0415
        from probly.representation.distribution import create_categorical_distribution  # noqa: PLC0415
        from probly_segbench.models.mask_classification import semantic_probabilities  # noqa: PLC0415

        inference, outputs, prepared = adapter.predict_with_details(image)
        prediction = inference.prediction
        timings = prediction.timings
        with timed(timings, "uncertainty", adapter.device), torch.inference_mode():
            probs = semantic_probabilities(outputs, prepared, adapter.num_classes)
            pixel_entropy = entropy(create_categorical_distribution(probs))
            maps = pixel_maps_to_image({"pixel_entropy": torch.as_tensor(pixel_entropy)}, prepared)
            means = segment_means(prediction.segment_map, maps)
            for segment in prediction.segments:
                segment.components["mean_pixel_entropy"] = means[segment.segment_id]["pixel_entropy"]
        timings["total"] += timings["uncertainty"]
        _apply_one_minus_confidence(prediction)
        prediction.pixel_uncertainty = maps
        return prediction

    def describe(self) -> dict[str, Any]:
        """Score definitions."""
        return {
            "name": self.name,
            "parameters": {"pixel_entropy": self.pixel_entropy},
            "evaluated_mask": "native deterministic panoptic prediction",
            "confidence": "native segment score of the adapter",
            "uncertainty": "1 - confidence (score, not calibrated)",
            "components": {
                "one_minus_confidence": "1 - native segment score",
                "mean_pixel_entropy": "segment mean of the deterministic pixel class entropy [nats]",
            },
            "probly": ["probly.quantification.entropy"] if self.pixel_entropy else [],
        }


def _apply_one_minus_confidence(prediction: PanopticPrediction) -> None:
    for segment in prediction.segments:
        if segment.confidence is not None:
            segment.uncertainty = 1.0 - segment.confidence
            segment.components["one_minus_confidence"] = segment.uncertainty


__all__ = ["NativeMethod", "pixel_maps_to_image", "segment_means"]
