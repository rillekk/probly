"""Shared logic for mask-classification models (MaskFormer family: Mask2Former, OneFormer, ...).

Such models predict ``Q`` queries. Each query has class logits of shape ``(K + 1,)`` (``K`` real classes plus a
final "no object" class) and mask logits of shape ``(h, w)`` at a reduced resolution (typically 1/4 of the padded
network input). :class:`MaskClassificationAdapter` splits inference into

``preprocess`` (image -> :class:`PreparedInput`) -> ``encode`` (deterministic backbone + pixel decoder ->
opaque features) -> ``decode`` (transformer decoder + heads -> :class:`QueryOutputs`) -> ``postprocess``
(:func:`queries_to_panoptic`).

Because ``decode`` can be called several times on the same features, stochastic uncertainty methods only re-run the
decoder. ``decode`` must only use the submodule named by ``capabilities.stochastic_head`` (plus parameter-free
operations), so that replacing this submodule (see :meth:`MaskClassificationAdapter.replaced_module`) changes the
decoder behavior.
"""

from __future__ import annotations

from abc import abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from probly_segbench.models.base import ModelCapabilities, ModelError, SegmentationModelAdapter, resolve_device
from probly_segbench.runtime import timed
from probly_segbench.structures import PanopticPrediction, PredictedSegment

if TYPE_CHECKING:
    from collections.abc import Generator

    from probly_segbench.structures import CategorySet

SEMANTIC_EPS = 1e-8


@dataclass(slots=True)
class PreparedInput:
    """Network input of one image.

    Attributes:
        tensors: Keyword arguments for the model (e.g. ``pixel_values`` of shape ``(1, 3, Hp, Wp)``).
        original_size: ``(H, W)`` of the input image.
        resized_size: ``(h, w)`` after resizing, before padding.
        padded_size: ``(Hp, Wp)`` after padding to the size divisor.
    """

    tensors: dict[str, torch.Tensor]
    original_size: tuple[int, int]
    resized_size: tuple[int, int]
    padded_size: tuple[int, int]


@dataclass(slots=True)
class QueryOutputs:
    """Raw per-query outputs of one image.

    Attributes:
        class_logits: Shape ``(Q, K + 1)``; the last column is the "no object" class.
        mask_logits: Shape ``(Q, hm, wm)``, covering the padded input ``(Hp, Wp)``.
    """

    class_logits: torch.Tensor
    mask_logits: torch.Tensor


@dataclass(slots=True)
class PanopticInference:
    """Result of :func:`queries_to_panoptic`.

    Attributes:
        prediction: The panoptic prediction in original image resolution.
        query_scores: Native score ``max_k softmax(class_logits)[k]`` of every query, shape ``(Q,)``.
        segment_pixels_per_query: For every segment id the pixel count contributed by each source query.
    """

    prediction: PanopticPrediction
    query_scores: np.ndarray
    segment_pixels_per_query: dict[int, dict[int, int]] = field(default_factory=dict)


def crop_low_res(mask_logits: torch.Tensor, prepared: PreparedInput) -> torch.Tensor:
    """Crop low-resolution maps of shape ``(..., hm, wm)`` to the region of the unpadded image."""
    hm, wm = mask_logits.shape[-2:]
    hp, wp = prepared.padded_size
    h, w = prepared.resized_size
    return mask_logits[..., : max(1, round(h * hm / hp)), : max(1, round(w * wm / wp))]


def upsample_to_image(maps: torch.Tensor, prepared: PreparedInput, from_padded: bool) -> torch.Tensor:
    """Bilinearly resize maps of shape ``(C, h, w)`` to the original image size.

    Args:
        maps: Low-resolution maps.
        prepared: Geometry of the input.
        from_padded: ``True`` if ``maps`` cover the padded input (they are first resized to the padded size and
            cropped, as in the original Mask2Former inference); ``False`` if they are already cropped.

    Returns:
        Maps of shape ``(C, H, W)``.
    """
    x = maps[None].float()
    if from_padded:
        x = F.interpolate(x, size=prepared.padded_size, mode="bilinear", align_corners=False)
        x = x[..., : prepared.resized_size[0], : prepared.resized_size[1]]
    return F.interpolate(x, size=prepared.original_size, mode="bilinear", align_corners=False)[0]


def semantic_probabilities(outputs: QueryOutputs, prepared: PreparedInput, num_classes: int) -> torch.Tensor:
    """Per-pixel class distribution derived from query outputs.

    Uses the semantic inference of Mask2Former, ``s_k(x) = sum_q softmax(c_q)[k] * sigmoid(m_q(x))``, and normalizes
    it over the ``K`` real classes: ``p_k(x) = s_k(x) / sum_j s_j(x)``. The normalization is an assumption made to
    obtain a categorical distribution; the model was not trained to output this distribution and it is not
    calibrated. The "no object" probability is dropped.

    Args:
        outputs: Query outputs.
        prepared: Geometry of the input (used to crop padding).
        num_classes: ``K``.

    Returns:
        Tensor of shape ``(h, w, K)`` at decoder resolution (cropped to the unpadded region), rows sum to one.
    """
    class_probs = outputs.class_logits.float().softmax(-1)[:, :num_classes]
    masks = crop_low_res(outputs.mask_logits.float(), prepared).sigmoid()
    semantic = torch.einsum("qk,qhw->hwk", class_probs, masks)
    return semantic / semantic.sum(-1, keepdim=True).clamp_min(SEMANTIC_EPS)


def queries_to_panoptic(  # noqa: PLR0915 - mirrors the original Mask2Former inference
    outputs: QueryOutputs,
    prepared: PreparedInput,
    class_to_category: dict[int, int],
    thing_classes: set[int],
    object_mask_threshold: float = 0.8,
    overlap_threshold: float = 0.8,
) -> PanopticInference:
    """Panoptic inference of Mask2Former / OneFormer with explicit query bookkeeping.

    The algorithm is identical to ``panoptic_inference`` of the original Mask2Former implementation (and to
    ``post_process_panoptic_segmentation`` in Hugging Face transformers): queries whose best class is "no object"
    or whose score is not above ``object_mask_threshold`` are dropped, every pixel is assigned to the query with the
    highest ``score * sigmoid(mask)``, a query's segment is kept if at least ``overlap_threshold`` of its own mask
    (``sigmoid >= 0.5``) survived, and stuff segments of the same class are fused.

    Additionally, the query that produced each pixel is recorded. The native confidence of a segment is the
    pixel-weighted mean of the scores of its source queries. For a segment from a single query this is exactly the
    query score; for fused stuff segments it avoids reporting the score of an arbitrary single query.

    Args:
        outputs: Query outputs with ``K + 1`` class logits.
        prepared: Input geometry.
        class_to_category: Model class index -> benchmark category id. Classes missing from the mapping are dropped.
        thing_classes: Model class indices that are thing classes.
        object_mask_threshold: Minimum query score.
        overlap_threshold: Minimum fraction of a query mask that must survive.

    Returns:
        The prediction (``int32`` segment map of the original image size) and per-query scores.
    """
    num_classes = outputs.class_logits.shape[-1] - 1
    probs = outputs.class_logits.float().softmax(-1)
    scores, labels = probs.max(-1)
    query_scores = scores.detach().cpu().numpy()
    keep = (labels != num_classes) & (scores > object_mask_threshold)
    keep &= torch.tensor([int(c) in class_to_category for c in labels.tolist()], device=keep.device, dtype=torch.bool)
    height, width = prepared.original_size
    segment_map = torch.zeros((height, width), dtype=torch.int32, device=outputs.mask_logits.device)
    if not bool(keep.any()):
        empty = PanopticPrediction(segment_map.cpu().numpy(), [])
        return PanopticInference(empty, query_scores)

    kept_idx = keep.nonzero().flatten()
    masks = upsample_to_image(outputs.mask_logits[kept_idx], prepared, from_padded=True).sigmoid()
    kept_scores = scores[kept_idx]
    kept_labels = labels[kept_idx]
    mask_ids = (kept_scores[:, None, None] * masks).argmax(0)

    segments: dict[int, PredictedSegment] = {}
    pixels: dict[int, dict[int, int]] = {}
    stuff_memory: dict[int, int] = {}
    current_id = 0
    for k in range(len(kept_idx)):
        model_class = int(kept_labels[k])
        query = int(kept_idx[k])
        own = masks[k] >= 0.5
        assigned = mask_ids == k
        mask_area = int(assigned.sum())
        original_area = int(own.sum())
        mask = assigned & own
        area = int(mask.sum())
        if mask_area == 0 or original_area == 0 or area == 0:
            continue
        if mask_area / original_area < overlap_threshold:
            continue
        is_thing = model_class in thing_classes
        if not is_thing and model_class in stuff_memory:
            segment_id = stuff_memory[model_class]
        else:
            current_id += 1
            segment_id = current_id
            if not is_thing:
                stuff_memory[model_class] = segment_id
            segments[segment_id] = PredictedSegment(
                segment_id=segment_id,
                category_id=class_to_category[model_class],
                is_thing=is_thing,
                area=0,
            )
            pixels[segment_id] = {}
        segment_map[mask] = segment_id
        pixels[segment_id][query] = pixels[segment_id].get(query, 0) + area

    # The masks of different queries are disjoint (one argmax per pixel), so the recorded contributions are exact.
    # Areas are nevertheless taken from the final map, which is what the evaluator sees.
    final_map = segment_map.cpu().numpy()
    ids, counts = np.unique(final_map, return_counts=True)
    areas = dict(zip(ids.tolist(), counts.tolist(), strict=True))
    result = []
    for segment_id, segment in segments.items():
        contributions = pixels[segment_id]
        total = sum(contributions.values())
        segment.area = int(areas.get(segment_id, 0))
        segment.source_queries = tuple(sorted(contributions))
        segment.confidence = float(sum(query_scores[q] * n for q, n in contributions.items()) / total)
        if segment.area > 0:
            result.append(segment)
    return PanopticInference(PanopticPrediction(final_map, result), query_scores, pixels)


class MaskClassificationAdapter(SegmentationModelAdapter):
    """Template for mask-classification models with an encode/decode split.

    Subclasses implement :meth:`_load_module`, :meth:`preprocess`, :meth:`encode`, :meth:`decode` and set
    :attr:`stochastic_head_path`.

    Args:
        checkpoint: Model identifier or path.
        device: Device specification (see :func:`~probly_segbench.models.base.resolve_device`).
        object_mask_threshold: Minimum query score for panoptic inference (original default 0.8).
        overlap_threshold: Minimum surviving mask fraction (original default 0.8).
        class_name_map: Optional mapping from model class name to benchmark category name (or ``None`` to drop the
            class). Needed when the model's class names differ from the dataset's.
    """

    stochastic_head_path: str = ""

    def __init__(
        self,
        checkpoint: str | None = None,
        device: str = "auto",
        object_mask_threshold: float = 0.8,
        overlap_threshold: float = 0.8,
        class_name_map: dict[str, str | None] | None = None,
    ) -> None:
        """Store configuration."""
        super().__init__(checkpoint, device)
        if not 0.0 <= object_mask_threshold < 1.0 or not 0.0 < overlap_threshold <= 1.0:
            msg = "object_mask_threshold must be in [0, 1) and overlap_threshold in (0, 1]."
            raise ModelError(msg)
        self.object_mask_threshold = object_mask_threshold
        self.overlap_threshold = overlap_threshold
        self.class_name_map = dict(class_name_map or {})
        self.module: nn.Module | None = None
        self.class_names: list[str] = []
        self.class_to_category: dict[int, int] = {}
        self.thing_classes: set[int] = set()

    @property
    def capabilities(self) -> ModelCapabilities:
        """Mask-classification capabilities."""
        return ModelCapabilities(
            architecture="mask_classification",
            backend="torch",
            exposes_module=True,
            feature_caching=True,
            stochastic_head=self.stochastic_head_path or None,
            native_confidence=(
                "query score max_k softmax(class_logits)[k] over the K real classes (softmax includes the "
                "'no object' logit); fused stuff segments: pixel-weighted mean of source query scores. "
                "Not calibrated, not a probability of segment correctness by construction."
            ),
        )

    @abstractmethod
    def _load_module(self) -> tuple[nn.Module, list[str]]:
        """Load the ``torch`` module and return it with the model's class names (index = model class index)."""

    @abstractmethod
    def preprocess(self, image: np.ndarray) -> PreparedInput:
        """Convert a ``uint8`` RGB image of shape ``(H, W, 3)`` into network input on :attr:`device`."""

    @abstractmethod
    def encode(self, prepared: PreparedInput) -> Any:  # noqa: ANN401
        """Deterministic part of the forward pass (backbone, pixel decoder); returns opaque features."""

    @abstractmethod
    def decode(self, features: Any, prepared: PreparedInput) -> QueryOutputs:  # noqa: ANN401
        """Decoder part of the forward pass; must only use modules below :attr:`stochastic_head_path`."""

    @property
    def num_classes(self) -> int:
        """Number of real model classes ``K``."""
        return len(self.class_names)

    def model_class_names(self) -> list[str]:
        """Class names of the model; available before :meth:`load` if the adapter can read the config."""
        return self.class_names

    def bind_categories(self, categories: CategorySet) -> list[str]:
        """Map model classes to benchmark categories by (optionally remapped) class name."""
        names = self.model_class_names()
        if not names:
            msg = f"Model {self.name!r} did not report class names."
            raise ModelError(msg)
        mapping: dict[int, int] = {}
        unmapped = []
        for index, model_name in enumerate(names):
            target = self.class_name_map.get(model_name, model_name)
            if target is None:
                continue
            try:
                mapping[index] = categories.by_name(target).id
            except KeyError:
                unmapped.append(model_name)
        if unmapped:
            msg = (
                f"Model {self.name!r}: classes {unmapped} have no benchmark category. Provide class_name_map "
                "(model name -> category name, or null to drop) in the model parameters."
            )
            raise ModelError(msg)
        if len(set(mapping.values())) != len(mapping):
            msg = f"Model {self.name!r}: several model classes map to the same benchmark category."
            raise ModelError(msg)
        self.categories = categories
        self.class_to_category = mapping
        self.thing_classes = {i for i, cid in mapping.items() if categories.by_id(cid).is_thing}
        missing = sorted(set(categories.ids) - set(mapping.values()))
        return [f"Model {self.name!r} cannot predict benchmark categories {missing}."] if missing else []

    def load(self) -> None:
        """Load the module in evaluation mode onto the device."""
        self.device = resolve_device(self.requested_device)
        module, names = self._load_module()
        if names != self.class_names and self.class_names:
            msg = f"Model {self.name!r}: class names changed between config and weights."
            raise ModelError(msg)
        self.class_names = names
        self.module = module.to(self.device).eval()

    def unload(self) -> None:
        """Drop the module and free cached GPU memory."""
        self.module = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def require_module(self) -> nn.Module:
        """Return the loaded module.

        Raises:
            ModelError: If :meth:`load` was not called.
        """
        if self.module is None:
            msg = f"Model {self.name!r} is not loaded."
            raise ModelError(msg)
        return self.module

    def get_submodule(self, path: str) -> nn.Module:
        """Return the submodule at a dotted ``path`` of the loaded module."""
        return self.require_module().get_submodule(path)

    @contextmanager
    def replaced_module(self, path: str, replacement: nn.Module) -> Generator[None]:
        """Temporarily replace the submodule at ``path``; the original is restored even on errors."""
        module = self.require_module()
        parent_path, _, attribute = path.rpartition(".")
        parent = module.get_submodule(parent_path) if parent_path else module
        original = getattr(parent, attribute)
        setattr(parent, attribute, replacement)
        try:
            yield
        finally:
            setattr(parent, attribute, original)

    def postprocess(self, outputs: QueryOutputs, prepared: PreparedInput) -> PanopticInference:
        """Convert query outputs into the unified panoptic format."""
        if not self.class_to_category:
            msg = "bind_categories must be called before prediction."
            raise ModelError(msg)
        return queries_to_panoptic(
            outputs,
            prepared,
            self.class_to_category,
            self.thing_classes,
            self.object_mask_threshold,
            self.overlap_threshold,
        )

    @torch.inference_mode()
    def predict_with_details(self, image: np.ndarray) -> tuple[PanopticInference, QueryOutputs, PreparedInput]:
        """Native prediction that also returns raw query outputs and input geometry (for methods)."""
        timings: dict[str, float] = {}
        with timed(timings, "total", self.device):
            with timed(timings, "preprocess", self.device):
                prepared = self.preprocess(image)
            with timed(timings, "encode", self.device):
                features = self.encode(prepared)
            with timed(timings, "decode", self.device):
                outputs = self.decode(features, prepared)
            with timed(timings, "postprocess", self.device):
                inference = self.postprocess(outputs, prepared)
        inference.prediction.timings = timings
        return inference, outputs, prepared

    def predict(self, image: np.ndarray) -> PanopticPrediction:
        """Native panoptic prediction."""
        return self.predict_with_details(image)[0].prediction

    def describe(self) -> dict[str, Any]:
        """Description including thresholds and the class mapping."""
        module = self.module
        return super().describe() | {
            "object_mask_threshold": self.object_mask_threshold,
            "overlap_threshold": self.overlap_threshold,
            "num_model_classes": self.num_classes,
            "class_to_category": {self.class_names[k]: v for k, v in self.class_to_category.items()}
            if self.class_names
            else {},
            "num_parameters": int(sum(p.numel() for p in module.parameters())) if module is not None else None,
        }


def resize_and_normalize(
    image: np.ndarray,
    short_side: int | None,
    max_long_side: int | None,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    size_divisor: int,
    device: str,
) -> PreparedInput:
    """Common preprocessing: resize (bilinear, aspect preserving), normalize, zero-pad to ``size_divisor``.

    Args:
        image: ``uint8`` RGB array of shape ``(H, W, 3)``.
        short_side: Target length of the shorter side; ``None`` keeps the original size.
        max_long_side: Upper bound for the longer side after resizing.
        mean: Per-channel mean in ``[0, 1]`` units.
        std: Per-channel standard deviation in ``[0, 1]`` units.
        size_divisor: Padded height and width are multiples of this value.
        device: Target device.

    Returns:
        Prepared input with ``pixel_values`` of shape ``(1, 3, Hp, Wp)``, ``float32``.
    """
    height, width = image.shape[:2]
    scale = 1.0
    if short_side is not None:
        scale = short_side / min(height, width)
    if max_long_side is not None and max(height, width) * scale > max_long_side:
        scale = max_long_side / max(height, width)
    new_h, new_w = max(1, round(height * scale)), max(1, round(width * scale))
    x = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).to(device).permute(2, 0, 1).float()[None] / 255.0
    if (new_h, new_w) != (height, width):
        x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False, antialias=True)
    x = (x - torch.tensor(mean, device=device)[None, :, None, None]) / torch.tensor(std, device=device)[
        None, :, None, None
    ]
    pad_h = (-new_h) % size_divisor
    pad_w = (-new_w) % size_divisor
    x = F.pad(x, (0, pad_w, 0, pad_h))
    pixel_mask = torch.zeros((1, new_h + pad_h, new_w + pad_w), dtype=torch.long, device=device)
    pixel_mask[:, :new_h, :new_w] = 1
    return PreparedInput(
        tensors={"pixel_values": x.contiguous(), "pixel_mask": pixel_mask},
        original_size=(height, width),
        resized_size=(new_h, new_w),
        padded_size=(new_h + pad_h, new_w + pad_w),
    )


__all__ = [
    "MaskClassificationAdapter",
    "PanopticInference",
    "PreparedInput",
    "QueryOutputs",
    "crop_low_res",
    "queries_to_panoptic",
    "resize_and_normalize",
    "semantic_probabilities",
    "upsample_to_image",
]
