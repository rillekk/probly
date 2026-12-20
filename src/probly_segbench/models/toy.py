"""A tiny hand-constructed mask-classification model for tests, demos and as an adapter example.

:class:`ToyMaskClassifier` is a real ``torch.nn.Module`` with the same output structure as Mask2Former (queries
with ``K + 1`` class logits and low-resolution mask logits) but without trained weights. Its weights are computed in
closed form so that it segments :class:`~probly_segbench.datasets.synthetic.SyntheticPanopticDataset` images by
color:

* ``encoder``: 2x average pooling of the normalized RGB image, extended to the features ``[r, g, b, |rgb|^2, 1]``.
* ``head`` (the stochastic head): learned-looking query embeddings, two MLPs predicting class logits and a mask
  embedding per query. Mask logit of query ``q`` at pixel ``x``: ``scale * (t^2 - |rgb(x) - color_q|^2)``.

Queries of ambiguous shades get similar logits for ``car`` and ``person`` (confidence ~0.6) and are wrong about half
of the time; overlapping instances of the same shade are merged. This yields a mix of correct and erroneous
segments, so that every evaluation path can be exercised. The MLPs have hidden layers so that dropout inserted by
probly perturbs the outputs smoothly.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from probly_segbench.datasets.synthetic import AMBIGUOUS_SHADES, CLASS_SHADES, STUFF_COLORS
from probly_segbench.models.mask_classification import MaskClassificationAdapter, PreparedInput, QueryOutputs

TOY_CLASS_NAMES = ["ground", "sky", "car", "person"]
_COLOR_THRESHOLD = 0.2
_MASK_SCALE = 60.0


def _query_table() -> tuple[list[tuple[int, int, int]], np.ndarray]:
    """Colors and target class logits (``K + 1`` columns) of all toy queries."""
    colors: list[tuple[int, int, int]] = []
    logits: list[list[float]] = []
    no_obj = 0.0

    def row(
        car: float = 0.0, person: float = 0.0, ground: float = 0.0, sky: float = 0.0, none: float = no_obj
    ) -> list[float]:
        return [ground, sky, car, person, none]

    colors += [STUFF_COLORS[0], STUFF_COLORS[1]]
    logits += [row(ground=7.0), row(sky=7.5)]
    for i, shade in enumerate(CLASS_SHADES[2]):
        colors.append(shade)
        logits.append(row(car=5.5 + 0.6 * i, person=1.0))
    for i, shade in enumerate(CLASS_SHADES[3]):
        colors.append(shade)
        logits.append(row(person=5.0 + 0.7 * i, car=1.5))
    for shade in AMBIGUOUS_SHADES:
        colors.append(shade)
        logits.append(row(car=4.6, person=4.3))
    # Two unused queries that predict "no object", as in real query-based models.
    colors += [(0, 0, 0), (255, 255, 255)]
    logits += [row(none=6.0), row(none=6.0)]
    return colors, np.asarray(logits, dtype=np.float64)


class ToyQueryHead(nn.Module):
    """Query decoder of the toy model; outputs class logits ``(Q, K + 1)`` and mask embeddings ``(Q, 5)``."""

    def __init__(self, embed_dim: int = 32, hidden_dim: int = 64, seed: int = 0) -> None:
        """Construct weights in closed form (no training)."""
        super().__init__()
        colors, class_targets = _query_table()
        num_queries = len(colors)
        gen = torch.Generator().manual_seed(seed)
        embed = torch.randn(num_queries, embed_dim, generator=gen, dtype=torch.float64)
        self.query_embed = nn.Parameter(embed.float())
        c = torch.tensor(colors, dtype=torch.float64) / 255.0
        mask_targets = torch.cat(
            [2 * c, -torch.ones(num_queries, 1, dtype=torch.float64), (_COLOR_THRESHOLD**2 - (c**2).sum(1))[:, None]],
            dim=1,
        )
        self.class_mlp = self._mlp(embed, torch.from_numpy(class_targets), hidden_dim, gen)
        self.mask_mlp = self._mlp(embed, mask_targets, hidden_dim, gen)

    @staticmethod
    def _mlp(embed: torch.Tensor, targets: torch.Tensor, hidden_dim: int, gen: torch.Generator) -> nn.Sequential:
        first = nn.Linear(embed.shape[1], hidden_dim)
        second = nn.Linear(hidden_dim, targets.shape[1])
        w1 = torch.randn(hidden_dim, embed.shape[1], generator=gen, dtype=torch.float64) / embed.shape[1] ** 0.5
        hidden = torch.relu(embed @ w1.T)
        w2 = targets.T @ torch.linalg.pinv(hidden.T)
        with torch.no_grad():
            first.weight.copy_(w1.float())
            first.bias.zero_()
            second.weight.copy_(w2.float())
            second.bias.zero_()
        return nn.Sequential(first, nn.ReLU(), second)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(class_logits, mask_embeddings)``."""
        return self.class_mlp(self.query_embed), self.mask_mlp(self.query_embed)


class ToyMaskClassifier(nn.Module):
    """Encoder (parameter free) plus :class:`ToyQueryHead`."""

    def __init__(self) -> None:
        """Build the model."""
        super().__init__()
        self.head = ToyQueryHead()

    @staticmethod
    def encode(pixel_values: torch.Tensor) -> torch.Tensor:
        """Pixel features of shape ``(1, 5, H/2, W/2)`` from ``pixel_values`` of shape ``(1, 3, H, W)``."""
        x = F.avg_pool2d(pixel_values, 2)
        return torch.cat([x, (x**2).sum(1, keepdim=True), torch.ones_like(x[:, :1])], dim=1)

    def decode(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return class logits ``(Q, K + 1)`` and mask logits ``(Q, H/2, W/2)``."""
        class_logits, mask_embed = self.head()
        mask_logits = _MASK_SCALE * torch.einsum("qc,chw->qhw", mask_embed, features[0])
        return class_logits, mask_logits

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Full forward pass."""
        return self.decode(self.encode(pixel_values))


class ToyMaskClassifierAdapter(MaskClassificationAdapter):
    """Adapter for :class:`ToyMaskClassifier`; also serves as a minimal example of a custom model adapter.

    Args:
        device: Device specification.
        object_mask_threshold: Lower than the Mask2Former default (0.8) so that ambiguous queries are kept.
        **kwargs: Passed to :class:`MaskClassificationAdapter`.
    """

    name: ClassVar[str] = "toy"
    stochastic_head_path = "head"
    default_dropout_target: ClassVar[str] = "head"

    def __init__(self, device: str = "cpu", object_mask_threshold: float = 0.3, **kwargs: Any) -> None:  # noqa: ANN401
        """Store configuration."""
        super().__init__("toy://closed-form", device, object_mask_threshold=object_mask_threshold, **kwargs)

    def model_class_names(self) -> list[str]:
        """Class names (available without loading)."""
        return list(TOY_CLASS_NAMES)

    def _load_module(self) -> tuple[nn.Module, list[str]]:
        return ToyMaskClassifier(), list(TOY_CLASS_NAMES)

    def preprocess(self, image: np.ndarray) -> PreparedInput:
        """Scale to ``[0, 1]`` and pad to an even size."""
        height, width = image.shape[:2]
        x = torch.from_numpy(np.array(image, dtype=np.float32)).to(self.device).permute(2, 0, 1)[None] / 255.0
        x = F.pad(x, (0, width % 2, 0, height % 2))
        return PreparedInput({"pixel_values": x}, (height, width), (height, width), (x.shape[2], x.shape[3]))

    def encode(self, prepared: PreparedInput) -> torch.Tensor:
        """Pixel features."""
        return ToyMaskClassifier.encode(prepared.tensors["pixel_values"])

    def decode(self, features: torch.Tensor, prepared: PreparedInput) -> QueryOutputs:  # noqa: ARG002
        """Query outputs; uses only the ``head`` submodule."""
        module = self.require_module()
        class_logits, mask_logits = module.decode(features)  # ty: ignore[call-non-callable]
        return QueryOutputs(class_logits, mask_logits)


__all__ = ["TOY_CLASS_NAMES", "ToyMaskClassifier", "ToyMaskClassifierAdapter", "ToyQueryHead"]
