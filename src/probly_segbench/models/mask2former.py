"""Mask2Former adapter (Hugging Face transformers).

Reference checkpoint: ``facebook/mask2former-swin-small-cityscapes-panoptic`` (Swin-S backbone, trained on the
Cityscapes ``train`` split, 19 classes in train id order, 100 queries).

Findings for this checkpoint family (verified on swin-tiny and swin-small with transformers 5.7):

* ``config.dropout = 0.0``: the transformer decoder applies dropout functionally with rate 0 and has no
  ``nn.Dropout`` modules. MC Dropout therefore has to *insert* dropout layers (not trained with dropout).
* The Swin backbone was trained with stochastic depth (``drop_path_rate = 0.3``), which is a different stochastic
  regularizer and is not activated by the MC Dropout method.
* The HF image processor config resizes to 384x384. The original Mask2Former Cityscapes evaluation runs on the full
  1024x2048 resolution; this adapter therefore resizes the shorter side to ``input_short_side`` (default 1024).

Encode/decode split: ``encode`` runs ``model.pixel_level_module`` (backbone + pixel decoder); ``decode`` runs
``model.transformer_module`` (masked-attention decoder, the stochastic head) and ``class_predictor``. The split
reproduces ``Mask2FormerForUniversalSegmentation.forward`` exactly (verified by a smoke test).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

from probly_segbench.models.base import ModelError
from probly_segbench.models.mask_classification import (
    MaskClassificationAdapter,
    PreparedInput,
    QueryOutputs,
    resize_and_normalize,
)

if TYPE_CHECKING:
    import numpy as np
    import torch

DEFAULT_CHECKPOINT = "facebook/mask2former-swin-small-cityscapes-panoptic"


class Mask2FormerAdapter(MaskClassificationAdapter):
    """Adapter for ``Mask2FormerForUniversalSegmentation`` checkpoints.

    Args:
        checkpoint: Hugging Face model id or local directory.
        revision: Optional Hugging Face revision (branch, tag or commit) for reproducibility.
        device: Device specification.
        input_short_side: Short side of the network input in pixels (``None`` keeps the image size).
        max_long_side: Upper bound of the long side.
        **kwargs: Passed to :class:`MaskClassificationAdapter` (thresholds, ``class_name_map``).
    """

    name: ClassVar[str] = "mask2former"
    stochastic_head_path = "model.transformer_module"
    default_dropout_target: ClassVar[str] = "model.transformer_module.decoder"

    def __init__(
        self,
        checkpoint: str = DEFAULT_CHECKPOINT,
        revision: str | None = None,
        device: str = "auto",
        input_short_side: int | None = 1024,
        max_long_side: int | None = 2048,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Store configuration; weights are loaded in :meth:`load`."""
        super().__init__(checkpoint, device, **kwargs)
        self.revision = revision
        self.input_short_side = input_short_side
        self.max_long_side = max_long_side
        self.mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
        self.std: tuple[float, float, float] = (0.229, 0.224, 0.225)
        self.size_divisor = 32
        self._commit: str | None = None

    @property
    def repo_id(self) -> str:
        """Hugging Face repository id or local path of the checkpoint."""
        if not self.checkpoint:
            msg = f"{type(self).__name__} needs a checkpoint."
            raise ModelError(msg)
        return self.checkpoint

    def model_class_names(self) -> list[str]:
        """Read class names from the checkpoint config (small download, cached)."""
        if not self.class_names:
            from transformers import AutoConfig  # noqa: PLC0415

            try:
                config = AutoConfig.from_pretrained(self.repo_id, revision=self.revision or "main")
            except OSError as error:
                msg = f"Cannot load config of checkpoint {self.checkpoint!r}: {error}"
                raise ModelError(msg) from error
            self.class_names = _label_list(config)
        return self.class_names

    def _load_module(self) -> tuple[torch.nn.Module, list[str]]:
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation  # noqa: PLC0415

        try:
            module = Mask2FormerForUniversalSegmentation.from_pretrained(self.repo_id, revision=self.revision or "main")
            processor = AutoImageProcessor.from_pretrained(self.repo_id, revision=self.revision or "main")
        except OSError as error:
            msg = f"Cannot load Mask2Former checkpoint {self.checkpoint!r}: {error}"
            raise ModelError(msg) from error
        self.mean = _unit_range(processor.image_mean)
        self.std = _unit_range(processor.image_std)
        self.size_divisor = int(getattr(processor, "size_divisor", 32) or 32)
        self._commit = getattr(module.config, "_commit_hash", None)
        names = _label_list(module.config)
        return module, names

    def preprocess(self, image: np.ndarray) -> PreparedInput:
        """Resize, normalize with the checkpoint statistics and pad to a multiple of 32."""
        return resize_and_normalize(
            image, self.input_short_side, self.max_long_side, self.mean, self.std, self.size_divisor, self.device
        )

    def encode(self, prepared: PreparedInput) -> Any:  # noqa: ANN401
        """Backbone and pixel decoder."""
        module = cast("Any", self.require_module())  # HF model; attributes are checkpoint specific
        out = module.model.pixel_level_module(pixel_values=prepared.tensors["pixel_values"], output_hidden_states=False)
        return out.decoder_hidden_states, out.decoder_last_hidden_state

    def decode(self, features: Any, prepared: PreparedInput) -> QueryOutputs:  # noqa: ANN401, ARG002
        """Masked-attention transformer decoder and class head (last decoder layer)."""
        module = cast("Any", self.require_module())  # HF model; attributes are checkpoint specific
        multi_scale, mask_features = features
        out = module.model.transformer_module(
            multi_scale_features=multi_scale,
            mask_features=mask_features,
            output_hidden_states=True,
            output_attentions=False,
        )
        class_logits = module.class_predictor(out.intermediate_hidden_states[-1].transpose(0, 1))
        return QueryOutputs(class_logits=class_logits[0], mask_logits=out.masks_queries_logits[-1][0])

    def describe(self) -> dict[str, Any]:
        """Description including revision and input resolution."""
        return super().describe() | {
            "revision": self.revision,
            "resolved_commit": self._commit,
            "input_short_side": self.input_short_side,
            "max_long_side": self.max_long_side,
            "training_data": "Cityscapes train (fine), per model card",
        }


def _label_list(config: Any) -> list[str]:  # noqa: ANN401
    """Class names of a Hugging Face config ordered by class index."""
    labels = cast("dict[int, str]", config.id2label)
    return [labels[i] for i in range(len(labels))]


def _unit_range(values: Any) -> tuple[float, float, float]:  # noqa: ANN401
    """Return per-channel statistics in ``[0, 1]`` units (some processors store ``[0, 255]`` units)."""
    vals = [float(v) for v in values]
    if max(vals) > 1.0:
        vals = [v / 255.0 for v in vals]
    return vals[0], vals[1], vals[2]


__all__ = ["DEFAULT_CHECKPOINT", "Mask2FormerAdapter"]
