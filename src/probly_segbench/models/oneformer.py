"""OneFormer adapter (Hugging Face transformers).

Reference checkpoint: ``shi-labs/oneformer_cityscapes_swin_large`` (Swin-L backbone, ImageNet-22k pre-training,
trained on the Cityscapes ``train`` split, 19 classes, 250 queries, ~219M parameters).

Findings (verified with transformers 5.7):

* OneFormer is task conditioned. The task token for ``"the task is panoptic"`` is produced once by the official
  ``OneFormerProcessor`` and reused for every image.
* The *query transformer* (``model.transformer_module.decoder.query_transformer``, 2 layers) contains
  ``nn.Dropout`` modules with ``p = 0.1`` that are active during training (``config.dropout = 0.1``). The main
  decoder layers use ``p = 0.0``. MC Dropout can therefore activate *trained* dropout in this model.
* Class order: the checkpoint config lists the classes in Cityscapes train id order (``1 = sidewalk``,
  ``2 = building``). The processor metadata file ``shi-labs/oneformer_demo/cityscapes_panoptic.json`` lists
  ``1 = building, 2 = sidewalk``. The adapter uses the model config; the smoke test checks the order empirically by
  comparing predictions with Mask2Former on a Cityscapes image.
* The checkpoint is distributed as ``pytorch_model.bin`` only (no safetensors).

Encode/decode split: ``encode`` runs ``model.pixel_level_module`` and the deterministic ``model.task_encoder``;
``decode`` runs ``model.transformer_module`` (the stochastic head), which outputs class and mask predictions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np

from probly_segbench.models.base import ModelError
from probly_segbench.models.mask2former import _label_list, _unit_range
from probly_segbench.models.mask_classification import (
    MaskClassificationAdapter,
    PreparedInput,
    QueryOutputs,
    resize_and_normalize,
)

if TYPE_CHECKING:
    import torch

DEFAULT_CHECKPOINT = "shi-labs/oneformer_cityscapes_swin_large"


class OneFormerAdapter(MaskClassificationAdapter):
    """Adapter for ``OneFormerForUniversalSegmentation`` checkpoints in panoptic mode.

    Args:
        checkpoint: Hugging Face model id or local directory.
        revision: Optional Hugging Face revision.
        device: Device specification.
        input_short_side: Short side of the network input (default 1024, the processor default).
        max_long_side: Upper bound of the long side (default 2048).
        **kwargs: Passed to :class:`MaskClassificationAdapter`.
    """

    name: ClassVar[str] = "oneformer"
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
        self.task_inputs: torch.Tensor | None = None
        self._commit: str | None = None

    @property
    def repo_id(self) -> str:
        """Hugging Face repository id or local path of the checkpoint."""
        if not self.checkpoint:
            msg = f"{type(self).__name__} needs a checkpoint."
            raise ModelError(msg)
        return self.checkpoint

    def model_class_names(self) -> list[str]:
        """Class names from the checkpoint config (train id order)."""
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
        from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor  # noqa: PLC0415

        try:
            module = OneFormerForUniversalSegmentation.from_pretrained(self.repo_id, revision=self.revision or "main")
            processor = OneFormerProcessor.from_pretrained(self.repo_id, revision=self.revision or "main")
        except OSError as error:
            msg = f"Cannot load OneFormer checkpoint {self.checkpoint!r}: {error}"
            raise ModelError(msg) from error
        image_processor = processor.image_processor
        self.mean = _unit_range(image_processor.image_mean)
        self.std = _unit_range(image_processor.image_std)
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        self.task_inputs = processor(images=[dummy], task_inputs=["panoptic"], return_tensors="pt")["task_inputs"]
        self._commit = getattr(module.config, "_commit_hash", None)
        names = _label_list(module.config)
        return module, names

    def preprocess(self, image: np.ndarray) -> PreparedInput:
        """Resize, normalize and pad; adds the panoptic task token input."""
        prepared = resize_and_normalize(
            image, self.input_short_side, self.max_long_side, self.mean, self.std, 32, self.device
        )
        if self.task_inputs is None:
            msg = "OneFormer adapter is not loaded."
            raise ModelError(msg)
        prepared.tensors["task_inputs"] = self.task_inputs.to(self.device)
        return prepared

    def encode(self, prepared: PreparedInput) -> Any:  # noqa: ANN401
        """Backbone, pixel decoder and task encoder."""
        module = cast("Any", self.require_module())  # HF model; attributes are checkpoint specific
        out = module.model.pixel_level_module(prepared.tensors["pixel_values"], False)
        task_token = module.model.task_encoder(prepared.tensors["task_inputs"].to(module.dtype))
        return out.decoder_features, out.decoder_last_feature, task_token

    def decode(self, features: Any, prepared: PreparedInput) -> QueryOutputs:  # noqa: ANN401, ARG002
        """Transformer module (query transformer, masked-attention decoder and prediction heads)."""
        module = cast("Any", self.require_module())  # HF model; attributes are checkpoint specific
        multi_scale, mask_features, task_token = features
        out = module.model.transformer_module(
            multi_scale_features=multi_scale,
            mask_features=mask_features,
            task_token=task_token,
            output_attentions=False,
        )
        return QueryOutputs(class_logits=out.prediction_class[0], mask_logits=out.prediction_masks[0])

    def describe(self) -> dict[str, Any]:
        """Description including revision and input resolution."""
        return super().describe() | {
            "revision": self.revision,
            "resolved_commit": self._commit,
            "input_short_side": self.input_short_side,
            "max_long_side": self.max_long_side,
            "task": "panoptic",
            "training_data": "Cityscapes train (fine); backbone ImageNet-22k pre-trained, per model card",
        }


__all__ = ["DEFAULT_CHECKPOINT", "OneFormerAdapter"]
