"""Monte Carlo Dropout for mask-classification panoptic models, built on probly.

Execution (per model):

``prepare``
    * ``strategy="insert"``: :func:`probly.transformation.dropout` is applied to each target submodule (default: the
      adapter's ``default_dropout_target``, e.g. the Mask2Former transformer decoder). probly prepends an
      ``nn.Dropout(p)`` to every ``nn.Linear`` except the first layer and returns a transformed copy; the native
      model is not modified. ``nn.MultiheadAttention`` reads ``out_proj.weight`` directly, so wrapping its output
      projection would break it; those modules are shielded from the transformation (see
      :func:`probly_dropout_shielded`).
    * ``strategy="existing"``: the model's own ``nn.Dropout`` layers in the target submodules are used as trained.
      Requires at least one layer with ``p > 0`` (true for OneFormer's query transformer, false for Mask2Former).
    * ``strategy="auto"``: ``existing`` if the targets contain dropout with ``p > 0``, else ``insert``.

``predict`` (per image)
    1. Deterministic native pass (all dropout inactive) -> the *reference prediction*. Its panoptic mask is the mask
       that is evaluated; MC Dropout only adds uncertainty information to it.
    2. The backbone features of step 1 are reused. With the transformed submodules swapped in, a probly
       :class:`~probly.representer.Sampler` draws ``num_samples`` decoder passes. probly's sampling preparation
       switches only dropout layers to training mode and restores them afterwards; normalization layers keep their
       inference behavior.
    3. Each pass is converted to a per-pixel class distribution
       (:func:`~probly_segbench.models.mask_classification.semantic_probabilities`). This common pixel space avoids
       matching queries or segment ids across passes (query identities are not stable under dropout and segment ids
       are arbitrary labels; neither is ever averaged).
    4. probly quantifies, per pixel: total uncertainty ``H(mean_s p_s)``
       (:func:`~probly.quantification.entropy_of_expected_predictive_distribution`), expected entropy
       ``mean_s H(p_s)`` (:func:`~probly.quantification.conditional_entropy`) and their difference, the mutual
       information (:func:`~probly.quantification.mutual_information`). These are approximations of total,
       aleatoric and epistemic uncertainty under the MC Dropout posterior approximation, measured on a heuristic
       pixel class distribution.
    5. Segment scores are means over the segment's pixels of the reference mask. ``confidence`` is the mean of
       ``mean_s p_s[class of segment]``.

Scope of the uncertainty: pixel-wise *class* uncertainty aggregated to segments. It does not measure instance
identity, existence or mask boundary uncertainty of the panoptic segments.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch
from torch import nn

from probly.predictor import ProbabilisticClassifier
from probly.quantification import (
    conditional_entropy,
    entropy_of_expected_predictive_distribution,
    mutual_information,
)
from probly.representer import Sampler
from probly.transformation import dropout as probly_dropout
from probly_segbench.methods.base import Compatibility, MethodError, UncertaintyMethod
from probly_segbench.methods.native import pixel_maps_to_image, segment_means
from probly_segbench.models.mask_classification import (
    MaskClassificationAdapter,
    PreparedInput,
    QueryOutputs,
    semantic_probabilities,
)
from probly_segbench.runtime import timed

if TYPE_CHECKING:
    from collections.abc import Iterable

    from probly_segbench.models.base import SegmentationModelAdapter
    from probly_segbench.structures import DatasetSample, PanopticPrediction

SCORES = ("total_entropy", "expected_entropy", "mutual_information", "one_minus_confidence")
STRATEGIES = ("auto", "insert", "existing")


def probly_dropout_shielded(module: nn.Module, p: float) -> nn.Module:
    """Apply :func:`probly.transformation.dropout` to ``module`` without touching ``nn.MultiheadAttention``.

    ``nn.MultiheadAttention`` accesses ``out_proj.weight`` directly instead of calling ``out_proj``; probly's
    transformation would replace ``out_proj`` (an ``nn.Linear`` subclass) by ``nn.Sequential(Dropout, Linear)``.
    The attention modules are therefore temporarily replaced by placeholders, the transformation is applied (probly
    returns a transformed deep copy), and the original attention modules are inserted into the copy. They are shared
    with the native model, which is harmless because they are deterministic.

    Args:
        module: Module to transform; it is not modified.
        p: Dropout probability.

    Returns:
        The transformed copy.

    Raises:
        MethodError: If probly finds no layer to prepend dropout to.
    """
    shielded = [(name, sub) for name, sub in module.named_modules() if isinstance(sub, nn.MultiheadAttention)]
    shielded = [(n, s) for n, s in shielded if not any(n.startswith(o + ".") for o, _ in shielded if o != n)]

    def set_sub(root: nn.Module, path: str, value: nn.Module) -> None:
        parent_path, _, attr = path.rpartition(".")
        setattr(root.get_submodule(parent_path) if parent_path else root, attr, value)

    for name, _ in shielded:
        set_sub(module, name, nn.Identity())
    try:
        transformed = probly_dropout(module, p=p)
    except ValueError as error:
        raise MethodError(str(error)) from error
    finally:
        for name, original in shielded:
            set_sub(module, name, original)
    for name, original in shielded:
        set_sub(transformed, name, original)
    return transformed


class _StochasticDecoder(nn.Module):
    """probly predictor wrapping one adapter decoder pass.

    The registered submodules are exactly the modules whose dropout layers probly's sampler switches to training
    mode. ``forward`` runs the adapter's decoder on cached features and returns the per-pixel class distribution of
    shape ``(h, w, K)``; probly wraps it into a categorical distribution.
    """

    def __init__(self, adapter: MaskClassificationAdapter, active: list[nn.Module]) -> None:
        super().__init__()
        self.active = nn.ModuleList(active)
        self._adapter = adapter
        self.class_logits: list[torch.Tensor] = []

    def forward(self, features: Any, prepared: PreparedInput) -> torch.Tensor:  # noqa: ANN401
        outputs: QueryOutputs = self._adapter.decode(features, prepared)
        self.class_logits.append(outputs.class_logits.detach())
        return semantic_probabilities(outputs, prepared, self._adapter.num_classes)


ProbabilisticClassifier.register(_StochasticDecoder)


class MCDropoutMethod(UncertaintyMethod):
    """Monte Carlo Dropout (see module documentation).

    Args:
        num_samples: Number of stochastic decoder passes (``>= 2``). Suggested: 3 for smoke tests, 10 for first
            studies, 20+ for reference experiments.
        dropout_rate: Rate of inserted dropout layers (``strategy="insert"``); must be ``None`` for ``"existing"``.
            Defaults to 0.1 when inserting. 0.1 is a starting value, not a validated choice.
        strategy: ``"auto"``, ``"insert"`` or ``"existing"``.
        target_modules: Dotted submodule paths (relative to the adapter module) to transform or activate. They must
            lie inside the adapter's stochastic head. Default: the adapter's ``default_dropout_target``.
        primary_score: Segment score used as the primary ``uncertainty``: one of :data:`SCORES`.
        min_variation: Diagnostic threshold; if the maximum standard deviation of class logits across passes is not
            above it, the run is flagged as "no stochastic variation".
    """

    name: ClassVar[str] = "mc_dropout"

    def __init__(
        self,
        num_samples: int = 20,
        dropout_rate: float | None = None,
        strategy: str = "auto",
        target_modules: list[str] | None = None,
        primary_score: str = "total_entropy",
        min_variation: float = 1e-6,
    ) -> None:
        """Validate and store parameters."""
        if not isinstance(num_samples, int) or num_samples < 2:
            msg = f"mc_dropout.num_samples must be an integer >= 2, got {num_samples!r}."
            raise MethodError(msg)
        if strategy not in STRATEGIES:
            msg = f"mc_dropout.strategy must be one of {STRATEGIES}, got {strategy!r}."
            raise MethodError(msg)
        if dropout_rate is not None and not 0.0 < float(dropout_rate) < 1.0:
            msg = f"mc_dropout.dropout_rate must be in (0, 1), got {dropout_rate!r}."
            raise MethodError(msg)
        if strategy == "existing" and dropout_rate is not None:
            msg = "mc_dropout.dropout_rate cannot be combined with strategy 'existing' (trained rates are used)."
            raise MethodError(msg)
        if primary_score not in SCORES:
            msg = f"mc_dropout.primary_score must be one of {SCORES}, got {primary_score!r}."
            raise MethodError(msg)
        self.num_samples = num_samples
        self.dropout_rate = None if dropout_rate is None else float(dropout_rate)
        self.strategy = strategy
        self.target_modules = list(target_modules) if target_modules else None
        self.primary_score = primary_score
        self.min_variation = min_variation
        self._replacements: dict[str, nn.Module] = {}
        self._active: list[nn.Module] = []
        self._prepared_info: dict[str, Any] = {}
        self._max_logit_std = 0.0

    def check_compatibility(self, adapter: SegmentationModelAdapter) -> Compatibility:
        """Requires a torch mask-classification adapter with encode/decode split and a stochastic head."""
        caps = adapter.capabilities
        reasons = []
        if not isinstance(adapter, MaskClassificationAdapter):
            reasons.append("adapter does not implement MaskClassificationAdapter (query class and mask logits)")
        if caps.backend != "torch" or not caps.exposes_module:
            reasons.append("needs access to the underlying torch module")
        if not caps.feature_caching or not caps.stochastic_head:
            reasons.append("needs an encode/decode split with a declared stochastic head")
        if reasons:
            return Compatibility("unsupported", tuple(reasons))
        for path in self._targets(adapter):
            if not _is_within(path, caps.stochastic_head or ""):
                return Compatibility(
                    "unsupported",
                    (f"target module {path!r} is outside the stochastic head {caps.stochastic_head!r}",),
                )
        return Compatibility("supported")

    def _targets(self, adapter: SegmentationModelAdapter) -> list[str]:
        if self.target_modules:
            return self.target_modules
        default = getattr(adapter, "default_dropout_target", None) or adapter.capabilities.stochastic_head
        return [default] if default else []

    def prepare(
        self,
        adapter: SegmentationModelAdapter,
        calibration_samples: Iterable[DatasetSample] | None = None,
    ) -> dict[str, Any]:
        """Resolve the strategy and build the transformed submodules (the native model stays unchanged)."""
        del calibration_samples
        if not isinstance(adapter, MaskClassificationAdapter):
            msg = "MC Dropout needs a MaskClassificationAdapter."
            raise MethodError(msg)
        training = [name for name, m in adapter.require_module().named_modules() if m.training]
        if training:
            msg = (
                f"The model must be in evaluation mode before MC Dropout is prepared; modules in training mode: "
                f"{training[:5]}. Otherwise the native reference prediction would be stochastic."
            )
            raise MethodError(msg)
        targets = self._targets(adapter)
        try:
            modules = {path: adapter.get_submodule(path) for path in targets}
        except AttributeError as error:
            msg = f"Target module not found: {error}"
            raise MethodError(msg) from error
        trained = {
            path: sorted({float(m.p) for m in mod.modules() if isinstance(m, nn.Dropout) and m.p > 0})
            for path, mod in modules.items()
        }
        has_trained = any(trained.values())
        strategy = self.strategy
        if strategy == "auto":
            strategy = "existing" if has_trained else "insert"
        if strategy == "existing" and not has_trained:
            msg = (
                f"No nn.Dropout with p > 0 in {targets} (requires adaptation): activating dropout with rate 0 "
                "produces no variation. Use strategy 'insert'."
            )
            raise MethodError(msg)

        self._replacements = {}
        if strategy == "insert":
            rate = self.dropout_rate if self.dropout_rate is not None else 0.1
            for path, mod in modules.items():
                self._replacements[path] = probly_dropout_shielded(mod, rate)
            self._active = list(self._replacements.values())
            inserted = _count_dropout(self._active) - _count_dropout(list(modules.values()))
            info: dict[str, Any] = {"strategy": "insert", "dropout_rate": rate, "inserted_dropout_layers": inserted}
        else:
            self._active = list(modules.values())
            n_layers = sum(isinstance(m, nn.Dropout) and m.p > 0 for mod in self._active for m in mod.modules())
            info = {"strategy": "existing", "trained_dropout_rates": trained, "active_dropout_layers": n_layers}
        self._max_logit_std = 0.0
        self._prepared_info = info | {"targets": targets, "num_samples": self.num_samples}
        return dict(self._prepared_info)

    def predict(self, adapter: SegmentationModelAdapter, image: np.ndarray, seed: int) -> PanopticPrediction:
        """Reference prediction plus MC Dropout uncertainty (see module documentation)."""
        if not isinstance(adapter, MaskClassificationAdapter) or not self._prepared_info:
            msg = "MCDropoutMethod.prepare must be called with a MaskClassificationAdapter first."
            raise MethodError(msg)
        timings: dict[str, float] = {}
        device = adapter.device
        with torch.inference_mode(), timed(timings, "total", device):
            with timed(timings, "preprocess", device):
                prepared = adapter.preprocess(image)
            with timed(timings, "encode", device):
                features = adapter.encode(prepared)
            with timed(timings, "decode", device):
                native_outputs = adapter.decode(features, prepared)
            with timed(timings, "postprocess", device):
                inference = adapter.postprocess(native_outputs, prepared)
            with timed(timings, "decode", device):
                sample, class_logits = self._sample(adapter, features, prepared, seed)
            with timed(timings, "uncertainty", device):
                prediction = inference.prediction
                diagnostics = self._quantify(adapter, prediction, sample, class_logits, native_outputs, prepared)
        prediction.timings = timings
        prediction.metadata["mc_dropout"] = diagnostics
        return prediction

    def _sample(
        self,
        adapter: MaskClassificationAdapter,
        features: Any,  # noqa: ANN401
        prepared: PreparedInput,
        seed: int,
    ) -> tuple[Any, torch.Tensor]:
        devices = [torch.device(adapter.device).index or 0] if str(adapter.device).startswith("cuda") else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            stack = [adapter.replaced_module(path, module) for path, module in self._replacements.items()]
            for context in stack:
                context.__enter__()
            try:
                decoder = _StochasticDecoder(adapter, self._active)
                sampler = Sampler(decoder, num_samples=self.num_samples, sample_axis=0)
                sample = sampler.represent(features, prepared)
            finally:
                for context in reversed(stack):
                    context.__exit__(None, None, None)
        return sample, torch.stack(decoder.class_logits)

    def _quantify(
        self,
        adapter: MaskClassificationAdapter,
        prediction: PanopticPrediction,
        sample: Any,  # noqa: ANN401
        class_logits: torch.Tensor,
        native_outputs: QueryOutputs,
        prepared: PreparedInput,
    ) -> dict[str, Any]:
        maps_low = {
            "total_entropy": torch.as_tensor(entropy_of_expected_predictive_distribution(sample)),
            "expected_entropy": torch.as_tensor(conditional_entropy(sample)),
            "mutual_information": torch.as_tensor(mutual_information(sample)),
        }
        probs = sample.tensor.probabilities  # (S, h, w, K)
        mean_probs = probs.mean(0)
        category_to_class = {v: k for k, v in adapter.class_to_category.items()}
        needed = sorted({category_to_class[s.category_id] for s in prediction.segments})
        maps_low |= {f"_class_{k}": mean_probs[..., k] for k in needed}
        maps = pixel_maps_to_image(maps_low, prepared)
        means = segment_means(prediction.segment_map, maps)
        for segment in prediction.segments:
            stats = means[segment.segment_id]
            confidence = float(np.clip(stats[f"_class_{category_to_class[segment.category_id]}"], 0.0, 1.0))
            segment.confidence = confidence
            segment.components = {
                "total_entropy": stats["total_entropy"],
                "expected_entropy": stats["expected_entropy"],
                "mutual_information": stats["mutual_information"],
                "one_minus_confidence": 1.0 - confidence,
            }
            segment.uncertainty = segment.components[self.primary_score]
        prediction.pixel_uncertainty = {k: v for k, v in maps.items() if not k.startswith("_")}

        logit_std = class_logits.float().std(0)
        native_argmax = semantic_probabilities(native_outputs, prepared, adapter.num_classes).argmax(-1)
        flips = (probs.argmax(-1) != native_argmax[None]).any(0).float().mean()
        max_std = float(logit_std.max())
        self._max_logit_std = max(self._max_logit_std, max_std)
        return {
            "num_samples": int(probs.shape[0]),
            "class_logit_std_mean": float(logit_std.mean()),
            "class_logit_std_max": max_std,
            "pixel_prob_std_mean": float(probs.std(0).mean()),
            "pixel_argmax_flip_fraction": float(flips),
            "mean_mutual_information": float(maps_low["mutual_information"].mean()),
            "variation_detected": max_std > self.min_variation,
        }

    def cleanup(self, adapter: SegmentationModelAdapter) -> None:
        """Drop the transformed copies; the native model was never modified."""
        del adapter
        self._replacements = {}
        self._active = []

    def describe(self) -> dict[str, Any]:
        """Parameters and score definitions."""
        return {
            "name": self.name,
            "parameters": {
                "num_samples": self.num_samples,
                "dropout_rate": self.dropout_rate,
                "strategy": self.strategy,
                "target_modules": self.target_modules,
                "primary_score": self.primary_score,
            },
            "prepared": self._prepared_info,
            "evaluated_mask": "native deterministic panoptic prediction (reference); MC adds uncertainty only",
            "confidence": "segment mean of the MC-averaged pixel probability of the segment's class",
            "uncertainty": f"segment mean of pixel {self.primary_score}",
            "components": {
                "total_entropy": "H(mean_s p_s) per pixel, segment mean [nats]",
                "expected_entropy": "mean_s H(p_s) per pixel, segment mean [nats] (aleatoric estimate)",
                "mutual_information": "total - expected entropy, segment mean [nats] (epistemic estimate)",
                "one_minus_confidence": "1 - confidence",
            },
            "scope": "pixel-wise class uncertainty aggregated to segments; not instance/existence/mask uncertainty",
            "probly": [
                "probly.transformation.dropout",
                "probly.representer.Sampler",
                "probly.predictor.ProbabilisticClassifier",
                "probly.quantification.entropy_of_expected_predictive_distribution",
                "probly.quantification.conditional_entropy",
                "probly.quantification.mutual_information",
            ],
        }

    @property
    def variation_detected(self) -> bool:
        """Whether any processed image showed class-logit variation above ``min_variation``."""
        return self._max_logit_std > self.min_variation


def _count_dropout(modules: list[nn.Module]) -> int:
    return sum(isinstance(m, nn.Dropout) for module in modules for m in module.modules())


def _is_within(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix + ".")


__all__ = ["SCORES", "MCDropoutMethod", "probly_dropout_shielded"]
