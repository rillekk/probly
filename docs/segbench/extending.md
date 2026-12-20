# Extending the benchmark

Every component is a class with a small interface, registered under a name. After registration it can be used in
YAML configs, the Python API and the CLI (`--plugin <module>` imports the module that registers it).

A complete, **tested** example of all three extension points lives in
[`tests/probly_segbench/extension_example.py`](../../tests/probly_segbench/extension_example.py) (run by
`tests/probly_segbench/test_extension.py`). The snippets below are condensed from it.

## 1. A custom dataset

Implement `SegmentationDataset` (see [architecture.md](architecture.md#dataset---engine-segmentationdataset) for
types and shapes):

```python
from probly_segbench import (
    CategoryInfo,
    CategorySet,
    DatasetSample,
    PanopticAnnotation,
    SampleMetadata,
    SegmentInfo,
    register_dataset,
)
from probly_segbench.datasets.base import DatasetError, SegmentationDataset


@register_dataset("stripes")
class StripesDataset(SegmentationDataset):
    name = "stripes"

    def __init__(self, sizes=None):  # params from the YAML `dataset.params`
        self.sizes = sizes or {"calibration": 4, "evaluation": 6}

    @property
    def categories(self):  # benchmark category ids, thing/stuff flag, color
        return CategorySet((CategoryInfo(0, "road", False), CategoryInfo(1, "car", True)))

    def split_names(self):
        return list(self.sizes)

    def sample_ids(self, split):
        return [f"{split}-{i}" for i in range(self.sizes[split])]

    def load(self, sample_id) -> DatasetSample:
        ...  # image: (H, W, 3) uint8 RGB
        ...  # segment_map: (H, W) int32, 0 = void
        return DatasetSample(
            sample_id,
            image,
            PanopticAnnotation(segment_map, segments),
            SampleMetadata(split=split, sequence_id=None, scenario="day", ood_label=None),
        )
```

Checklist:

* Category ids are **your benchmark ids**; model adapters map their own classes to them by name.
* Mark crowd regions with `SegmentInfo(..., is_crowd=True)` and unlabeled pixels with segment id 0.
* Override `sequence_id(sample_id)` if consecutive frames are correlated; the engine then refuses configs whose
  calibration and evaluation splits share a sequence.
* Set `metadata.scenario` to get per-scenario results and `metadata.ood_label` (0/1) to enable OOD evaluation.
* Raise `DatasetError` with an actionable message when files are missing (it is shown by `validate-config`).

## 2. A custom model adapter

**Black-box models** (anything that returns a panoptic map with segment scores) implement
`SegmentationModelAdapter` directly. They work with all methods that only need `predict` (`native`, post-hoc
calibration); methods that need model internals report them as `unsupported`.

```python
from probly_segbench import PanopticPrediction, PredictedSegment, register_model
from probly_segbench.models.base import ModelCapabilities, SegmentationModelAdapter


@register_model("color_rule")
class ColorRuleAdapter(SegmentationModelAdapter):
    name = "color_rule"

    def __init__(self, red_threshold=150, device="cpu"):
        super().__init__(checkpoint=None, device=device)
        self.red_threshold = red_threshold

    @property
    def capabilities(self):
        return ModelCapabilities(architecture="rule", backend="numpy", native_confidence="mean redness")

    def bind_categories(self, categories):  # model class -> benchmark category id
        self.ids = {name: categories.by_name(name).id for name in ("road", "car")}
        return []  # warnings, e.g. benchmark classes the model cannot predict

    def load(self): ...  # load weights here, not in __init__

    def predict(self, image) -> PanopticPrediction:  # (H, W, 3) uint8 -> prediction at (H, W)
        ...
        return PanopticPrediction(
            segment_map, [PredictedSegment(segment_id, category_id, is_thing, area, confidence=0.87)]
        )
```

**Mask-classification models** (Mask2Former, OneFormer, MaskFormer-like) should subclass
`MaskClassificationAdapter`. It provides class mapping, panoptic post-processing, timing and the hooks MC Dropout
needs. Implement four methods and two attributes:

```python
from probly_segbench.models.mask_classification import MaskClassificationAdapter, QueryOutputs, resize_and_normalize


@register_model("my_maskformer")
class MyMaskFormerAdapter(MaskClassificationAdapter):
    name = "my_maskformer"
    stochastic_head_path = "model.transformer_module"  # submodule run by decode(); MC Dropout target root
    default_dropout_target = "model.transformer_module.decoder"  # where dropout is inserted by default

    def _load_module(self):  # -> (torch.nn.Module in eval mode, class names)
        module = ...
        return module, [module.config.id2label[i] for i in range(len(module.config.id2label))]

    def preprocess(self, image):  # -> PreparedInput
        return resize_and_normalize(image, 1024, 2048, self.mean, self.std, 32, self.device)

    def encode(self, prepared):  # everything before the stochastic head
        return self.require_module().backbone(prepared.tensors["pixel_values"])

    def decode(self, features, prepared):  # the stochastic head, re-run for every MC sample
        out = self.require_module().head(features)
        return QueryOutputs(
            class_logits=out.logits[0],  # (Q, K+1), last = "no object"
            mask_logits=out.masks[0],
        )  # (Q, Hp/4, Wp/4) for the padded input
```

Verify a new adapter like `tests/probly_segbench/test_real_models.py` does: `encode` + `decode` must reproduce the
model's full forward pass, the predicted classes must be plausible (class-order check) and `prediction.validate()`
must pass.

## 3. A custom uncertainty method

Implement `UncertaintyMethod`. The four phases make the time of the intervention explicit:

| Phase | Typical use |
|---|---|
| `check_compatibility(adapter)` | static check of `adapter.capabilities` / adapter type; no weights loaded |
| `prepare(adapter, calibration_samples)` | probly transformation of the model, fitting on calibration data, fine-tuning |
| `predict(adapter, image, seed)` | one or several forward passes, quantification, aggregation to segments |
| `cleanup(adapter)` | restore the native model (the next method must see it unchanged) |

Example: post-hoc recalibration fitted on the calibration split (`requires_calibration_data = True` makes the engine
pass `dataset.calibration_split`, and validation fails if it is not configured):

```python
from probly_segbench import register_method
from probly_segbench.evaluation.panoptic import match_image
from probly_segbench.methods.base import Compatibility, UncertaintyMethod


@register_method("power_calibration")
class PowerCalibration(UncertaintyMethod):
    name = "power_calibration"
    requires_calibration_data = True

    def check_compatibility(self, adapter):
        if adapter.capabilities.native_confidence == "not provided":
            return Compatibility("unsupported", ("the model provides no segment confidence",))
        return Compatibility("supported")

    def prepare(self, adapter, calibration_samples=None):
        ...  # predict calibration images, match_image() -> TP/FP labels, fit the exponent a by Brier score
        return {"exponent": self.exponent}  # recorded in results.json and the report

    def predict(self, adapter, image, seed):
        prediction = adapter.predict(image)
        for s in prediction.segments:
            s.confidence = s.confidence**self.exponent
            s.uncertainty = 1.0 - s.confidence  # primary score; s.components may hold more
        return prediction

    def describe(self):  # score definitions, shown in the report
        return {
            "name": self.name,
            "evaluated_mask": "native deterministic panoptic prediction",
            "confidence": "native confidence ** a",
            "uncertainty": "1 - confidence",
        }
```

Rules for methods:

* Never modify the adapter's model permanently. Work on copies (probly transformations return copies) and swap them in
  temporarily with `adapter.replaced_module(path, copy)`.
* Return `confidence` only if it is meant as a probability of correctness; return `None` otherwise (calibration
  metrics are then `not_available`). `uncertainty` must grow with the uncertainty.
* Use the `seed` argument for all randomness (`torch.random.fork_rng` + `torch.manual_seed`), so runs are reproducible.
* Put method diagnostics in `prediction.metadata[<method name>]`; numeric and boolean entries are aggregated into the
  run's `diagnostics`.
* If the method changes the mask (e.g. MC averaging of masks), say so in `describe()["evaluated_mask"]`.

### Planned probly methods

The interface is designed for all probly methods. Mapping of the main families to the phases:

| probly method family (modules exist in this repository) | `prepare` | `predict` |
|---|---|---|
| DropConnect (`probly.transformation.dropconnect`) | transform the decoder copy (as MC Dropout, no training) | `Sampler` over decoder passes |
| Temperature / Platt scaling (`probly.method.calibration`) | fit on the calibration split | rescale query logits before post-processing |
| Ensembles, BatchEnsemble, subensembles, Masksembles (`probly.transformation.ensemble`, `batchensemble`, `subensemble`, `masksembles`) | build members; training needed (`requires_fine_tuning`) | aggregate member passes |
| Laplace, SWAG (`probly.method.laplace`, `probly.method.swag`) | fit a posterior on training/calibration data | sample head weights |
| Evidential, DUQ, SNGP, Bayesian layers (`probly.method.evidential`, `duq`, `sngp`, `probly.transformation.bayesian`) | replace the head; training needed (`requires_fine_tuning`) | single pass with distribution output |

Methods that need training are reported as `requires_fine_tuning` by `check_compatibility` until a training stage
exists; they then appear in the report as not executed, with the reason.
