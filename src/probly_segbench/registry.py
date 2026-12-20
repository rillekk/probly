"""Name based registries for datasets, model adapters and uncertainty methods.

Built-in components are registered by import path so that listing them does not import heavy dependencies such as
``torch`` or ``transformers``. Custom components are registered with the decorators::

    from probly_segbench.registry import register_model

    @register_model("my_model")
    class MyAdapter(MaskClassificationAdapter): ...

The benchmark engine only ever looks components up by name; it contains no model or method specific branches.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable


class RegistryError(KeyError):
    """Raised when a name is not registered."""

    def __str__(self) -> str:
        """Return the message without KeyError quoting."""
        return str(self.args[0])


class Registry:
    """Maps names to classes; entries may be classes or lazy ``"module:attribute"`` import paths."""

    def __init__(self, kind: str) -> None:
        """Create an empty registry for components of the given kind (used in error messages)."""
        self.kind = kind
        self._entries: dict[str, type | str] = {}

    def register(self, name: str, target: type | str | None = None, overwrite: bool = False) -> Callable[[type], type]:
        """Register ``target`` under ``name``; usable as a decorator when ``target`` is omitted.

        Raises:
            ValueError: If the name is taken and ``overwrite`` is false.
        """

        def decorator[C: type](cls: C) -> C:
            if name in self._entries and not overwrite and self._entries[name] is not cls:
                msg = f"A {self.kind} named {name!r} is already registered."
                raise ValueError(msg)
            self._entries[name] = cls
            return cls

        if target is not None:
            if isinstance(target, str):
                if name in self._entries and not overwrite:
                    msg = f"A {self.kind} named {name!r} is already registered."
                    raise ValueError(msg)
                self._entries[name] = target
            else:
                decorator(target)
        return decorator

    def names(self) -> list[str]:
        """Sorted registered names."""
        return sorted(self._entries)

    def __contains__(self, name: object) -> bool:
        """Return whether ``name`` is registered."""
        return name in self._entries

    def get(self, name: str) -> type:
        """Resolve a name to its class.

        Raises:
            RegistryError: If the name is unknown.
        """
        if name not in self._entries:
            msg = f"Unknown {self.kind} {name!r}. Registered {self.kind}s: {', '.join(self.names()) or 'none'}."
            raise RegistryError(msg)
        entry = self._entries[name]
        if isinstance(entry, str):
            module_name, _, attribute = entry.partition(":")
            entry = getattr(importlib.import_module(module_name), attribute)
            self._entries[name] = entry
        return entry

    def create(self, name: str, **params: Any) -> Any:  # noqa: ANN401
        """Instantiate the class registered under ``name`` with ``params``."""
        return self.get(name)(**params)


DATASETS = Registry("dataset")
MODELS = Registry("model")
METHODS = Registry("method")

DATASETS.register("synthetic", "probly_segbench.datasets.synthetic:SyntheticPanopticDataset")
DATASETS.register("cityscapes", "probly_segbench.datasets.cityscapes:CityscapesPanopticDataset")
MODELS.register("toy", "probly_segbench.models.toy:ToyMaskClassifierAdapter")
MODELS.register("mask2former", "probly_segbench.models.mask2former:Mask2FormerAdapter")
MODELS.register("oneformer", "probly_segbench.models.oneformer:OneFormerAdapter")
METHODS.register("native", "probly_segbench.methods.native:NativeMethod")
METHODS.register("mc_dropout", "probly_segbench.methods.mc_dropout:MCDropoutMethod")


def register_dataset[C: type](name: str) -> Callable[[C], C]:
    """Class decorator registering a dataset adapter."""
    return DATASETS.register(name)


def register_model[C: type](name: str) -> Callable[[C], C]:
    """Class decorator registering a model adapter."""
    return MODELS.register(name)


def register_method[C: type](name: str) -> Callable[[C], C]:
    """Class decorator registering an uncertainty method."""
    return METHODS.register(name)


__all__ = [
    "DATASETS",
    "METHODS",
    "MODELS",
    "Registry",
    "RegistryError",
    "register_dataset",
    "register_method",
    "register_model",
]
