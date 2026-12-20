"""Uncertainty methods.

Only the interface is imported here; concrete methods import ``torch`` and are resolved through
:mod:`probly_segbench.registry` or imported from their modules.
"""

from probly_segbench.methods.base import Compatibility, MethodError, UncertaintyMethod

__all__ = ["Compatibility", "MethodError", "UncertaintyMethod"]
