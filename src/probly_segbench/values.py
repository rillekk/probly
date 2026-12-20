"""Explicit representation of metric values that may be missing.

A benchmark must not silently turn a missing or undefined metric into ``0``. Every reported metric is therefore a
:class:`MetricValue` with a status:

* ``ok``: the value was computed.
* ``undefined``: the metric is mathematically undefined for this data (e.g. a division by zero, AUROC without any
  erroneous segment).
* ``not_available``: an input the metric needs was not produced (e.g. a method without confidences cannot be
  evaluated for calibration).
* ``unsupported``: the metric does not apply to this method/model combination.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

type MetricStatus = Literal["ok", "undefined", "not_available", "unsupported"]


@dataclass(frozen=True, slots=True)
class MetricValue:
    """A metric value together with its status.

    Attributes:
        value: The value; ``None`` unless ``status == "ok"``.
        status: See module documentation.
        reason: Human readable explanation for a non-``ok`` status.
    """

    value: float | None
    status: MetricStatus = "ok"
    reason: str | None = None

    def __post_init__(self) -> None:
        """Validate value/status consistency."""
        if self.status == "ok":
            if self.value is None or not math.isfinite(self.value):
                msg = f"A metric with status 'ok' needs a finite value, got {self.value}."
                raise ValueError(msg)
        elif self.value is not None:
            msg = f"A metric with status {self.status!r} must not carry a value."
            raise ValueError(msg)

    @classmethod
    def ok(cls, value: float) -> MetricValue:
        """Create a computed value."""
        return cls(float(value), "ok")

    @classmethod
    def undefined(cls, reason: str) -> MetricValue:
        """Create a value that is mathematically undefined."""
        return cls(None, "undefined", reason)

    @classmethod
    def not_available(cls, reason: str) -> MetricValue:
        """Create a value whose inputs are missing."""
        return cls(None, "not_available", reason)

    @classmethod
    def unsupported(cls, reason: str) -> MetricValue:
        """Create a value that does not apply."""
        return cls(None, "unsupported", reason)

    @property
    def is_ok(self) -> bool:
        """Whether the value was computed."""
        return self.status == "ok"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON compatible dictionary."""
        out: dict[str, Any] = {"value": self.value, "status": self.status}
        if self.reason:
            out["reason"] = self.reason
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MetricValue:
        """Deserialize from :meth:`to_dict` output."""
        return cls(data.get("value"), data.get("status", "ok"), data.get("reason"))

    def format(self, digits: int = 3, scale: float = 1.0) -> str:
        """Format for display; non-``ok`` values are shown as their status."""
        if self.value is None:
            return {"undefined": "undef.", "not_available": "n/a", "unsupported": "unsupp."}[self.status]
        return f"{self.value * scale:.{digits}f}"


def ratio(numerator: float, denominator: float, what: str) -> MetricValue:
    """Return ``numerator / denominator`` or an undefined value if the denominator is zero."""
    if denominator == 0:
        return MetricValue.undefined(f"{what}: denominator is zero")
    return MetricValue.ok(numerator / denominator)


__all__ = ["MetricStatus", "MetricValue", "ratio"]
