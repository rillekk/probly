"""Runtime measurement helpers.

Measurement boundary for the end-to-end prediction time (``total``): from the already loaded ``uint8`` image in
memory to the finished :class:`~probly_segbench.structures.PanopticPrediction` including all uncertainty information.
Dataset loading, model loading, method preparation (transformation, calibration) and evaluation are excluded and
reported separately. CUDA work is synchronized before each clock reading so that asynchronous kernels are counted.

Phase names used by the built-in adapters and methods:

* ``preprocess``: resizing and normalization, host to device copy.
* ``encode``: backbone and pixel decoder forward pass.
* ``decode``: transformer decoder / prediction heads (summed over all stochastic passes).
* ``postprocess``: panoptic inference (query to segment conversion) and resizing to image resolution.
* ``uncertainty``: uncertainty quantification and aggregation to segments.
* ``total``: end-to-end time as defined above.
"""

from __future__ import annotations

from contextlib import contextmanager
import time
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Generator


def synchronize(device: str | None) -> None:
    """Wait for pending CUDA kernels if ``device`` is a CUDA device."""
    if device is not None and str(device).startswith("cuda"):
        import torch  # noqa: PLC0415

        torch.cuda.synchronize()


@contextmanager
def timed(timings: dict[str, float], name: str, device: str | None = None) -> Generator[None]:
    """Add the duration of the ``with`` block (in seconds) to ``timings[name]``."""
    synchronize(device)
    start = time.perf_counter()
    try:
        yield
    finally:
        synchronize(device)
        timings[name] = timings.get(name, 0.0) + time.perf_counter() - start


def summarize_durations(values: list[float]) -> dict[str, float | int]:
    """Median, mean, standard deviation and 95th percentile of a list of durations in seconds."""
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "median": float(np.median(arr)),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "p95": float(np.percentile(arr, 95)),
    }


__all__ = ["summarize_durations", "synchronize", "timed"]
