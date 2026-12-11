"""Deprecated compatibility import for :mod:`movement.clean`."""

import warnings

from movement.clean import (
    filter_by_confidence,
    interpolate_over_time,
    rolling_filter,
    savgol_filter,
)

__all__ = [
    "filter_by_confidence",
    "interpolate_over_time",
    "rolling_filter",
    "savgol_filter",
]

warnings.warn(
    "movement.filtering is deprecated; use movement.clean instead.",
    DeprecationWarning,
    stacklevel=2,
)
