"""Deprecated compatibility imports for :mod:`movement.plot`."""

import importlib
import sys
import warnings

from movement import plot as _plot

__all__ = _plot.__all__
globals().update({name: getattr(_plot, name) for name in __all__})

for _name in ("occupancy", "trajectory"):
    _module = importlib.import_module(f"movement.plot.{_name}")
    sys.modules[f"{__name__}.{_name}"] = _module
    setattr(sys.modules[__name__], _name, _module)

warnings.warn(
    "movement.plots is deprecated; use movement.plot instead.",
    DeprecationWarning,
    stacklevel=2,
)
