"""Deprecated compatibility imports for :mod:`movement.quantify`."""

import importlib
import sys
import warnings

from movement import quantify as _quantify

__all__ = _quantify.__all__
globals().update({name: getattr(_quantify, name) for name in __all__})

for _name in ("distances", "kinematics", "kinetic_energy", "orientation", "path"):
    _module = importlib.import_module(f"movement.quantify.{_name}")
    sys.modules[f"{__name__}.{_name}"] = _module
    setattr(sys.modules[__name__], _name, _module)

warnings.warn(
    "movement.kinematics is deprecated; use movement.quantify instead.",
    DeprecationWarning,
    stacklevel=2,
)
