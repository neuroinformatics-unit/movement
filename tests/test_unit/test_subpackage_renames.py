"""Tests for renamed subpackages and their deprecated import paths."""

from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "old_module,new_module,old_child,new_child,public_name",
    [
        (
            "movement.filtering",
            "movement.clean",
            None,
            None,
            "interpolate_over_time",
        ),
        (
            "movement.kinematics",
            "movement.quantify",
            "path",
            "path",
            "compute_path_length",
        ),
        (
            "movement.plots",
            "movement.plot",
            "trajectory",
            "trajectory",
            "plot_centroid_trajectory",
        ),
    ],
)
def test_deprecated_subpackage_imports_redirect(
    old_module, new_module, old_child, new_child, public_name
):
    """Old paths warn and resolve to the corresponding new API objects."""
    with pytest.deprecated_call(
        match=f"{old_module} is deprecated; use {new_module}"
    ):
        old = import_module(old_module)

    new = import_module(new_module)
    assert getattr(old, public_name) is getattr(new, public_name)

    if old_child is not None:
        old_child_module = import_module(f"{old_module}.{old_child}")
        new_child_module = import_module(f"{new_module}.{new_child}")
        assert old_child_module is new_child_module
