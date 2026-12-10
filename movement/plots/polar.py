"""Wrappers for plotting polar histograms."""

from typing import Any

import numpy as np
import xarray as xr
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure
from matplotlib.projections.polar import PolarAxes

from movement.utils.logging import logger
from movement.utils.vector import cart2pol
from movement.validators.arrays import validate_dims_coords


def plot_polar_histogram(
    da: xr.DataArray,
    bin_width_deg: float = 15.0,
    ax: Axes | None = None,
    **kwargs: Any,
) -> tuple[Figure | SubFigure, PolarAxes]:
    """Plot a polar histogram of angles or 2D vectors.

    If ``da`` contains 2D Cartesian vectors (``space=["x", "y"]``) or polar
    vectors (``space_pol=["rho", "phi"]``), their polar angles ``phi`` in
    radians are extracted before plotting. Otherwise, ``da`` is treated as
    containing angles in radians directly.

    Parameters
    ----------
    da
        A data array containing 2D vectors (with ``space=["x", "y"]`` or
        ``space_pol=["rho", "phi"]``) or angles in radians.
    bin_width_deg
        Width of each histogram bin in degrees, used when ``bins`` is not
        provided in ``kwargs``. Default is ``15.0``.
    ax
        Polar axes object on which to draw the histogram. If ``None``
        (default), a new figure and polar axes are created.
    **kwargs
        Additional keyword arguments passed to
        :meth:`xarray.DataArray.plot.hist` (and forwarded to
        :func:`matplotlib.pyplot.hist`). By default, ``density=True`` and
        ``bins`` are evenly spaced between ``-pi`` and ``pi``.

    Returns
    -------
    fig : matplotlib.figure.Figure or matplotlib.figure.SubFigure
        Figure containing the polar histogram. If ``ax`` is supplied, this is
        the figure that ``ax`` belongs to.
    ax : matplotlib.projections.polar.PolarAxes
        Polar axes on which the histogram was drawn.

    Raises
    ------
    ValueError
        If ``bin_width_deg`` is not positive, or if a provided ``ax`` is
        not a :class:`~matplotlib.projections.polar.PolarAxes`.

    See Also
    --------
    :meth:`xarray.DataArray.plot.hist` : Underlying histogram method.

    """
    if "space" in da.dims:
        validate_dims_coords(da, {"space": ["x", "y"]}, exact_coords=True)
        angles = cart2pol(da).sel(space_pol="phi", drop=True)
    elif "space_pol" in da.dims:
        validate_dims_coords(
            da, {"space_pol": ["rho", "phi"]}, exact_coords=True
        )
        angles = da.sel(space_pol="phi", drop=True)
    else:
        angles = da

    if "bins" not in kwargs:
        if bin_width_deg <= 0:
            raise logger.error(
                ValueError(
                    f"bin_width_deg must be positive, but got {bin_width_deg}."
                )
            )
        n_bins = max(1, round(360 / bin_width_deg))
        kwargs["bins"] = np.linspace(-np.pi, np.pi, n_bins + 1)

    kwargs.setdefault("density", True)

    fig: Figure | SubFigure
    if ax is None:
        fig, new_ax = plt.subplots(
            1, 1, figsize=(5, 5), subplot_kw={"projection": "polar"}
        )
        assert isinstance(new_ax, PolarAxes)
        polar_ax = new_ax
    else:
        if not isinstance(ax, PolarAxes):
            raise logger.error(
                ValueError(
                    "Provided axes must be a PolarAxes, "
                    f"but got {type(ax).__name__}."
                )
            )
        fig = ax.figure
        polar_ax = ax

    angles.plot.hist(ax=polar_ax, **kwargs)

    # Match movement's angle convention (0 at right, increasing clockwise)
    polar_ax.set_theta_direction(-1)
    polar_ax.set_theta_offset(0)
    polar_ax.set_xlabel("")

    xticks_deg = [0, 45, 90, 135, 180, -135, -90, -45]
    polar_ax.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
    polar_ax.set_xticklabels([f"{t}\N{DEGREE SIGN}" for t in xticks_deg])

    return fig, polar_ax
