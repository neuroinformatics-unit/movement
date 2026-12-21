"""Wrappers for plotting polar histograms."""

from typing import Any, Literal

import numpy as np
import xarray as xr
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure
from matplotlib.projections.polar import PolarAxes
from matplotlib.ticker import FuncFormatter

from movement.utils.logging import logger
from movement.utils.vector import cart2pol
from movement.validators.arrays import validate_dims_coords

type PolarHistInfoKeys = Literal["n", "bins"]


def _format_signed_degrees(theta: float, pos: int | None = None) -> str:
    """Format an angle in radians as signed degrees in (-180, 180]."""
    deg = -((-np.rad2deg(theta) + 180) % 360 - 180)
    return f"{int(round(deg))}\N{DEGREE SIGN}"


def plot_polar_histogram(
    da: xr.DataArray,
    bin_width_deg: float = 15.0,
    theta_zero_location: Literal[
        "N", "NW", "W", "SW", "S", "SE", "E", "NE"
    ] = "E",
    theta_direction: Literal["clockwise", "counterclockwise"] = "clockwise",
    ax: Axes | None = None,
    **kwargs: Any,
) -> tuple[Figure | SubFigure, PolarAxes, dict[PolarHistInfoKeys, np.ndarray]]:
    """Plot a polar histogram of angles or 2D vectors.

    If ``da`` contains 2D Cartesian vectors (``space=["x", "y"]``) or polar
    vectors (``space_pol=["rho", "phi"]``), their polar angles ``phi`` in
    radians are extracted before plotting. Otherwise, ``da`` is treated as
    containing angles in radians directly.

    All angles—regardless of their input range (e.g. ``[0, 2*pi)`` or
    unwrapped angles)—are wrapped to ``(-pi, pi]`` before binning. All
    dimensions other than ``space`` or ``space_pol`` are pooled into a single
    histogram; select a specific individual or keypoint beforehand if you want
    to plot a subset.

    Parameters
    ----------
    da
        A data array containing 2D vectors (with ``space=["x", "y"]`` or
        ``space_pol=["rho", "phi"]``) or angles in radians.
    bin_width_deg
        Width of each histogram bin in degrees, used when ``bins`` is not
        provided in ``kwargs``. Default is ``15.0``.
    theta_zero_location
        Location of ``0`` degrees on the polar plot (passed to
        :meth:`~matplotlib.projections.polar.PolarAxes.set_theta_zero_location`).
        Default is ``"E"`` (right).
    theta_direction
        Direction in which angles increase (``"clockwise"`` or
        ``"counterclockwise"``). Default is ``"clockwise"``, which matches
        image/video coordinates where the y-axis points down; use
        ``"counterclockwise"`` for coordinates where the y-axis points up.
    ax
        Polar axes object on which to draw the histogram. If ``None``
        (default), a new figure and polar axes are created.
    **kwargs
        Additional keyword arguments passed to
        :meth:`matplotlib.axes.Axes.hist`. By default, ``density=True``,
        ``range=(-pi, pi)``, and ``bins`` are evenly spaced over
        ``[-pi, pi]`` according to ``bin_width_deg``.

    Returns
    -------
    fig : matplotlib.figure.Figure or matplotlib.figure.SubFigure
        Figure containing the polar histogram. If ``ax`` is supplied, this is
        the figure that ``ax`` belongs to.
    ax : matplotlib.projections.polar.PolarAxes
        Polar axes on which the histogram was drawn.
    hist_info : dict[Literal['n', 'bins'], numpy.ndarray]
        Dictionary containing the ``n`` (bin values/densities) and ``bins``
        (bin edges in ``(-pi, pi]``) arrays returned by
        :meth:`matplotlib.axes.Axes.hist`.

    Raises
    ------
    TypeError
        If ``da`` is not an :class:`xarray.DataArray`.
    ValueError
        If ``bin_width_deg`` is not positive, if ``da`` has invalid spatial
        dimensions/coordinates, or if a provided ``ax`` is not a
        :class:`~matplotlib.projections.polar.PolarAxes`.

    See Also
    --------
    :meth:`matplotlib.axes.Axes.hist` : The underlying plotting function.

    Examples
    --------
    Compute a mouse's forward vector and plot a polar histogram of its
    orientation angles:

    >>> from movement import sample_data
    >>> from movement.kinematics import compute_forward_vector
    >>> from movement.plots import plot_polar_histogram
    >>> ds = sample_data.fetch_dataset("DLC_single-mouse_EPM.predictions.h5")
    >>> forward_vec = compute_forward_vector(
    ...     ds.position, left_keypoint="left_ear", right_keypoint="right_ear"
    ... )
    >>> fig, ax, hist_info = plot_polar_histogram(
    ...     forward_vec, bin_width_deg=10
    ... )

    """
    if not isinstance(da, xr.DataArray):
        raise logger.error(
            TypeError(
                f"Expected an xarray.DataArray, but got {type(da).__name__}."
            )
        )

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

    # Wrap all angles to (-pi, pi] and drop NaNs before binning
    wrapped = np.pi - (np.pi - angles.values.ravel()) % (2 * np.pi)
    values = wrapped[~np.isnan(wrapped)]

    if "bins" not in kwargs:
        if bin_width_deg <= 0:
            raise logger.error(
                ValueError(
                    f"bin_width_deg must be positive, but got {bin_width_deg}."
                )
            )
        n_bins = max(1, round(360 / bin_width_deg))
        kwargs["bins"] = np.linspace(-np.pi, np.pi, n_bins + 1)

    kwargs.setdefault("range", (-np.pi, np.pi))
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

    n, bins, _ = polar_ax.hist(values, **kwargs)

    polar_ax.set_theta_zero_location(theta_zero_location)
    polar_ax.set_theta_direction(theta_direction)
    polar_ax.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
    polar_ax.xaxis.set_major_formatter(FuncFormatter(_format_signed_degrees))

    hist_info: dict[PolarHistInfoKeys, np.ndarray] = {
        "n": np.asarray(n),
        "bins": bins,
    }
    return fig, polar_ax, hist_info
