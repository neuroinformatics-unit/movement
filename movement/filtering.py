"""Filter and interpolate tracks in ``movement`` datasets."""

from numbers import Real
from typing import Any, Literal

import numpy as np
import xarray as xr
from scipy import signal
from xarray.core.types import InterpOptions

from movement.utils.logging import log_to_attrs, logger
from movement.utils.reports import report_nan_values


def _validate_filter_array(
    data: xr.DataArray, filter_array: xr.DataArray
) -> None:
    """Check that ``filter_array`` can be used to filter ``data``.

    ``filter_array`` must be an :class:`xarray.DataArray` whose dimensions
    are a subset of those of ``data``, with identical coordinates along
    the shared dimensions. This prevents :meth:`xarray.DataArray.where`
    from silently broadcasting ``data`` over new dimensions, or aligning
    the two arrays by label and dropping non-matching data points.
    """
    if not isinstance(filter_array, xr.DataArray):
        raise logger.error(
            TypeError(
                "Expected filter_array to be an xarray.DataArray, "
                f"but got {type(filter_array).__name__}."
            )
        )
    extra_dims = set(filter_array.dims) - set(data.dims)
    if extra_dims:
        raise logger.error(
            ValueError(
                f"filter_array has dimensions {sorted(map(str, extra_dims))} "
                f"that are not present in data {data.dims}."
            )
        )
    try:
        xr.align(data, filter_array, join="exact", copy=False)
    except ValueError as e:
        raise logger.error(
            ValueError(
                "The sizes or coordinates of filter_array do not match "
                f"those of data along their shared dimensions: {e}"
            )
        ) from e


def _validate_threshold(threshold: float | None) -> float:
    """Check that ``threshold`` is a real number other than NaN.

    Returns ``threshold`` unchanged if it is valid.
    """
    if threshold is None:
        raise logger.error(
            ValueError(
                "threshold must be provided when filter_array is numeric."
            )
        )
    if not isinstance(threshold, Real) or isinstance(
        threshold, bool | np.bool_
    ):
        raise logger.error(
            TypeError(
                "Expected threshold to be a real number, "
                f"but got {type(threshold).__name__}."
            )
        )
    if np.isnan(threshold):
        raise logger.error(ValueError("threshold must not be NaN."))
    return threshold


def _threshold_mask(
    filter_array: xr.DataArray, threshold: float, keep_nan: bool
) -> xr.DataArray:
    """Return a mask of the points in a numeric ``filter_array`` to keep.

    Points are kept where ``filter_array`` is greater than or equal to
    ``threshold``, and also where it is NaN if ``keep_nan`` is True.
    """
    keep = filter_array >= threshold
    if keep_nan:
        keep = keep | filter_array.isnull()
    return keep


@log_to_attrs
def filter_by(
    data: xr.DataArray,
    filter_array: xr.DataArray,
    threshold: float | None = None,
    keep_nan: bool = True,
    print_report: bool = False,
) -> xr.DataArray:
    """Drop data points based on the values of another data array.

    Each point in ``data`` is kept or converted to NaN depending on the
    corresponding value in ``filter_array``:

    - If ``filter_array`` is boolean, it is used directly as a mask:
      points where it is ``True`` are kept, and points where it is
      ``False`` are converted to NaN. ``threshold`` must not be given.
    - If ``filter_array`` is numeric (integer or floating point),
      ``threshold`` is required: points where ``filter_array`` is greater
      than or equal to ``threshold`` are kept, and points where it is below
      ``threshold`` are converted to NaN. Points where ``filter_array`` is
      NaN are kept by default, but this can be changed via ``keep_nan``.

    Parameters
    ----------
    data
        The input data to be filtered.
    filter_array
        The data array to filter by, of boolean or numeric dtype.
        Its dimensions must be a subset of those of ``data``,
        and the coordinates of shared dimensions must be identical.
        Dimensions of ``data`` that are missing from ``filter_array``
        (e.g. ``space``) are broadcast over, so the same decision applies
        to every element along them.
    threshold
        The value below which data points are filtered out.
        Required if ``filter_array`` is numeric, and not allowed if it is
        boolean. Default is ``None``.
    keep_nan
        Whether to keep data points whose corresponding value in
        ``filter_array`` is NaN. Only relevant for numeric
        ``filter_array``. Default is ``True``.
    print_report
        Whether to print a report on the number of NaNs in the dataset
        before and after filtering. Default is ``False``.

    Returns
    -------
    xarray.DataArray
        The data with the same dimensions and coordinates as the input,
        where the points that did not pass the filter have been converted
        to NaN. Points that were already NaN in ``data`` remain NaN.

    Raises
    ------
    TypeError
        If ``filter_array`` is not an :class:`xarray.DataArray`
        of boolean or numeric dtype, or if ``threshold`` is not
        a real number.
    ValueError
        If ``filter_array`` has dimensions not present in ``data``,
        if the coordinates of shared dimensions do not match,
        if ``threshold`` is NaN, or if ``threshold`` is provided
        for a boolean ``filter_array`` or missing for a numeric one.

    See Also
    --------
    movement.filtering.filter_by_confidence :
        Convenience function for filtering by confidence scores.

    Notes
    -----
    ``filter_array`` is not aligned to ``data`` by label: unlike
    :meth:`xarray.DataArray.where`, mismatched coordinates raise an error
    instead of silently dropping data points.

    Examples
    --------
    Keep only the points that were manually edited (e.g. in the
    ``movement`` napari plugin), given a boolean ``edited`` array:

    >>> from movement.filtering import filter_by
    >>> position_edited = filter_by(ds.position, ds.edited)

    Drop the edited points instead, by inverting the mask:

    >>> position_unedited = filter_by(ds.position, ~ds.edited)

    Drop points with a confidence below 0.8, also dropping points with
    a NaN confidence value:

    >>> position_filtered = filter_by(
    ...     ds.position, ds.confidence, threshold=0.8, keep_nan=False
    ... )

    """
    _validate_filter_array(data, filter_array)

    dtype = filter_array.dtype
    if np.issubdtype(dtype, np.bool_):
        if threshold is not None:
            raise logger.error(
                ValueError(
                    "threshold must not be provided when filter_array is "
                    "boolean. Points where filter_array is True are kept."
                )
            )
        keep = filter_array
    elif np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.floating):
        threshold = _validate_threshold(threshold)
        keep = _threshold_mask(filter_array, threshold, keep_nan)
    else:
        raise logger.error(
            TypeError(
                "Expected filter_array to have a boolean or numeric dtype, "
                f"but got {dtype}."
            )
        )

    data_filtered = data.where(keep)
    if print_report:
        print(report_nan_values(data, "input"))
        print(report_nan_values(data_filtered, "output"))
    return data_filtered


@log_to_attrs
def filter_by_confidence(
    data: xr.DataArray,
    confidence: xr.DataArray,
    threshold: float = 0.6,
    keep_points_with_nan_confidence: bool = True,
    print_report: bool = False,
) -> xr.DataArray:
    """Drop data points below a certain confidence threshold.

    Data points with an associated confidence value below the threshold are
    converted to NaN. Data points with a missing (NaN) confidence value are
    kept by default, but this can be changed via
    ``keep_points_with_nan_confidence``.

    This is a convenience function for the common case of filtering by
    confidence scores. When ``confidence`` has the same coordinates as
    ``data`` along their shared dimensions, it is equivalent to calling
    :func:`movement.filtering.filter_by` with ``filter_array=confidence``
    and ``keep_nan=keep_points_with_nan_confidence``. Unlike
    :func:`movement.filtering.filter_by`, it does not check the dimensions
    and coordinates of ``confidence``, which is aligned with ``data``
    following :meth:`xarray.DataArray.where`.

    Parameters
    ----------
    data
        The input data to be filtered.
    confidence
        The data array containing confidence scores to filter by.
    threshold
        The confidence threshold below which datapoints are filtered.
        A default value of ``0.6`` is used. See notes for more information.
    keep_points_with_nan_confidence
        Whether to keep data points whose confidence value is NaN.
        Default is ``True``. See notes for more information.
    print_report
        Whether to print a report on the number of NaNs in the dataset
        before and after filtering. Default is ``False``.

    Returns
    -------
    xarray.DataArray
        The data where points with a confidence value below the
        user-defined threshold have been converted to NaNs.

    See Also
    --------
    movement.filtering.filter_by :
        Filter data by any boolean or numeric data array.

    Notes
    -----
    For the poses dataset case, note that the point-wise confidence values
    reported by various pose estimation frameworks are not standardised, and
    the range of values can vary. For example, DeepLabCut reports a likelihood
    value between 0 and 1, whereas the point confidence reported by SLEAP can
    range above 1. Therefore, the default threshold value will not be
    appropriate for all datasets and does not have the same meaning across
    pose estimation frameworks. We advise users to inspect the confidence
    values in their dataset and adjust the threshold accordingly.

    A missing (NaN) confidence value may mean that the point was manually
    annotated or edited, and therefore has no associated model confidence.
    For example, this is the case for points proof-read in SLEAP. Such
    points are the ones we should be most confident about, so they are kept
    by default. Set ``keep_points_with_nan_confidence=False`` to drop them
    instead.

    """
    keep = _threshold_mask(
        confidence, threshold, keep_points_with_nan_confidence
    )
    data_filtered = data.where(keep)
    if print_report:
        print(report_nan_values(data, "input"))
        print(report_nan_values(data_filtered, "output"))
    return data_filtered


@log_to_attrs
def interpolate_over_time(
    data: xr.DataArray,
    method: InterpOptions = "linear",
    max_gap: int | None = None,
    print_report: bool = False,
    **kwargs: Any,
) -> xr.DataArray:
    """Fill in NaN values by interpolating over the ``time`` dimension.

    This function calls :meth:`xarray.DataArray.interpolate_na` and can pass
    additional keyword arguments to it, depending on the chosen ``method``.
    See the xarray documentation for more details.

    Parameters
    ----------
    data
        The input data to be interpolated.
    method
        String indicating which method to use for interpolation.
        Default is ``linear``.
    max_gap
        Maximum size of gap, a continuous sequence of missing observations
        (represented as NaNs), to fill.
        The default value is ``None`` (no limit).
        Gap size is defined as the number of consecutive NaNs
        (see Notes for more information).
    print_report
        Whether to print a report on the number of NaNs in the dataset
        before and after interpolation. Default is ``False``.
    **kwargs
        Any ``**kwargs`` accepted by :meth:`xarray.DataArray.interpolate_na`,
        which in turn passes them verbatim to the underlying
        interpolation methods.

    Returns
    -------
    xarray.DataArray
        The data where NaN values have been interpolated over
        using the parameters provided.

    Notes
    -----
    The ``max_gap`` parameter differs slightly from that in
    :meth:`xarray.DataArray.interpolate_na`, in which the gap size
    is defined as the difference between the ``time`` coordinate values
    at the first data point after a gap and the last value before a gap.

    """
    data_interpolated = data.interpolate_na(
        dim="time",
        method=method,
        use_coordinate=False,
        max_gap=max_gap + 1 if max_gap is not None else None,
        **kwargs,
    )
    if print_report:
        print(report_nan_values(data, "input"))
        print(report_nan_values(data_interpolated, "output"))
    return data_interpolated


@log_to_attrs
def rolling_filter(
    data: xr.DataArray,
    window: int,
    statistic: Literal["median", "mean", "max", "min"] = "median",
    min_periods: int | None = None,
    print_report: bool = False,
) -> xr.DataArray:
    """Apply a rolling window filter across time.

    This function uses :meth:`xarray.DataArray.rolling` to apply a rolling
    window filter across the ``time`` dimension of the input data and computes
    the specified ``statistic`` over each window.

    Parameters
    ----------
    data
        The input data array.
    window
        The size of the rolling window, representing the fixed number
        of observations used for each window.
    statistic
        Which statistic to compute over the rolling window.
        Options are ``median``, ``mean``, ``max``, and ``min``.
        The default is ``median``.
    min_periods
        Minimum number of observations in the window required to have
        a value (otherwise result is NaN). The default, None, is
        equivalent to setting ``min_periods`` equal to the size of the window.
        This argument is directly passed to the ``min_periods`` parameter of
        :meth:`xarray.DataArray.rolling`.
    print_report
        Whether to print a report on the number of NaNs in the dataset
        before and after smoothing. Default is ``False``.

    Returns
    -------
    xarray.DataArray
        The filtered data array.

    Notes
    -----
    By default, whenever one or more NaNs are present in the window,
    a NaN is returned to the output array. As a result, any
    stretch of NaNs present in the input data will be propagated
    proportionally to the size of the window (specifically, by
    ``floor(window/2)``). To control this behaviour, the
    ``min_periods`` option can be used to specify the minimum number of
    non-NaN values required in the window to compute a result. For example,
    setting ``min_periods=1`` will result in the filter returning NaNs
    only when all values in the window are NaN, since 1 non-NaN value
    is sufficient to compute the result.

    A ``window`` of 1 is a valid edge case: the input data is returned
    unchanged, since there is only one observation per window.

    """
    half_window = window // 2
    data_windows = data.pad(  # Pad the edges to avoid NaNs
        time=half_window, mode="reflect"
    ).rolling(  # Take rolling windows across time
        time=window, center=True, min_periods=min_periods
    )

    # Compute the statistic over each window
    allowed_statistics = ["mean", "median", "max", "min"]
    if statistic not in allowed_statistics:
        raise logger.error(
            ValueError(
                f"Invalid statistic '{statistic}'. "
                f"Must be one of {allowed_statistics}."
            )
        )

    data_rolled = getattr(data_windows, statistic)(skipna=True)

    # Remove the padded edges
    data_rolled = data_rolled.isel(
        time=slice(half_window, data_rolled.sizes["time"] - half_window)
    )

    # Optional: Print NaN report
    if print_report:
        print(report_nan_values(data, "input"))
        print(report_nan_values(data_rolled, "output"))

    return data_rolled


@log_to_attrs
def savgol_filter(
    data: xr.DataArray,
    window: int,
    polyorder: int = 2,
    print_report: bool = False,
    **kwargs,
) -> xr.DataArray:
    """Smooth data by applying a Savitzky-Golay filter over time.

    Parameters
    ----------
    data
        The input data to be smoothed.
    window
        The size of the smoothing window, representing the fixed number
        of observations used for each window.
    polyorder
        The order of the polynomial used to fit the samples. Must be
        less than ``window``. By default, a ``polyorder`` of
        2 is used.
    print_report
        Whether to print a report on the number of NaNs in the dataset
        before and after smoothing. Default is ``False``.
    **kwargs
        Additional keyword arguments are passed to
        :func:`scipy.signal.savgol_filter`.
        Note that the ``axis`` keyword argument may not be overridden,
        as the filter is always applied over the ``time`` dimension.


    Returns
    -------
    xarray.DataArray
        The data smoothed using a Savitzky-Golay filter with the
        provided parameters.

    Notes
    -----
    Uses the :func:`scipy.signal.savgol_filter` function to apply a
    Savitzky-Golay filter to the input data.
    See the SciPy documentation for more information on that function.

    Whenever one or more NaNs are present in a smoothing window of the
    input data, a NaN is returned to the output array. As a result, any
    stretch of NaNs present in the input data will be propagated
    proportionally to the size of the window (specifically, by
    ``floor(window/2)``). Note that, unlike
    :func:`movement.filtering.rolling_filter`, there is no ``min_periods``
    option to control this behaviour.

    The function raises a ``ValueError`` if NaNs are found within the signal's
    edge windows. To avoid this, fill any edge NaNs before filtering, or switch
    from the default ``mode='interp'`` to an alternative edge handling
    mode (e.g., ``mode='nearest'`` or ``mode='mirror'``).

    """
    if "axis" in kwargs:
        raise logger.error(
            ValueError("The 'axis' argument may not be overridden.")
        )
    time_axis = data.get_axis_num("time")
    data_smoothed = data.copy()
    try:
        data_smoothed.values = signal.savgol_filter(
            data,
            window,
            polyorder,
            axis=time_axis,
            **kwargs,
        )
    except ValueError as e:
        if "array must not contain infs or NaNs" in str(e):
            raise logger.error(
                ValueError(
                    "mode='interp' does not support NaNs in edge windows "
                    "with SciPy >= 1.17; use mode='nearest'/'mirror' or "
                    "fill edge NaNs before filtering."
                )
            ) from e
        raise  # Re-raise any other ValueError unchanged
    if print_report:
        print(report_nan_values(data, "input"))
        print(report_nan_values(data_smoothed, "output"))
    return data_smoothed
