"""Filter and interpolate tracks in ``movement`` datasets."""

from typing import Any, Literal

import numpy as np
import xarray as xr
from scipy import signal
from xarray.core.types import InterpOptions

from movement.utils.logging import log_to_attrs, logger
from movement.utils.reports import report_nan_values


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
    keep = confidence >= threshold
    if keep_points_with_nan_confidence:
        keep = keep | confidence.isnull()
    data_filtered = data.where(keep)
    if print_report:
        print(report_nan_values(data, "input"))
        print(report_nan_values(data_filtered, "output"))
    return data_filtered


def _short_nan_gaps_mask(isna: xr.DataArray, max_gap: int) -> xr.DataArray:
    """Return a mask of NaN positions in runs of at most ``max_gap``."""

    def _mask_1d(values: np.ndarray) -> np.ndarray:
        mask = np.zeros(len(values), dtype=bool)
        start = 0
        while start < len(values):
            if not values[start]:
                start += 1
                continue
            end = start
            while end < len(values) and values[end]:
                end += 1
            if end - start <= max_gap:
                mask[start:end] = True
            start = end
        return mask

    mask = xr.apply_ufunc(
        _mask_1d,
        isna,
        input_core_dims=[["time"]],
        output_core_dims=[["time"]],
        vectorize=True,
        output_dtypes=[bool],
    )
    return mask.transpose(*isna.dims)


@log_to_attrs
def interpolate_over_time(
    data: xr.DataArray,
    method: InterpOptions
    | Literal["bfill", "ffill", "nearest", "constant"] = "linear",
    max_gap: int | None = None,
    print_report: bool = False,
    fill_value: float | None = None,
    **kwargs: Any,
) -> xr.DataArray:
    """Fill in NaN values over the ``time`` dimension.

    For interpolating methods, this function calls
    :meth:`xarray.DataArray.interpolate_na`. The methods ``bfill`` and
    ``ffill`` call :meth:`xarray.DataArray.bfill` and
    :meth:`xarray.DataArray.ffill`, respectively. The method ``constant``
    replaces missing values with ``fill_value``.

    Parameters
    ----------
    data
        The input data to be filled.
    method
        String indicating how to fill missing values. Interpolating methods
        accepted by :meth:`xarray.DataArray.interpolate_na` (e.g.
        ``linear``, ``nearest``, ``cubic``) are supported, along with
        ``bfill`` (backward fill), ``ffill`` (forward fill), and
        ``constant``. Default is ``linear``.
    max_gap
        Maximum size of gap, a continuous sequence of missing observations
        (represented as NaNs), to fill.
        The default value is ``None`` (no limit).
        Gap size is defined as the number of consecutive NaNs
        (see Notes for more information).
    print_report
        Whether to print a report on the number of NaNs in the dataset
        before and after filling. Default is ``False``.
    fill_value
        Value used to replace missing values when ``method="constant"``.
        Must be provided for that method and is ignored otherwise.
    **kwargs
        Additional keyword arguments passed to the underlying xarray method
        (:meth:`xarray.DataArray.interpolate_na`,
        :meth:`xarray.DataArray.bfill`, or
        :meth:`xarray.DataArray.ffill`).

    Returns
    -------
    xarray.DataArray
        The data with NaN values filled using the parameters provided.

    Raises
    ------
    ValueError
        If ``fill_value`` is not provided when ``method="constant"``.

    Notes
    -----
    For interpolating methods, the ``max_gap`` parameter differs slightly
    from that in :meth:`xarray.DataArray.interpolate_na`, in which the gap
    size is defined as the difference between the ``time`` coordinate values
    at the first data point after a gap and the last value before a gap.
    For ``bfill``, ``ffill``, and ``constant``, gaps are contiguous runs of
    NaNs along ``time``, including at the array edges.

    """
    if method in {"bfill", "ffill"}:
        data_interpolated = getattr(data, method)(
            dim="time", limit=max_gap, **kwargs
        )
    elif method == "constant":
        if fill_value is None:
            raise logger.error(
                ValueError(
                    "`fill_value` must be provided when method='constant'."
                )
            )
        if max_gap is None:
            data_interpolated = data.fillna(fill_value)
        else:
            gaps_mask = _short_nan_gaps_mask(data.isnull(), max_gap)
            data_interpolated = data.where(~gaps_mask, fill_value)
    else:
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
