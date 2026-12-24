"""Filter and interpolate tracks in ``movement`` datasets."""

from typing import Any, Literal

import numpy as np
import xarray as xr
from scipy import signal
from xarray.core.types import InterpOptions

from movement.utils.logging import log_to_attrs, logger
from movement.utils.reports import report_nan_values
from movement.utils.vector import compute_norm
from movement.validators.arrays import validate_dims_coords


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


def _validate_displacement_args(
    max_displacement: float | None,
    min_displacement: float | None,
    mode: str,
    max_cluster_size: int,
) -> None:
    """Validate arguments passed to ``filter_by_displacement``."""
    if max_displacement is None and min_displacement is None:
        raise logger.error(
            ValueError(
                "At least one of 'max_displacement' or "
                "'min_displacement' must be provided."
            )
        )
    if max_displacement is not None and max_displacement < 0:
        raise logger.error(
            ValueError("'max_displacement' must be non-negative.")
        )
    if min_displacement is not None and min_displacement < 0:
        raise logger.error(
            ValueError("'min_displacement' must be non-negative.")
        )
    if (
        max_displacement is not None
        and min_displacement is not None
        and min_displacement > max_displacement
    ):
        raise logger.error(
            ValueError(
                "'min_displacement' cannot be greater than 'max_displacement'."
            )
        )
    allowed_modes = ("bidirectional", "backward", "forward")
    if mode not in allowed_modes:
        raise logger.error(
            ValueError(
                f"Invalid mode {mode!r}. Must be one of {allowed_modes}."
            )
        )
    if (
        not isinstance(max_cluster_size, int)
        or isinstance(max_cluster_size, bool)
        or max_cluster_size < 1
    ):
        raise logger.error(
            ValueError("'max_cluster_size' must be a positive integer.")
        )
    if mode != "bidirectional" and max_cluster_size > 1:
        raise logger.error(
            ValueError(
                "'max_cluster_size' > 1 is only supported when "
                "mode='bidirectional'."
            )
        )


def _compute_step_norms(
    data: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Compute incoming and outgoing Euclidean step norms along ``time``."""
    diff = data.diff(dim="time", label="lower")
    step_norm = compute_norm(diff)
    outgoing = step_norm.reindex(time=data.time)
    incoming = step_norm.assign_coords(
        time=data.time.isel(time=slice(1, None))
    ).reindex(time=data.time)
    return incoming, outgoing


def _detect_displacement_clusters_1d(
    pos_2d: np.ndarray,
    max_displacement: float,
    max_cluster_size: int,
) -> np.ndarray:
    """Flag bounded outlier clusters flanked by entry and exit jumps."""
    n_frames = pos_2d.shape[0]
    outliers = np.zeros(n_frames, dtype=bool)
    if n_frames < 3 or max_cluster_size < 2:
        return outliers
    step_norms = np.linalg.norm(np.diff(pos_2d, axis=0), axis=1)
    jump_indices = np.flatnonzero(step_norms > max_displacement)
    for i, k_enter in enumerate(jump_indices):
        for k_exit in jump_indices[i + 1 :]:
            cluster_len = int(k_exit - k_enter)
            if cluster_len > max_cluster_size:
                break
            if cluster_len < 2:
                continue
            # Do not bridge across pre-existing NaN gaps
            if np.isnan(step_norms[k_enter : k_exit + 1]).any():
                continue
            anchor_dist = float(
                np.linalg.norm(pos_2d[k_exit + 1] - pos_2d[k_enter])
            )
            max_span = (cluster_len + 1) * max_displacement
            if anchor_dist <= max_span:
                outliers[k_enter + 1 : k_exit + 1] = True
    return outliers


def _detect_high_displacement_outliers(
    data: xr.DataArray,
    incoming: xr.DataArray,
    outgoing: xr.DataArray,
    max_displacement: float,
    mode: Literal["bidirectional", "backward", "forward"],
    max_cluster_size: int,
) -> xr.DataArray:
    """Detect frames exceeding ``max_displacement`` according to ``mode``."""
    if mode == "backward":
        return incoming > max_displacement
    if mode == "forward":
        return outgoing > max_displacement

    # Interior 1-frame spikes: both incoming and outgoing steps jump
    both_jump = (incoming > max_displacement) & (outgoing > max_displacement)
    # Boundary / gap-adjacent single-frame jumps anchored by a smooth neighbor
    start_jump = (
        incoming.isnull()
        & (outgoing > max_displacement)
        & (outgoing.shift(time=-1) <= max_displacement)
    )
    end_jump = (
        outgoing.isnull()
        & (incoming > max_displacement)
        & (incoming.shift(time=1) <= max_displacement)
    )
    if max_cluster_size > 1:
        cluster_outliers: xr.DataArray = xr.apply_ufunc(
            _detect_displacement_clusters_1d,
            data,
            kwargs={
                "max_displacement": max_displacement,
                "max_cluster_size": max_cluster_size,
            },
            input_core_dims=[["time", "space"]],
            output_core_dims=[["time"]],
            vectorize=True,
        )
        # Boundary points adjacent to a detected cluster are valid anchors
        start_jump = start_jump & ~cluster_outliers.shift(
            time=-1, fill_value=False
        )
        end_jump = end_jump & ~cluster_outliers.shift(time=1, fill_value=False)
        return both_jump | start_jump | end_jump | cluster_outliers
    return both_jump | start_jump | end_jump


def _detect_low_displacement_outliers(
    incoming: xr.DataArray,
    outgoing: xr.DataArray,
    min_displacement: float,
    mode: Literal["bidirectional", "backward", "forward"],
) -> xr.DataArray:
    """Detect frames with step norms strictly below ``min_displacement``."""
    if mode == "backward":
        return incoming < min_displacement
    if mode == "forward":
        return outgoing < min_displacement
    both_small = (incoming < min_displacement) & (outgoing < min_displacement)
    start_small = incoming.isnull() & (outgoing < min_displacement)
    end_small = outgoing.isnull() & (incoming < min_displacement)
    return both_small | start_small | end_small


@log_to_attrs
def filter_by_displacement(
    data: xr.DataArray,
    max_displacement: float | None = None,
    min_displacement: float | None = None,
    mode: Literal["bidirectional", "backward", "forward"] = "bidirectional",
    max_cluster_size: int = 1,
    print_report: bool = False,
) -> xr.DataArray:
    """Drop data points with implausible frame-to-frame displacements.

    Points whose Euclidean displacement to adjacent time points violates
    ``max_displacement`` or ``min_displacement`` are converted to NaN.
    This acts as a post-hoc temporal smoothness outlier detector complementary
    to :func:`filter_by_confidence`.

    Parameters
    ----------
    data
        The input data containing position information, with ``time`` and
        ``space`` (containing ``["x", "y"]`` or ``["x", "y", "z"]``) as
        required dimensions.
    max_displacement
        Upper bound on frame-to-frame Euclidean displacement. Points violating
        this threshold (according to ``mode``) are set to NaN.
    min_displacement
        Lower bound on frame-to-frame Euclidean displacement. Points with
        step lengths strictly below this threshold (e.g., stationary tracking
        jitter) are set to NaN.
    mode
        Strategy for evaluating incoming (``t-1 -> t``) and outgoing
        (``t -> t+1``) displacements:

        - ``"bidirectional"`` (default): for ``max_displacement``, flags
          isolated spikes where both incoming and outgoing steps exceed the
          threshold, as well as boundary/gap-edge points jumping away from a
          smooth neighbor. Setting ``max_cluster_size > 1`` also flags short
          outlier segments flanked by an entry and exit jump. For
          ``min_displacement``, flags points where both adjacent steps (or the
          single available step at edges) fall below the threshold.
        - ``"backward"``: uni-directional check on incoming step ``t-1 -> t``.
        - ``"forward"``: uni-directional check on outgoing step ``t -> t+1``.
    max_cluster_size
        Maximum length (in frames) of consecutive outlier clusters to detect
        when ``mode="bidirectional"`` and ``max_displacement`` is set.
        Defaults to ``1`` (single-frame spikes only).
    print_report
        Whether to print a report on the number of NaNs in the dataset
        before and after filtering. Default is ``False``.

    Returns
    -------
    xarray.DataArray
        The filtered data array where flagged points have been converted
        to NaN.

    Raises
    ------
    ValueError
        If required dimensions/coordinates are missing, neither bound is
        provided, bounds are invalid, ``mode`` is unknown, or
        ``max_cluster_size`` is invalid.

    See Also
    --------
    filter_by_confidence : Filter points using model confidence scores.
    movement.kinematics.compute_forward_displacement : Forward displacement.
    movement.kinematics.compute_backward_displacement : Backward displacement.

    Notes
    -----
    When ``mode="bidirectional"``, interior points are flagged as high
    displacement outliers only when both the incoming and outgoing steps exceed
    ``max_displacement``. Boundary points (start/end of the track or adjacent
    to pre-existing NaN gaps) are also flagged if their single valid step
    exceeds ``max_displacement`` while the neighboring frame moves smoothly
    within ``max_displacement``. Setting ``max_cluster_size > 1`` extends
    this check to bounded outlier segments flanked by an entry and exit jump
    whose endpoints remain mutually consistent.

    """
    validate_dims_coords(data, {"time": [], "space": ["x", "y"]})
    _validate_displacement_args(
        max_displacement, min_displacement, mode, max_cluster_size
    )
    if data.sizes["time"] < 2:
        data_filtered = data.copy()
    else:
        incoming, outgoing = _compute_step_norms(data)
        is_outlier = xr.zeros_like(incoming, dtype=bool)
        if max_displacement is not None:
            is_outlier = is_outlier | _detect_high_displacement_outliers(
                data,
                incoming,
                outgoing,
                max_displacement,
                mode,
                max_cluster_size,
            )
        if min_displacement is not None:
            is_outlier = is_outlier | _detect_low_displacement_outliers(
                incoming, outgoing, min_displacement, mode
            )
        data_filtered = data.where(~is_outlier)

    if print_report:
        print(report_nan_values(data, "input"))
        print(report_nan_values(data_filtered, "output"))
    return data_filtered
