import warnings
from contextlib import nullcontext as does_not_raise

import numpy as np
import pytest
import xarray as xr

from movement.filtering import (
    filter_by_confidence,
    interpolate_over_time,
    rolling_filter,
    savgol_filter,
)
from movement.io import load_poses

# Dataset fixtures
list_valid_datasets_without_nans = [
    "valid_poses_dataset",
    "valid_bboxes_dataset",
]
list_valid_datasets_with_nans = [
    f"{dataset}_with_nan" for dataset in list_valid_datasets_without_nans
]
list_all_valid_datasets = (
    list_valid_datasets_without_nans + list_valid_datasets_with_nans
)


@pytest.mark.parametrize(
    "valid_dataset",
    list_all_valid_datasets,
)
class TestFilteringValidDataset:
    """Test rolling and savgol filtering on
    valid datasets with/without NaNs.
    """

    @pytest.mark.parametrize(
        ("filter_func, filter_kwargs"),
        [
            (rolling_filter, {"window": 3, "statistic": "median"}),
            (savgol_filter, {"window": 3, "polyorder": 2, "mode": "nearest"}),
        ],
    )
    def test_filter_with_nans_on_position(
        self, filter_func, filter_kwargs, valid_dataset, helpers, request
    ):
        """Test NaN behaviour of the rolling and SG filters.
        Both filters should set all values to NaN if one element of the
        sliding window is NaN.
        """
        # Expected number of nans in the position array per individual
        expected_nans_in_filtered_position_per_indiv = {
            "valid_poses_dataset": [0, 0],  # no nans in input
            "valid_bboxes_dataset": [0, 0],  # no nans in input
            "valid_poses_dataset_with_nan": [38, 0],
            "valid_bboxes_dataset_with_nan": [14, 0],
        }
        # Filter position
        valid_input_dataset = request.getfixturevalue(valid_dataset)
        position_filtered = filter_func(
            valid_input_dataset.position, **filter_kwargs, print_report=True
        )
        # Compute n nans in position after filtering per individual
        n_nans_after_filtering_per_indiv = [
            helpers.count_nans(position_filtered.isel(individual=i))
            for i in range(valid_input_dataset.sizes["individual"])
        ]
        # Check number of nans per indiv is as expected
        assert (
            n_nans_after_filtering_per_indiv
            == expected_nans_in_filtered_position_per_indiv[valid_dataset]
        )

    @pytest.mark.parametrize(
        "override_kwargs, expected_exception",
        [
            ({"mode": "nearest", "print_report": True}, does_not_raise()),
            ({"axis": 1}, pytest.raises(ValueError)),
            ({"mode": "nearest", "axis": 1}, pytest.raises(ValueError)),
            (  # polyorder >= window: re-raised unchanged by savgol_filter
                {"polyorder": 5},
                pytest.raises(ValueError, match="polyorder"),
            ),
        ],
    )
    def test_savgol_filter_kwargs_override(
        self, valid_dataset, override_kwargs, expected_exception, request
    ):
        """Test that overriding keyword arguments in the
        Savitzky-Golay filter works, except for the ``axis`` argument,
        which should raise a ValueError.
        """
        with expected_exception:
            savgol_filter(
                request.getfixturevalue(valid_dataset).position,
                window=3,
                **override_kwargs,
            )

    @pytest.mark.parametrize(
        "statistic, expected_exception",
        [
            ("mean", does_not_raise()),
            ("median", does_not_raise()),
            ("max", does_not_raise()),
            ("min", does_not_raise()),
            ("invalid", pytest.raises(ValueError, match="Invalid statistic")),
        ],
    )
    def test_rolling_filter_statistic(
        self, valid_dataset, statistic, expected_exception, request
    ):
        """Test that the rolling filter works with different statistics."""
        with expected_exception:
            rolling_filter(
                request.getfixturevalue(valid_dataset).position,
                window=3,
                statistic=statistic,
            )

    def test_rolling_filter_window_1(self, valid_dataset, request):
        """Test that a rolling filter with a window of 1 returns the
        input data unchanged, instead of an empty array.
        """
        position = request.getfixturevalue(valid_dataset).position
        position_filtered = rolling_filter(position, window=1)
        assert position_filtered.sizes["time"] == position.sizes["time"]
        xr.testing.assert_allclose(position_filtered, position)


@pytest.mark.parametrize(
    "valid_dataset_with_nan",
    list_valid_datasets_with_nans,
)
class TestFilteringValidDatasetWithNaNs:
    """Test filtering functions on datasets with NaNs."""

    @pytest.mark.parametrize(
        "max_gap, expected_n_nans_in_position",
        [(None, [22, 0]), (0, [28, 6]), (1, [26, 4]), (2, [22, 0])],
        # expected total n nans: [poses, bboxes]
    )
    def test_interpolate_over_time_on_position(
        self,
        valid_dataset_with_nan,
        max_gap,
        expected_n_nans_in_position,
        helpers,
        request,
    ):
        """Test that the number of NaNs decreases after linearly interpolating
        over time and that the resulting number of NaNs is as expected
        for different values of ``max_gap``.
        """
        valid_dataset_in_frames = request.getfixturevalue(
            valid_dataset_with_nan
        )
        # Get position array with time unit in frames & seconds
        # assuming 10 fps = 0.1 s per frame
        valid_dataset_in_seconds = valid_dataset_in_frames.copy()
        valid_dataset_in_seconds.coords["time"] = (
            valid_dataset_in_seconds.coords["time"] * 0.1
        )
        position = {
            "frames": valid_dataset_in_frames.position,
            "seconds": valid_dataset_in_seconds.position,
        }
        # Count number of NaNs
        n_nans_after_per_time_unit = {}
        for time_unit in ["frames", "seconds"]:
            # interpolate
            position_interp = interpolate_over_time(
                position[time_unit],
                method="linear",
                max_gap=max_gap,
                print_report=True,
            )
            # count nans
            n_nans_after_per_time_unit[time_unit] = helpers.count_nans(
                position_interp
            )
        # The number of NaNs should be the same for both datasets
        # as max_gap is based on number of missing observations (NaNs)
        assert (
            n_nans_after_per_time_unit["frames"]
            == n_nans_after_per_time_unit["seconds"]
        )
        # The number of NaNs after interpolating should be as expected
        n_nans_after = n_nans_after_per_time_unit["frames"]
        dataset_index = list_valid_datasets_with_nans.index(
            valid_dataset_with_nan
        )
        assert n_nans_after == expected_n_nans_in_position[dataset_index]

    @pytest.mark.parametrize(
        "window",
        [3, 5, 6, 10],  # input data has 10 frames
    )
    @pytest.mark.parametrize("filter_func", [rolling_filter, savgol_filter])
    def test_filter_with_nans_on_position_varying_window(
        self, valid_dataset_with_nan, window, filter_func, helpers, request
    ):
        """Test that the number of NaNs in the filtered position data
        increases at most by the filter's window length minus one
        multiplied by the number of consecutive NaNs in the input data.
        """
        # Prepare kwargs per filter
        kwargs = {"window": window}
        if filter_func == savgol_filter:
            kwargs["polyorder"] = 2
            # Use 'nearest' to avoid edge NaNs errors with 'interp' mode
            kwargs["mode"] = "nearest"

        valid_input_dataset = request.getfixturevalue(valid_dataset_with_nan)
        position_filtered = filter_func(
            valid_input_dataset.position,
            **kwargs,
        )
        # Count number of NaNs in the input and filtered position data
        n_total_nans_initial = helpers.count_nans(valid_input_dataset.position)
        n_consecutive_nans_initial = helpers.count_consecutive_nans(
            valid_input_dataset.position
        )
        n_total_nans_filtered = helpers.count_nans(position_filtered)
        max_nans_increase = (window - 1) * n_consecutive_nans_initial
        # Check that filtering does not reduce number of nans
        assert n_total_nans_filtered >= n_total_nans_initial
        # Check that the increase in nans is below the expected threshold
        assert (
            n_total_nans_filtered - n_total_nans_initial <= max_nans_increase
        )

    @pytest.mark.parametrize(
        "mode, expected_exception",
        [
            (None, pytest.raises(ValueError, match="mode='interp'")),
            ("interp", pytest.raises(ValueError, match="mode='interp'")),
            ("nearest", does_not_raise()),
            ("mirror", does_not_raise()),
        ],
        ids=[
            "default mode (interp): raise error",
            "explicitly pass mode=interp: raise error",
            "explicitly pass mode=nearest: no error",
            "explicitly pass mode=mirror: no error",
        ],
    )
    def test_savgol_filter_mode_edge_nans(
        self, valid_dataset_with_nan, mode, expected_exception, request
    ):
        """Test savgol_filter edge-NaN behavior across modes.

        When mode is 'interp' and there are NaNs in the edge windows
        (which is the case for both types of valid_dataset_with_nan),
        a ValueError should be raised.
        """
        dataset = request.getfixturevalue(valid_dataset_with_nan)
        with expected_exception:
            kwargs = {"window": 3, "polyorder": 2}
            if mode is not None:
                kwargs["mode"] = mode
            savgol_filter(dataset.position, **kwargs)


@pytest.mark.parametrize(
    "valid_dataset_no_nans",
    list_valid_datasets_without_nans,
)
def test_filter_by_confidence_on_position(
    valid_dataset_no_nans, helpers, request
):
    """Test that points below the 0.6 confidence threshold are converted
    to NaN, whereas points with a NaN confidence value are kept.
    """
    valid_input_dataset = request.getfixturevalue(valid_dataset_no_nans)
    # Set the confidence of individual id_0 at times 0 and 1 to NaN,
    # on top of the 5 pre-existing low-confidence points
    confidence = valid_input_dataset.confidence.copy()
    confidence.loc[{"time": [0, 1], "individual": "id_0"}] = np.nan
    # Filter position by confidence
    position_filtered = filter_by_confidence(
        valid_input_dataset.position,
        confidence=confidence,
        threshold=0.6,
        print_report=True,
    )
    # Only the 5 low-confidence points are dropped, as points with a
    # NaN confidence value are kept by default.
    n_low_confidence_pts = 5
    assert helpers.count_nans(position_filtered) == (
        valid_input_dataset.sizes["space"] * n_low_confidence_pts
    )


@pytest.mark.parametrize(
    "keep_points_with_nan_confidence",
    [
        pytest.param(True, id="keep proof-read points (default)"),
        pytest.param(False, id="drop proof-read points"),
    ],
)
def test_filter_by_confidence_on_proofread_data(
    sleap_analysis_file, keep_points_with_nan_confidence, helpers
):
    """Test filtering by confidence on manually proof-read SLEAP data.

    All points in this dataset were proof-read in SLEAP, and therefore
    have a missing (NaN) confidence value despite holding a valid position.
    Such points should survive filtering by default.
    """
    ds = load_poses.from_sleap_file(sleap_analysis_file)
    # Verify all points are proof-read, i.e. NaN confidence, valid position
    assert ds.confidence.isnull().all()
    assert ds.position.notnull().all()

    position_filtered = filter_by_confidence(
        ds.position,
        ds.confidence,
        keep_points_with_nan_confidence=keep_points_with_nan_confidence,
    )
    # All points are kept by default, and dropped otherwise
    expected_n_nans = (
        0 if keep_points_with_nan_confidence else ds.position.size
    )
    assert helpers.count_nans(position_filtered) == expected_n_nans


def _make_time_series(values, time=None):
    """Return a single-track DataArray with the given values over time.

    If ``time`` is None, the ``time`` dimension has no coordinate.
    """
    values = np.asarray(values, dtype=float)
    return xr.DataArray(
        values.reshape(-1, 1, 1, 1),
        dims=("time", "space", "keypoint", "individual"),
        coords=None if time is None else {"time": time},
    )


def _interpolate_and_record_uneven_time_warnings(data, **kwargs):
    """Call ``interpolate_over_time`` and return the result along with
    any uneven time spacing warnings emitted.
    """
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = interpolate_over_time(data, **kwargs)
    uneven_warnings = [
        w for w in record if "unevenly spaced" in str(w.message)
    ]
    return result, uneven_warnings


DT_START = np.datetime64("2026-01-01T00:00:00", "ns")


@pytest.mark.parametrize(
    "time, expect_warning",
    [
        pytest.param([0.0, 1.0, 10.0], True, id="uneven float"),
        pytest.param([0, 1, 10], True, id="uneven int"),
        pytest.param([0.0, 1e-12, 1e-11], True, id="uneven tiny steps"),
        pytest.param(
            DT_START + np.array([0, 1, 10], dtype="timedelta64[s]"),
            True,
            id="uneven datetime",
        ),
        pytest.param(
            np.array(["1700", "2000", "2400"], dtype="datetime64[s]"),
            True,
            id="uneven datetime spanning centuries",
        ),
        pytest.param(
            np.array([0, 1, 10], dtype="timedelta64[ms]"),
            True,
            id="uneven timedelta",
        ),
        pytest.param([0.0, 1.0, 2.0], False, id="even float"),
        pytest.param([0, 1, 2], False, id="even int"),
        pytest.param(
            np.array([4, 2, 0], dtype=np.uint64),
            False,
            id="even decreasing uint",
        ),
        pytest.param(
            DT_START + np.array([0, 1, 2], dtype="timedelta64[s]"),
            False,
            id="even datetime",
        ),
        pytest.param(
            np.array(
                ["2026-01-01T00:00:00", "NaT", "2026-01-01T00:00:10"],
                dtype="datetime64[ns]",
            ),
            False,
            id="NaT in time",
        ),
        pytest.param([0.0, np.nan, 10.0], False, id="NaN in time"),
        pytest.param(None, False, id="no time coordinate"),
    ],
)
def test_interpolate_over_time_uneven_time_warning(time, expect_warning):
    """Test that interpolation remains based on sample indices (#1227),
    and that a warning pointing to the caller is emitted only if the
    time coordinate is unevenly spaced.

    With values [0, NaN, 100], index-based interpolation yields 50,
    regardless of the time coordinate values. Time coordinates whose
    spacing cannot be assessed (NaN/NaT values) do not trigger a warning.
    """
    data = _make_time_series([0.0, np.nan, 100.0], time)
    result, uneven_warnings = _interpolate_and_record_uneven_time_warnings(
        data
    )
    assert result.isel(time=1).item() == 50.0
    assert len(uneven_warnings) == int(expect_warning)
    if expect_warning:
        assert uneven_warnings[0].category is UserWarning
        # stacklevel should point to the caller, not to movement internals
        assert uneven_warnings[0].filename == __file__


def test_interpolate_over_time_no_warning_for_cftime():
    """Test that a cftime ``time`` coordinate, whose spacing is not
    assessed, is interpolated as before without a warning.
    """
    pytest.importorskip("cftime")
    time = xr.date_range(
        "2000-01-01", periods=3, freq="D", calendar="noleap", use_cftime=True
    )
    data = _make_time_series([0.0, np.nan, 100.0], time)
    result, uneven_warnings = _interpolate_and_record_uneven_time_warnings(
        data
    )
    assert result.isel(time=1).item() == 50.0
    assert not uneven_warnings


@pytest.mark.parametrize(
    "time",
    [
        pytest.param(np.arange(10) * 0.1, id="float steps of 0.1"),
        pytest.param(np.arange(10) / 30, id="float steps of 1/30"),
        pytest.param(np.arange(10) * 1e-12, id="tiny float steps"),
        pytest.param(
            1_700_000_000_000_000_000 + np.arange(10) * 33_333_333,
            id="large int epoch timestamps in ns",
        ),
        pytest.param(
            np.arange(10) * (1 + np.array([0, 1, -1, 0, 1] * 2) * 1e-5),
            id="relative jitter of 1e-5",
        ),
    ],
)
def test_interpolate_over_time_no_warning_for_small_deviations(time):
    """Test that floating-point round-off or negligible jitter in an
    evenly spaced time coordinate does not trigger a warning.
    """
    values = np.arange(10, dtype=float)
    values[3:6] = np.nan
    data = _make_time_series(values, time)
    result, uneven_warnings = _interpolate_and_record_uneven_time_warnings(
        data
    )
    np.testing.assert_allclose(result.values.ravel(), np.arange(10))
    assert not uneven_warnings


@pytest.mark.parametrize(
    "values, time, kwargs",
    [
        pytest.param([0.0, 5.0, 100.0], [0.0, 1.0, 10.0], {}, id="no NaNs"),
        pytest.param(
            [np.nan, 1.0, 2.0, np.nan],
            [0.0, 1.0, 10.0, 11.0],
            {},
            id="NaNs only at edges",
        ),
        pytest.param(
            [0.0, np.nan, np.nan, 3.0],
            [0.0, 1.0, 2.0, 10.0],
            {"max_gap": 1},
            id="gap longer than max_gap",
        ),
        pytest.param(
            [np.nan, np.nan, np.nan], [0.0, 1.0, 10.0], {}, id="all NaNs"
        ),
        pytest.param([np.nan], [0.0], {}, id="single time point"),
        pytest.param([np.nan, 1.0], [0.0, 5.0], {}, id="two time points"),
    ],
)
def test_interpolate_over_time_no_warning_if_nothing_filled(
    values, time, kwargs
):
    """Test that no warning is emitted for unevenly spaced (or too short)
    time coordinates when no values are filled, and that the data is
    returned unchanged.
    """
    data = _make_time_series(values, time)
    result, uneven_warnings = _interpolate_and_record_uneven_time_warnings(
        data, **kwargs
    )
    xr.testing.assert_identical(result.drop_attrs(), data)
    assert not uneven_warnings


@pytest.mark.parametrize(
    "time, is_uneven",
    [
        pytest.param([0.0, 1.0, 2.0, 3.0], False, id="even time"),
        pytest.param([0.0, 1.0, 50.0, 100.0], True, id="uneven time"),
    ],
)
@pytest.mark.parametrize(
    "max_gap, expected",
    [
        pytest.param(None, [0.0, 10.0, 20.0, 30.0], id="max_gap=None"),
        pytest.param(1, [0.0, np.nan, np.nan, 30.0], id="max_gap=1"),
        pytest.param(2, [0.0, 10.0, 20.0, 30.0], id="max_gap=2"),
    ],
)
def test_interpolate_over_time_max_gap_counts_samples(
    time, is_uneven, max_gap, expected
):
    """Test that ``max_gap`` is the number of consecutive NaNs to fill,
    irrespective of the time coordinate values, that filled values are
    interpolated over sample indices, and that a warning is emitted
    only if the time coordinate is uneven and values were filled.
    """
    data = _make_time_series([0.0, np.nan, np.nan, 30.0], time)
    result, uneven_warnings = _interpolate_and_record_uneven_time_warnings(
        data, max_gap=max_gap
    )
    np.testing.assert_array_equal(result.values.ravel(), expected)
    values_filled = not np.isnan(expected).any()
    assert len(uneven_warnings) == int(is_uneven and values_filled)
