import json
from contextlib import nullcontext as does_not_raise

import numpy as np
import pytest
import xarray as xr

from movement.filtering import (
    filter_by_confidence,
    filter_by_displacement,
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


def _make_1d_track(
    x_values: list[float],
    y_values: list[float] | None = None,
    time_coords: list[float] | None = None,
) -> xr.DataArray:
    """Build a minimal 2D poses position DataArray along one keypoint."""
    n_frames = len(x_values)
    y_vals = [0.0] * n_frames if y_values is None else y_values
    coords_time = np.arange(n_frames) if time_coords is None else time_coords
    arr = np.stack([x_values, y_vals], axis=1)[:, :, None, None].astype(float)
    return xr.DataArray(
        arr,
        dims=("time", "space", "keypoint", "individual"),
        coords={
            "time": coords_time,
            "space": ["x", "y"],
            "keypoint": ["centroid"],
            "individual": ["id_0"],
        },
        name="position",
    )


class TestFilterByDisplacement:
    """Test temporal displacement outlier filtering."""

    @pytest.mark.parametrize(
        "mode, expected_nan_times",
        [
            ("bidirectional", [3]),
            ("backward", [3, 4]),
            ("forward", [2, 3]),
        ],
    )
    def test_single_frame_spike_modes(self, mode, expected_nan_times):
        """Compare bidirectional vs unidirectional 1-frame spike handling."""
        pos = _make_1d_track([0.0, 1.0, 2.0, 50.0, 3.0, 4.0])
        filtered = filter_by_displacement(
            pos, max_displacement=5.0, mode=mode, print_report=True
        )
        nan_mask = (
            filtered.isnull().any("space").isel(keypoint=0, individual=0)
        )
        assert list(np.flatnonzero(nan_mask.values)) == expected_nan_times
        assert "log" in filtered.attrs
        log_entries = json.loads(filtered.attrs["log"])
        assert log_entries[-1]["operation"] == "filter_by_displacement"

    @pytest.mark.parametrize(
        "x_values, expected_nan_times",
        [
            ([50.0, 1.0, 2.0, 3.0], [0]),
            ([1.0, 2.0, 3.0, 50.0], [3]),
            ([1.0, 50.0, 2.0, 3.0], [1]),
            ([1.0, 2.0, 50.0, 3.0], [2]),
            ([50.0, 1.0], []),
            ([0.0, 1.0, 2.0, 50.0, 51.0, 52.0], []),
        ],
        ids=[
            "start_boundary_spike",
            "end_boundary_spike",
            "near_start_interior_spike",
            "near_end_interior_spike",
            "two_frame_ambiguous",
            "permanent_step_no_return",
        ],
    )
    def test_bidirectional_boundaries_and_permanent_step(
        self, x_values, expected_nan_times
    ):
        """Catch edge spikes without misflagging valid neighbors."""
        pos = _make_1d_track(x_values)
        filtered = filter_by_displacement(
            pos, max_displacement=5.0, mode="bidirectional"
        )
        nan_mask = (
            filtered.isnull().any("space").isel(keypoint=0, individual=0)
        )
        assert list(np.flatnonzero(nan_mask.values)) == expected_nan_times

    @pytest.mark.parametrize(
        "x_values, max_cluster_size, expected_nan_times",
        [
            ([12.0, 32.0, 35.0, 30.0, 15.0, 11.0, 13.0], 3, [1, 2, 3]),
            ([10.0, 12.0, 32.0, 35.0, 30.0, 15.0, 11.0, 13.0], 2, []),
            ([0.0, 50.0, 80.0, 81.0, 2.0, 3.0], 3, [1, 2, 3]),
            ([0.0, 1.0, 50.0, 51.0, 100.0, 101.0], 2, []),
            ([0.0, 50.0, np.nan, 51.0, 2.0], 3, [2]),
            ([0.0, 50.0, 1.0, 2.0], 3, [1]),
            ([50.0, 1.0], 3, []),
        ],
        ids=[
            "three_frame_cluster_caught",
            "cluster_exceeds_max_cluster_size",
            "multi_jump_cluster_caught",
            "non_returning_steps_ignored",
            "preexisting_nan_not_bridged",
            "single_spike_with_cluster_mode",
            "two_frames_with_cluster_mode",
        ],
    )
    def test_clustered_outliers(
        self, x_values, max_cluster_size, expected_nan_times
    ):
        """Detect bounded outlier clusters flanked by entry/exit jumps."""
        pos = _make_1d_track(x_values)
        filtered = filter_by_displacement(
            pos,
            max_displacement=10.0,
            mode="bidirectional",
            max_cluster_size=max_cluster_size,
        )
        nan_mask = (
            filtered.isnull().any("space").isel(keypoint=0, individual=0)
        )
        assert list(np.flatnonzero(nan_mask.values)) == expected_nan_times

    def test_min_displacement_and_combined_bounds(self):
        """Filter out stationary jitter below min_displacement and spikes."""
        # Frames 0..2 stationary (<0.5), 3..5 moving (~2.0), frame 6 spike
        pos = _make_1d_track([0.0, 0.1, 0.15, 2.2, 4.3, 6.4, 50.0, 8.5, 10.6])
        filtered = filter_by_displacement(
            pos,
            min_displacement=0.5,
            max_displacement=10.0,
            mode="bidirectional",
        )
        nan_mask = (
            filtered.isnull().any("space").isel(keypoint=0, individual=0)
        )
        assert list(np.flatnonzero(nan_mask.values)) == [0, 1, 6]

    @pytest.mark.parametrize(
        "mode, expected_nan_times",
        [
            ("backward", [1]),
            ("forward", [0]),
        ],
    )
    def test_min_displacement_unidirectional_and_equality(
        self, mode, expected_nan_times
    ):
        """Test unidirectional min_displacement and boundary equality."""
        # Step norms: 0.1, 0.5 (== min), 2.0
        pos = _make_1d_track([0.0, 0.1, 0.6, 2.6])
        filtered = filter_by_displacement(pos, min_displacement=0.5, mode=mode)
        nan_mask = (
            filtered.isnull().any("space").isel(keypoint=0, individual=0)
        )
        # Step of exact length 0.5 is NOT < 0.5, so only 0.1 is dropped
        assert list(np.flatnonzero(nan_mask.values)) == expected_nan_times

        # Verify strict > for max_displacement (step == 5.0 is kept)
        exact_max = _make_1d_track([0.0, 5.0, 10.0])
        assert (
            filter_by_displacement(exact_max, max_displacement=5.0)
            .notnull()
            .all()
        )

    def test_cluster_selective_per_keypoint_and_individual(
        self, valid_poses_dataset
    ):
        """Cluster filtering isolates only the corrupted keypoint/id."""
        pos = valid_poses_dataset.position.copy()
        pos.loc[
            {"time": [3, 4], "keypoint": "left", "individual": "id_0"}
        ] += 40.0
        filtered = filter_by_displacement(
            pos,
            max_displacement=5.0,
            mode="bidirectional",
            max_cluster_size=2,
        )
        left_0 = filtered.sel(keypoint="left", individual="id_0")
        assert left_0.sel(time=[3, 4]).isnull().all()
        assert left_0.drop_sel(time=[3, 4]).notnull().all()
        assert (
            filtered.sel(keypoint="centroid", individual="id_0")
            .notnull()
            .all()
        )
        assert filtered.sel(individual="id_1").notnull().all()

    def test_missing_required_dims_raises(self):
        """Missing time or space dimensions raise ValueError."""
        no_time = xr.DataArray(
            np.zeros((2, 1)),
            dims=("space", "individual"),
            coords={"space": ["x", "y"], "individual": ["id_0"]},
        )
        with pytest.raises(ValueError, match="time"):
            filter_by_displacement(no_time, max_displacement=5.0)

        no_y = xr.DataArray(
            np.zeros((3, 1)),
            dims=("time", "space"),
            coords={"time": [0, 1, 2], "space": ["x"]},
        )
        with pytest.raises(ValueError, match="space"):
            filter_by_displacement(no_y, max_displacement=5.0)

    @pytest.mark.parametrize(
        "valid_dataset",
        list_all_valid_datasets,
    )
    def test_on_valid_datasets_and_seconds(
        self, valid_dataset, helpers, request
    ):
        """Works on 2D poses/bboxes with/without NaNs and non-integer time."""
        ds = request.getfixturevalue(valid_dataset).copy()
        ds.coords["time"] = ds.coords["time"] * 0.1
        pos = ds.position.copy()
        # Baseline step norm in fixtures is sqrt(2) ~= 1.414
        pos.loc[{"time": pos.time.isel(time=5), "individual": "id_0"}] += 50.0
        filtered = filter_by_displacement(
            pos, max_displacement=5.0, mode="bidirectional"
        )
        assert helpers.count_nans(filtered) > helpers.count_nans(pos)
        assert list(filtered.dims) == list(pos.dims)

    def test_3d_transposed_and_short_time(self):
        """Supports 3D coords, transposed dims, and <2 time frames."""
        pos_3d = xr.DataArray(
            np.array(
                [
                    [[0.0, 0.0, 0.0]],
                    [[1.0, 1.0, 1.0]],
                    [[1.0, 1.0, 50.0]],
                    [[2.0, 2.0, 2.0]],
                ]
            ).transpose(1, 0, 2),
            dims=("individual", "time", "space"),
            coords={
                "individual": ["id_0"],
                "time": [0, 1, 2, 3],
                "space": ["x", "y", "z"],
            },
        )
        filtered = filter_by_displacement(pos_3d, max_displacement=5.0)
        assert list(filtered.dims) == ["individual", "time", "space"]
        assert filtered.sel(time=2).isnull().all()
        assert filtered.sel(time=[0, 1, 3]).notnull().all()

        short = pos_3d.isel(time=[0])
        short_filtered = filter_by_displacement(
            short, max_displacement=5.0, print_report=True
        )
        xr.testing.assert_equal(short_filtered, short)

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({}, "At least one"),
            ({"max_displacement": -1.0}, "non-negative"),
            ({"min_displacement": -0.5}, "non-negative"),
            (
                {"min_displacement": 5.0, "max_displacement": 2.0},
                "cannot be greater",
            ),
            ({"max_displacement": 5.0, "mode": "invalid"}, "Invalid mode"),
            (
                {"max_displacement": 5.0, "max_cluster_size": 0},
                "positive integer",
            ),
            (
                {"max_displacement": 5.0, "max_cluster_size": True},
                "positive integer",
            ),
            (
                {
                    "max_displacement": 5.0,
                    "mode": "backward",
                    "max_cluster_size": 2,
                },
                "only supported when mode='bidirectional'",
            ),
        ],
    )
    def test_invalid_arguments_raise(self, kwargs, match):
        """Invalid arguments raise descriptive ValueErrors."""
        pos = _make_1d_track([0.0, 1.0, 2.0])
        with pytest.raises(ValueError, match=match):
            filter_by_displacement(pos, **kwargs)
