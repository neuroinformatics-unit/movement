import json
from contextlib import nullcontext as does_not_raise

import numpy as np
import pytest
import xarray as xr

from movement.filtering import (
    filter_by,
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


@pytest.fixture
def position_and_filter_values():
    """Return a small position array and numeric filter values.

    The position array has dimensions ``time`` and ``space`` and contains
    no NaNs. The filter values span ``time`` only, and include a value
    exactly equal to 0.6 and a NaN.
    """
    position = xr.DataArray(
        np.arange(10, dtype=float).reshape(5, 2),
        dims=("time", "space"),
        coords={"time": np.arange(5), "space": ["x", "y"]},
    )
    filter_values = xr.DataArray(
        [0.2, 0.5, 0.6, 0.9, np.nan],
        dims="time",
        coords={"time": np.arange(5)},
    )
    return position, filter_values


@pytest.mark.parametrize(
    "mask_type",
    ["all_true", "all_false", "mixed"],
)
@pytest.mark.parametrize(
    "valid_dataset_no_nans",
    list_valid_datasets_without_nans,
)
def test_filter_by_boolean_mask(valid_dataset_no_nans, mask_type, request):
    """Test that points are kept where a boolean mask is True and
    converted to NaN where it is False, without altering the inputs or
    the dimensions and coordinates of the data.
    """
    ds = request.getfixturevalue(valid_dataset_no_nans)
    # The mask spans every dimension of position except ``space``,
    # like the ``edited`` array produced by the napari plugin.
    mask = {
        "all_true": xr.ones_like(ds.confidence, dtype=bool),
        "all_false": xr.zeros_like(ds.confidence, dtype=bool),
        "mixed": ds.confidence >= 0.6,
    }[mask_type]
    position_before, mask_before = ds.position.copy(), mask.copy()

    position_filtered = filter_by(ds.position, mask)

    # Output has the same dims and coords as the input
    assert position_filtered.dims == ds.position.dims
    xr.testing.assert_identical(
        position_filtered.coords.to_dataset(),
        ds.position.coords.to_dataset(),
    )
    # NaNs are exactly where the mask is False, across all ``space`` coords
    expected_nans = ~mask.broadcast_like(ds.position).transpose(
        *ds.position.dims
    )
    np.testing.assert_array_equal(
        position_filtered.isnull().values, expected_nans.values
    )
    # Kept values are unchanged
    xr.testing.assert_equal(
        position_filtered.where(mask), ds.position.where(mask)
    )
    # Inputs are not mutated
    xr.testing.assert_identical(ds.position, position_before)
    xr.testing.assert_identical(mask, mask_before)


@pytest.mark.parametrize(
    "threshold, keep_nan, expected_kept_times",
    [
        pytest.param(0.6, True, [2, 3, 4], id="equal to threshold is kept"),
        pytest.param(0.6, False, [2, 3], id="drop NaN filter values"),
        pytest.param(0.5, True, [1, 2, 3, 4], id="lower threshold"),
        pytest.param(1.0, True, [4], id="all values below threshold"),
        pytest.param(0.0, False, [0, 1, 2, 3], id="all values above"),
        pytest.param(np.float64(0.6), True, [2, 3, 4], id="numpy threshold"),
    ],
)
def test_filter_by_numeric_threshold(
    position_and_filter_values, threshold, keep_nan, expected_kept_times
):
    """Test that points with a filter value greater than or equal to the
    threshold are kept, and that points with a NaN filter value are kept
    or dropped depending on ``keep_nan``.
    """
    position, filter_values = position_and_filter_values
    position_before = position.copy()

    position_filtered = filter_by(
        position, filter_values, threshold=threshold, keep_nan=keep_nan
    )

    assert position_filtered.dims == position.dims
    kept_times = position_filtered.time[
        position_filtered.notnull().all("space")
    ].values.tolist()
    assert kept_times == expected_kept_times
    # Dropped points are NaN across all ``space`` coords
    dropped = position_filtered.drop_sel(time=expected_kept_times)
    assert dropped.isnull().all()
    # Kept points retain their original values
    xr.testing.assert_equal(
        position_filtered.sel(time=expected_kept_times),
        position.sel(time=expected_kept_times),
    )
    xr.testing.assert_identical(position, position_before)


def test_filter_by_integer_filter_array(position_and_filter_values):
    """Test that integer filter arrays are treated as numeric."""
    position, _ = position_and_filter_values
    counts = xr.DataArray([0, 1, 2, 3, 4], dims="time")
    position_filtered = filter_by(position, counts, threshold=2)
    assert position_filtered.isel(time=[0, 1]).isnull().all()
    assert position_filtered.isel(time=[2, 3, 4]).notnull().all()


def test_filter_by_preserves_existing_nans(position_and_filter_values):
    """Test that NaNs already present in the data remain NaN, even where
    the filter would keep the point.
    """
    position, _ = position_and_filter_values
    position = position.copy()
    position[0, 0] = np.nan
    mask = xr.DataArray([True] * 5, dims="time")
    position_filtered = filter_by(position, mask)
    assert position_filtered.isnull().sum() == 1
    assert np.isnan(position_filtered[0, 0])


def test_filter_by_transposed_filter_array(valid_poses_dataset):
    """Test that the dimension order of the filter array does not matter,
    and that the output keeps the dimension order of the data.
    """
    confidence = valid_poses_dataset.confidence
    position = valid_poses_dataset.position
    position_filtered = filter_by(
        position, confidence.transpose(*confidence.dims[::-1]), threshold=0.6
    )
    assert position_filtered.dims == position.dims
    xr.testing.assert_equal(
        position_filtered, filter_by(position, confidence, threshold=0.6)
    )


@pytest.mark.parametrize(
    "filter_array_factory, kwargs, expected_exception, match",
    [
        pytest.param(
            lambda f: f.values,
            {"threshold": 0.6},
            TypeError,
            "Expected filter_array to be an xarray.DataArray",
            id="numpy array",
        ),
        pytest.param(
            lambda f: f.astype(str),
            {"threshold": 0.6},
            TypeError,
            "boolean or numeric dtype",
            id="string dtype",
        ),
        pytest.param(
            lambda f: f.astype(complex),
            {"threshold": 0.6},
            TypeError,
            "boolean or numeric dtype",
            id="complex dtype",
        ),
        pytest.param(
            lambda f: f.expand_dims(individual=["id_0", "id_1"]),
            {"threshold": 0.6},
            ValueError,
            r"dimensions \['individual'\] that are not present in data",
            id="extra dimension",
        ),
        pytest.param(
            lambda f: f.assign_coords(time=f.time + 1),
            {"threshold": 0.6},
            ValueError,
            "sizes or coordinates of filter_array do not match",
            id="shifted coordinates",
        ),
        pytest.param(
            lambda f: f.isel(time=slice(0, 3)),
            {"threshold": 0.6},
            ValueError,
            "sizes or coordinates of filter_array do not match",
            id="different size",
        ),
        pytest.param(
            lambda f: f >= 0.6,
            {"threshold": 0.6},
            ValueError,
            "threshold must not be provided when filter_array is boolean",
            id="threshold with boolean mask",
        ),
        pytest.param(
            lambda f: f,
            {},
            ValueError,
            "threshold must be provided when filter_array is numeric",
            id="numeric without threshold",
        ),
        pytest.param(
            lambda f: f,
            {"threshold": "0.6"},
            TypeError,
            "Expected threshold to be a real number",
            id="string threshold",
        ),
        pytest.param(
            lambda f: f,
            {"threshold": True},
            TypeError,
            "Expected threshold to be a real number",
            id="boolean threshold",
        ),
        pytest.param(
            lambda f: f,
            {"threshold": np.nan},
            ValueError,
            "threshold must not be NaN",
            id="NaN threshold",
        ),
    ],
)
def test_filter_by_invalid_inputs(
    position_and_filter_values,
    filter_array_factory,
    kwargs,
    expected_exception,
    match,
):
    """Test that invalid filter arrays and thresholds raise informative
    errors, instead of silently broadcasting or aligning the inputs.
    """
    position, filter_values = position_and_filter_values
    filter_array = filter_array_factory(filter_values)
    with pytest.raises(expected_exception, match=match):
        filter_by(position, filter_array, **kwargs)


@pytest.mark.parametrize(
    "threshold",
    [None, 0.0, 0.6, 0.9, 1.0],
    ids=lambda t: f"threshold={t}",
)
@pytest.mark.parametrize(
    "keep_points_with_nan_confidence",
    [True, False],
    ids=["keep NaN confidence", "drop NaN confidence"],
)
@pytest.mark.parametrize(
    "valid_dataset_no_nans",
    list_valid_datasets_without_nans,
)
def test_filter_by_confidence_matches_previous_implementation(
    valid_dataset_no_nans, threshold, keep_points_with_nan_confidence, request
):
    """Test that ``filter_by_confidence`` gives the same output as its
    previous implementation, and as ``filter_by``, including its default
    threshold of 0.6 (``threshold=None`` uses the default).
    """
    ds = request.getfixturevalue(valid_dataset_no_nans)
    confidence = ds.confidence.copy()
    confidence.loc[{"time": [0, 1], "individual": "id_0"}] = np.nan
    kwargs = {
        "keep_points_with_nan_confidence": keep_points_with_nan_confidence
    }
    if threshold is not None:
        kwargs["threshold"] = threshold

    position_filtered = filter_by_confidence(ds.position, confidence, **kwargs)

    # Previous implementation of filter_by_confidence
    threshold = 0.6 if threshold is None else threshold
    keep = confidence >= threshold
    if keep_points_with_nan_confidence:
        keep = keep | confidence.isnull()
    xr.testing.assert_equal(position_filtered, ds.position.where(keep))
    # Equivalent call to the generic function
    xr.testing.assert_equal(
        position_filtered,
        filter_by(
            ds.position,
            confidence,
            threshold=threshold,
            keep_nan=keep_points_with_nan_confidence,
        ),
    )


@pytest.mark.parametrize(
    "modify_inputs, expected_times, expected_kept_times",
    [
        pytest.param(
            lambda pos, conf: (pos, conf),
            [0, 1, 2, 3, 4],
            [2, 3, 4],
            id="matching coordinates",
        ),
        pytest.param(
            lambda pos, conf: (pos.isel(time=slice(1, 4)), conf),
            [1, 2, 3],
            [2, 3],
            id="sliced position, full confidence",
        ),
        pytest.param(
            lambda pos, conf: (pos, conf.assign_coords(time=conf.time + 2)),
            [2, 3, 4],
            [4],
            id="partially overlapping coordinates",
        ),
        pytest.param(
            lambda pos, conf: (pos, conf.assign_coords(time=conf.time + 0.5)),
            [],
            [],
            id="shifted coordinates",
        ),
        pytest.param(
            lambda pos, conf: (pos, conf.expand_dims(individual=["a", "b"])),
            [0, 1, 2, 3, 4],
            [2, 3, 4],
            id="additional dimension",
        ),
    ],
)
def test_filter_by_confidence_aligns_inputs(
    position_and_filter_values,
    modify_inputs,
    expected_times,
    expected_kept_times,
):
    """Test that ``filter_by_confidence`` keeps aligning ``confidence`` with
    ``data`` as before ``filter_by`` was introduced, instead of applying
    the stricter checks of ``filter_by``.

    Shared dimensions are aligned by label, keeping only the coordinates
    present in both arrays, and dimensions present only in ``confidence``
    are added to the output.
    """
    position, confidence = modify_inputs(*position_and_filter_values)
    position_filtered = filter_by_confidence(position, confidence)
    assert position_filtered.time.values.tolist() == expected_times
    kept = position_filtered.notnull().all(
        [d for d in position_filtered.dims if d != "time"]
    )
    assert position_filtered.time[kept].values.tolist() == expected_kept_times
    assert set(position_filtered.dims) == set(position.dims) | set(
        confidence.dims
    )


def test_filter_by_confidence_preserves_existing_nans(
    position_and_filter_values,
):
    """Test that NaNs already present in the data remain NaN after
    filtering by confidence, including where the point would be kept.
    """
    position, confidence = position_and_filter_values
    position = position.copy()
    position.loc[{"time": 3, "space": "x"}] = np.nan
    position_filtered = filter_by_confidence(position, confidence)
    # Times 0 and 1 are dropped (confidence < 0.6); time 3 was already NaN
    assert position_filtered.isel(time=[0, 1]).isnull().all()
    assert np.isnan(position_filtered.sel(time=3, space="x"))
    assert position_filtered.isnull().sum() == 5


@pytest.mark.parametrize(
    "filter_func, filter_kwargs",
    [
        (filter_by, {"threshold": 0.6}),
        (filter_by_confidence, {}),
    ],
)
def test_filter_by_logs_and_reports(
    valid_poses_dataset, filter_func, filter_kwargs, capsys
):
    """Test that each function logs a single operation under its own name,
    and that ``print_report`` prints NaN reports for input and output.
    """
    position_filtered = filter_func(
        valid_poses_dataset.position,
        valid_poses_dataset.confidence,
        print_report=True,
        **filter_kwargs,
    )
    log = json.loads(position_filtered.attrs["log"])
    assert [entry["operation"] for entry in log] == [filter_func.__name__]
    report = capsys.readouterr().out
    assert "input" in report
    assert "output" in report
