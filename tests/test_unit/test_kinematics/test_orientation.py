import re
from typing import Literal

import numpy as np
import pytest
import xarray as xr

from movement import kinematics


@pytest.fixture
def valid_data_array_for_forward_vector():
    """Return a position data array for an individual with 3 keypoints
    (left ear, right ear and nose), tracked for 4 frames, in x-y space.
    """
    time = [0, 1, 2, 3]
    individual = ["id_0"]
    keypoint = ["left_ear", "right_ear", "nose"]
    space = ["x", "y"]

    ds = xr.DataArray(
        [
            [[[1, 0], [-1, 0], [0, -1]]],  # time 0
            [[[0, 1], [0, -1], [1, 0]]],  # time 1
            [[[-1, 0], [1, 0], [0, 1]]],  # time 2
            [[[0, -1], [0, 1], [-1, 0]]],  # time 3
        ],
        dims=["time", "individual", "keypoint", "space"],
        coords={
            "time": time,
            "individual": individual,
            "keypoint": keypoint,
            "space": space,
        },
    )
    return ds


@pytest.fixture
def invalid_input_type_for_forward_vector(valid_data_array_for_forward_vector):
    """Return a numpy array of position values by individual, per keypoint,
    over time.
    """
    return valid_data_array_for_forward_vector.values


@pytest.fixture
def invalid_dimensions_for_forward_vector(valid_data_array_for_forward_vector):
    """Return a position DataArray in which the ``keypoint`` dimension has
    been dropped.
    """
    return valid_data_array_for_forward_vector.sel(keypoint="nose", drop=True)


@pytest.fixture
def invalid_spatial_dimensions_for_forward_vector(
    valid_data_array_for_forward_vector,
):
    """Return a position DataArray containing three spatial dimensions."""
    dataarray_3d = valid_data_array_for_forward_vector.pad(
        space=(0, 1), constant_values=0
    )
    return dataarray_3d.assign_coords(space=["x", "y", "z"])


@pytest.fixture
def valid_data_array_for_forward_vector_with_nan(
    valid_data_array_for_forward_vector,
):
    """Return a position DataArray where position values are NaN for the
    ``left_ear`` keypoint at time ``1``.
    """
    nan_dataarray = valid_data_array_for_forward_vector.where(
        (valid_data_array_for_forward_vector.time != 1)
        | (valid_data_array_for_forward_vector.keypoint != "left_ear")
    )
    return nan_dataarray


def test_compute_forward_vector(valid_data_array_for_forward_vector):
    """Test that the correct output forward direction vectors
    are computed from a valid mock dataset.
    """
    forward_vector = kinematics.compute_forward_vector(
        valid_data_array_for_forward_vector,
        "left_ear",
        "right_ear",
        camera_view="bottom_up",
    )
    forward_vector_flipped = kinematics.compute_forward_vector(
        valid_data_array_for_forward_vector,
        "left_ear",
        "right_ear",
        camera_view="top_down",
    )
    head_vector = kinematics.compute_head_direction_vector(
        valid_data_array_for_forward_vector,
        "left_ear",
        "right_ear",
        camera_view="bottom_up",
    )
    assert forward_vector.name == "forward_vector"
    assert forward_vector_flipped.name == "forward_vector"
    assert head_vector.name == "head_direction_vector"

    known_vectors = np.array([[[0, -1]], [[1, 0]], [[0, 1]], [[-1, 0]]])

    for output_array in [forward_vector, forward_vector_flipped, head_vector]:
        assert isinstance(output_array, xr.DataArray)
        for preserved_coord in ["time", "space", "individual"]:
            assert np.all(
                output_array[preserved_coord]
                == valid_data_array_for_forward_vector[preserved_coord]
            )
        assert set(output_array["space"].values) == {"x", "y"}
    assert np.equal(forward_vector.values, known_vectors).all()
    assert np.equal(forward_vector_flipped.values, known_vectors * -1).all()
    assert head_vector.equals(forward_vector)


@pytest.mark.parametrize(
    "input_data, expected_error, expected_match_str, keypoints",
    [
        (
            "invalid_input_type_for_forward_vector",
            TypeError,
            "must be an xarray.DataArray",
            ["left_ear", "right_ear"],
        ),
        (
            "invalid_dimensions_for_forward_vector",
            ValueError,
            "Input data must contain ['keypoint']",
            ["left_ear", "right_ear"],
        ),
        (
            "invalid_spatial_dimensions_for_forward_vector",
            ValueError,
            "must have exactly 2 spatial dimensions",
            ["left_ear", "right_ear"],
        ),
        (
            "valid_data_array_for_forward_vector",
            ValueError,
            "keypoints may not be identical",
            ["left_ear", "left_ear"],
        ),
    ],
)
def test_compute_forward_vector_with_invalid_input(
    input_data, keypoints, expected_error, expected_match_str, request
):
    """Test that ``compute_forward_vector`` catches errors
    correctly when passed invalid inputs.
    """
    # Get fixture
    input_data = request.getfixturevalue(input_data)

    # Catch error
    with pytest.raises(expected_error, match=re.escape(expected_match_str)):
        kinematics.compute_forward_vector(
            input_data, keypoints[0], keypoints[1]
        )


@pytest.mark.parametrize(
    "invalid_camera_view",
    ["topdown", "Top_down", "sideways", "", None],
)
@pytest.mark.parametrize(
    "function_name",
    [
        "compute_forward_vector",
        "compute_head_direction_vector",
        "compute_forward_vector_angle",
    ],
)
def test_orientation_functions_reject_invalid_camera_view(
    valid_data_array_for_forward_vector, invalid_camera_view, function_name
):
    """Test that orientation functions reject an invalid camera_view.

    Any value other than ``"top_down"`` or ``"bottom_up"`` (e.g. a typo
    such as ``"topdown"``) must raise a ValueError instead of silently
    using the ``"bottom_up"`` convention (see #1133).
    """
    function = getattr(kinematics, function_name)
    with pytest.raises(ValueError, match=re.escape("camera_view must be")):
        function(
            valid_data_array_for_forward_vector,
            "left_ear",
            "right_ear",
            camera_view=invalid_camera_view,
        )


def test_nan_behavior_forward_vector(
    valid_data_array_for_forward_vector_with_nan,
):
    """Test that ``compute_forward_vector()`` generates the
    expected output for a valid input DataArray containing ``NaN``
    position values at a single time (``1``) and keypoint
    (``left_ear``).
    """
    nan_time = 1
    forward_vector = kinematics.compute_forward_vector(
        valid_data_array_for_forward_vector_with_nan, "left_ear", "right_ear"
    )
    # trunk-ignore(bandit/B101)
    assert forward_vector.name == "forward_vector"
    # Check coord preservation
    for preserved_coord in ["time", "space", "individual"]:
        assert np.all(
            forward_vector[preserved_coord]
            == valid_data_array_for_forward_vector_with_nan[preserved_coord]
        )
    assert set(forward_vector["space"].values) == {"x", "y"}
    # Should have NaN values in the forward vector at time 1 and left_ear
    nan_values = forward_vector.sel(time=nan_time)
    assert nan_values.shape == (1, 2)
    assert np.isnan(nan_values).all(), (
        "NaN values not returned where expected!"
    )
    # Should have no NaN values in the forward vector in other positions
    assert not np.isnan(
        forward_vector.sel(
            time=[
                t
                for t in valid_data_array_for_forward_vector_with_nan.time
                if t != nan_time
            ]
        )
    ).any()


class TestForwardVectorAngle:
    """Test the compute_forward_vector_angle function.

    These tests are grouped together into a class to distinguish them from the
    other methods that are tested in the Kinematics module.

    Note that since this method is a combination of calls to two lower-level
    methods, we run limited input/output checks in this collection.
    Correctness of the results is delegated to the tests of the dependent
    methods, as appropriate.
    """

    x_axis = np.array([1.0, 0.0])
    y_axis = np.array([0.0, 1.0])
    sqrt_2 = np.sqrt(2.0)

    @pytest.fixture
    def spinning_on_the_spot(self) -> xr.DataArray:
        """Simulate data for an individual's head spinning on the spot.

        The left / right keypoints move in a circular motion counter-clockwise
        around the unit circle centred on the origin, always opposite each
        other.
        The left keypoint starts on the negative x-axis, and the motion is
        split into 8 time points of uniform rotation angles.
        """
        data = np.zeros(shape=(8, 2, 2), dtype=float)
        data[:, :, 0] = np.array(
            [
                -self.x_axis,
                (-self.x_axis - self.y_axis) / self.sqrt_2,
                -self.y_axis,
                (self.x_axis - self.y_axis) / self.sqrt_2,
                self.x_axis,
                (self.x_axis + self.y_axis) / self.sqrt_2,
                self.y_axis,
                (-self.x_axis + self.y_axis) / self.sqrt_2,
            ]
        )
        data[:, :, 1] = -data[:, :, 0]
        return xr.DataArray(
            data=data,
            dims=["time", "space", "keypoint"],
            coords={"space": ["x", "y"], "keypoint": ["left", "right"]},
        )

    @pytest.mark.parametrize(
        ["swap_left_right", "swap_camera_view"],
        [
            pytest.param(True, True, id="(TT) LR, Camera"),
            pytest.param(True, False, id="(TF) LR"),
            pytest.param(False, True, id="(FT) Camera"),
            pytest.param(False, False, id="(FF)"),
        ],
    )
    def test_antisymmetry_properties(
        self,
        push_into_range,
        spinning_on_the_spot: xr.DataArray,
        swap_left_right: bool,
        swap_camera_view: bool,
    ) -> None:
        r"""Test antisymmetry arises where expected.

        Reversing the right and left keypoints, or the camera position, has the
        effect of mapping angles to the "opposite side" of the unit circle.
        Explicitly;
        - :math:`\theta <= 0` is mapped to :math:`\theta + 180`,
        - :math:`\theta > 0` is mapped to :math:`\theta - 180`.

        In theory, the antisymmetry of ``angle_rotates`` should be covered by
        the underlying tests for ``compute_signed_angle_2d``, however we
        include this case here for additional checks in conjunction with other
        behaviour.
        """
        reference_vector = self.x_axis
        left_keypoint = "left"
        right_keypoint = "right"

        args_to_function = {}
        if swap_left_right:
            args_to_function["left_keypoint"] = right_keypoint
            args_to_function["right_keypoint"] = left_keypoint
        else:
            args_to_function["left_keypoint"] = left_keypoint
            args_to_function["right_keypoint"] = right_keypoint
        if swap_camera_view:
            args_to_function["camera_view"] = "bottom_up"

        # mypy call here is angry, https://github.com/python/mypy/issues/1969
        with_orientations_swapped = kinematics.compute_forward_vector_angle(
            data=spinning_on_the_spot,
            reference_vector=reference_vector,
            **args_to_function,  # type: ignore[arg-type]
        )
        without_orientations_swapped = kinematics.compute_forward_vector_angle(
            data=spinning_on_the_spot,
            left_keypoint=left_keypoint,
            right_keypoint=right_keypoint,
            reference_vector=reference_vector,
        )
        assert without_orientations_swapped.name == "forward_vector_angle"
        assert with_orientations_swapped.name == "forward_vector_angle"

        expected_orientations = without_orientations_swapped.copy(deep=True)
        if swap_left_right:
            expected_orientations = push_into_range(
                expected_orientations + np.pi, lower=-np.pi, upper=np.pi
            )
        if swap_camera_view:
            expected_orientations = push_into_range(
                expected_orientations + np.pi, lower=-np.pi, upper=np.pi
            )
        expected_orientations = push_into_range(expected_orientations)

        xr.testing.assert_allclose(
            with_orientations_swapped, expected_orientations
        )

    def test_in_degrees_toggle(
        self, spinning_on_the_spot: xr.DataArray
    ) -> None:
        """Test that angles can be returned in degrees or radians."""
        reference_vector = self.x_axis
        left_keypoint = "left"
        right_keypoint = "right"

        in_radians = kinematics.compute_forward_vector_angle(
            data=spinning_on_the_spot,
            left_keypoint=left_keypoint,
            right_keypoint=right_keypoint,
            reference_vector=reference_vector,
            in_degrees=False,
        )
        in_degrees = kinematics.compute_forward_vector_angle(
            data=spinning_on_the_spot,
            left_keypoint=left_keypoint,
            right_keypoint=right_keypoint,
            reference_vector=reference_vector,
            in_degrees=True,
        )
        assert in_radians.name == "forward_vector_angle"
        assert in_degrees.name == "forward_vector_angle"

        xr.testing.assert_allclose(in_degrees, np.rad2deg(in_radians))

    @pytest.mark.parametrize(
        ["transformation"],
        [pytest.param("scale"), pytest.param("translation")],
    )
    def test_transformation_invariance(
        self,
        spinning_on_the_spot: xr.DataArray,
        transformation: Literal["scale", "translation"],
    ) -> None:
        """Test that certain transforms of the data have no effect on
        the relative angle computed.

        - Translations applied to both keypoints (even if the translation
        changes with time) should not affect the result, so long as both
        keypoints receive the same translation (at each timepoint).
        - Scaling the right to left keypoint vector should not produce a
        different angle.
        """
        left_keypoint = "left"
        right_keypoint = "right"
        reference_vector = self.x_axis

        translated_data = spinning_on_the_spot.values.copy()
        n_time_pts = translated_data.shape[0]

        if transformation == "translation":
            # Effectively, the data is being translated (1,1)/time-point,
            # but its keypoints are staying in the same relative positions.
            translated_data += np.arange(n_time_pts).reshape(n_time_pts, 1, 1)
        elif transformation == "scale":
            # The left keypoint position is "stretched" further away from the
            # origin over time; for the time-point at index t,
            # a scale factor of (t+1) is applied to the left keypoint.
            # The right keypoint remains unscaled, but remains in the same
            # direction away from the left keypoint.
            translated_data[:, :, 0] *= np.arange(1, n_time_pts + 1).reshape(
                n_time_pts, 1
            )
        else:
            raise ValueError(f"Did not recognise case: {transformation}")
        translated_data = spinning_on_the_spot.copy(
            deep=True, data=translated_data
        )

        untranslated_output = kinematics.compute_forward_vector_angle(
            spinning_on_the_spot,
            left_keypoint=left_keypoint,
            right_keypoint=right_keypoint,
            reference_vector=reference_vector,
        )
        translated_output = kinematics.compute_forward_vector_angle(
            spinning_on_the_spot,
            left_keypoint=left_keypoint,
            right_keypoint=right_keypoint,
            reference_vector=reference_vector,
        )

        assert untranslated_output.name == "forward_vector_angle"
        assert translated_output.name == "forward_vector_angle"

        xr.testing.assert_allclose(untranslated_output, translated_output)

    def test_casts_from_tuple(
        self, spinning_on_the_spot: xr.DataArray
    ) -> None:
        """Test that tuples and lists are cast to numpy arrays,
        when given as the reference vector.
        """
        x_axis_as_tuple = (1.0, 0.0)
        x_axis_as_list = [1.0, 0.0]

        pass_numpy = kinematics.compute_forward_vector_angle(
            spinning_on_the_spot, "left", "right", self.x_axis
        )
        pass_tuple = kinematics.compute_forward_vector_angle(
            spinning_on_the_spot, "left", "right", x_axis_as_tuple
        )
        pass_list = kinematics.compute_forward_vector_angle(
            spinning_on_the_spot, "left", "right", x_axis_as_list
        )

        xr.testing.assert_allclose(pass_numpy, pass_tuple)
        xr.testing.assert_allclose(pass_numpy, pass_list)


def _rotating_angle(
    angular_velocity=10.0,
    angular_acceleration=0.0,
    n_frames=200,
    fps=40,
    time_in_frames=False,
    time=None,
):
    """Return wrapped angles (radians) of a 2D rotation.

    The unwrapped angle is ``w*t + 0.5*a*t**2`` with ``t`` in seconds,
    wrapped to (-pi, pi]. With the defaults (constant ``w``, ``a=0``) it
    crosses +-pi 8 times. ``time_in_frames`` only relabels the time
    coordinate with frame numbers. ``time`` (in seconds, e.g. irregularly
    spaced) overrides ``n_frames`` and ``fps``.
    """
    if time is None:
        time = np.arange(n_frames) / fps
    phase = angular_velocity * time + 0.5 * angular_acceleration * time**2
    coords = np.arange(time.size) if time_in_frames else time
    return xr.DataArray(
        np.angle(np.exp(1j * phase)), dims="time", coords={"time": coords}
    )


def _angle_to_vector(angle, scale=1.0):
    """Return 2D orientation vectors (space=[x, y]) for the given angles."""
    return (
        xr.concat([scale * np.cos(angle), scale * np.sin(angle)], dim="space")
        .assign_coords(space=["x", "y"])
        .transpose(*angle.dims, "space")
    )


def _rotating_vector(scale=1.0, **kwargs):
    """Return 2D orientation vectors of ``_rotating_angle(**kwargs)``."""
    return _angle_to_vector(_rotating_angle(**kwargs), scale=scale)


class TestAngularTimeDerivative:
    """Test compute_angular_time_derivative and its wrappers."""

    @pytest.fixture
    def noisy_angle(self):
        """Return ``_rotating_angle()`` plus noise, re-wrapped."""
        angle = _rotating_angle()
        noise = np.random.default_rng(seed=42).normal(0, 0.05, angle.size)
        return angle.copy(data=np.angle(np.exp(1j * (angle.values + noise))))

    @pytest.mark.parametrize("window", [None, 7], ids=["raw", "window_7"])
    @pytest.mark.parametrize(
        "time_in_frames, expected",
        [
            pytest.param(False, 10.0, id="time_in_seconds"),
            pytest.param(True, 10.0 / 40, id="time_in_frames"),
        ],
    )
    def test_constant_angular_velocity(self, time_in_frames, expected, window):
        """A constant-velocity rotation crossing +-pi yields that velocity on
        the input's time coordinate. With ``window``, the first and last
        ``window // 2`` frames are NaN.
        """
        data = _rotating_vector(scale=3.0, time_in_frames=time_in_frames)
        result = kinematics.compute_angular_time_derivative(
            data, order=1, window=window
        )
        xr.testing.assert_identical(result.time, data.time)
        h = 0 if window is None else window // 2
        interior = result.isel(time=slice(h, result.sizes["time"] - h))
        np.testing.assert_allclose(interior, expected, atol=1e-6)
        assert result.isnull().sum() == 2 * h

    @pytest.mark.parametrize("window", [None, 3], ids=["raw", "window_3"])
    @pytest.mark.parametrize(
        "step, expected_sign",
        [
            pytest.param(0.1, 1, id="towards_+y"),
            pytest.param(-0.1, -1, id="towards_-y"),
        ],
    )
    def test_sign_convention(self, step, expected_sign, window):
        """Rotating from +x towards +y (clockwise in image coordinates)
        gives a positive angular velocity, and the reverse a negative one.
        """
        angle = xr.DataArray(
            np.arange(5) * step, dims="time", coords={"time": np.arange(5)}
        )
        result = kinematics.compute_angular_time_derivative(
            _angle_to_vector(angle), order=1, window=window
        ).dropna("time")
        assert result.size > 0
        assert (np.sign(result) == expected_sign).all()

    @pytest.mark.parametrize("order", [1, 2])
    def test_raw_irregular_time(self, order):
        """Without ``window``, irregular time steps are handled exactly
        under a constant angular acceleration, away from the edges.
        """
        time = np.cumsum(np.random.default_rng(seed=0).uniform(0.5, 1.5, 50))
        vector = _rotating_vector(
            angular_velocity=0.4, angular_acceleration=0.002, time=time
        )
        expected = {1: 0.4 + 0.002 * time, 2: np.full_like(time, 0.002)}
        result = kinematics.compute_angular_time_derivative(
            vector, order=order
        )
        # One-sided differences at the edges spread one frame per order
        interior = slice(order, time.size - order)
        np.testing.assert_allclose(
            result.isel(time=interior), expected[order][interior], atol=1e-9
        )

    def test_window_matches_polyfit(self, noisy_angle):
        """The windowed estimate equals the slope of a least-squares line
        over the centred window, and the trailing-window recipe equals the
        slope over the window ending at each time point.
        """
        window = 7
        half = window // 2
        i = 100  # any frame far enough from the edges

        # Reference: slope of a straight line fitted to the unwrapped angle
        t = noisy_angle.time.values
        unwrapped = np.unwrap(noisy_angle.values)

        def fitted_slope(frames):
            return np.polyfit(t[frames], unwrapped[frames], deg=1)[0]

        result = kinematics.compute_angular_time_derivative(
            _angle_to_vector(noisy_angle), order=1, window=window
        )

        # Centred window: frames i - half, ..., i + half
        centred_frames = slice(i - half, i + half + 1)
        assert np.isclose(result.values[i], fitted_slope(centred_frames))

        # Trailing window (as in the example): frames i - window + 1, ..., i
        trailing = result.shift(time=half)
        trailing_frames = slice(i - window + 1, i + 1)
        assert np.isclose(trailing.values[i], fitted_slope(trailing_frames))

    def test_window_reduces_noise(self, noisy_angle):
        """The windowed estimate is less noisy than the raw one."""
        vector = _angle_to_vector(noisy_angle)
        raw = kinematics.compute_angular_time_derivative(vector, order=1)
        windowed = kinematics.compute_angular_time_derivative(
            vector, order=1, window=7
        )
        assert windowed.std() < raw.std()

    @pytest.mark.parametrize("window", [None, 9], ids=["raw", "window_9"])
    @pytest.mark.parametrize("order", [1, 2, 3])
    def test_constant_angular_acceleration(self, order, window):
        """Under a constant angular acceleration, orders 1, 2 and 3 give the
        linearly increasing velocity, the acceleration, and zero, away from
        the edges.
        """
        data = _rotating_vector(angular_velocity=1.0, angular_acceleration=4.0)
        t = data.time.values
        expected = {1: 1.0 + 4.0 * t, 2: np.full_like(t, 4.0), 3: 0 * t}[order]
        result = kinematics.compute_angular_time_derivative(
            data, order=order, window=window
        )
        # Edges are inexact (raw: one-sided differences, spreading one frame
        # per order) or NaN (windowed), so compare only the interior frames
        h = order if window is None else window // 2
        interior = slice(h, result.sizes["time"] - h)
        np.testing.assert_allclose(
            result.isel(time=interior), expected[interior], atol=1e-4
        )

    @pytest.mark.parametrize(
        "order, expected",
        [
            pytest.param(1, 10.0, id="order_1"),
            pytest.param(2, 0.0, id="order_2"),
        ],
    )
    @pytest.mark.parametrize("window", [None, 5], ids=["raw", "window"])
    @pytest.mark.parametrize(
        "nan_frames",
        [
            pytest.param([50, 51, 120], id="interior_gaps"),
            pytest.param([0, 1, 2, 197, 198, 199], id="leading_trailing"),
        ],
    )
    def test_nans_stay_local(self, window, order, expected, nan_frames):
        """NaNs (including at the edges) do not raise, and stay local."""
        vector = _rotating_vector()
        vector[nan_frames] = np.nan
        result = kinematics.compute_angular_time_derivative(
            vector, order=order, window=window
        )
        # Raw differences spread each NaN by one frame per order
        max_nans_per_gap = 1 + 2 * order if window is None else window
        assert result.isnull().sum() <= max_nans_per_gap * len(nan_frames)
        interior = result.isel(time=slice(5, -5)).dropna("time")
        np.testing.assert_allclose(interior, expected, atol=1e-6)

    @pytest.mark.parametrize("window", [None, 5], ids=["raw", "window"])
    def test_zero_length_vectors_treated_as_nan(self, window):
        """Zero-length vectors are undefined orientations, and give the
        same result as NaNs.
        """
        results = []
        for fill in [0.0, np.nan]:
            vector = _rotating_vector()
            vector[[0, 60]] = fill  # an edge and an interior frame
            results.append(
                kinematics.compute_angular_time_derivative(
                    vector, order=1, window=window
                )
            )
        xr.testing.assert_identical(*results)

    @pytest.mark.parametrize(
        "window, corrupted_frames",
        [
            # The steps into and out of the flipped frame
            pytest.param(None, [9, 10, 11], id="raw"),
            # Every window containing the flipped frame
            pytest.param(7, list(range(7, 14)), id="window"),
        ],
    )
    def test_keypoint_swap_stays_local(self, window, corrupted_frames):
        """A one-frame 180-degree flip (e.g. a left/right ear swap) during a
        turn corrupts only the outputs that use it, rather than leaving a
        spurious full revolution.
        """
        vector = _rotating_vector(angular_velocity=0.1, fps=1, n_frames=40)
        vector[10] = -vector[10]
        result = kinematics.compute_angular_time_derivative(
            vector, order=1, window=window
        )
        # NaNs compare as False, so are excluded here and checked separately
        corrupted = np.abs(result - 0.1) > 1e-9
        np.testing.assert_array_equal(
            np.flatnonzero(corrupted), corrupted_frames
        )
        # Only the windowed estimate's edges are NaN
        n_edge_nans = 0 if window is None else 2 * (window // 2)
        assert result.isnull().sum() == n_edge_nans

    @pytest.mark.parametrize(
        "dims",
        [
            pytest.param(("time", "space", "individual"), id="time_first"),
            pytest.param(("individual", "time", "space"), id="time_middle"),
            pytest.param(("individual", "space", "time"), id="time_last"),
        ],
    )
    @pytest.mark.parametrize("window", [None, 5], ids=["raw", "window"])
    @pytest.mark.parametrize("order", [1, 2])
    def test_extra_dims_and_dim_order(self, order, window, dims):
        """Each series is handled independently, whatever the dim order."""
        angle = _rotating_angle(
            angular_velocity=0.1, angular_acceleration=0.005, fps=1
        )
        angles = xr.concat([angle, -angle], dim="individual").assign_coords(
            individual=["id_0", "id_1"]
        )
        data = _angle_to_vector(angles).transpose(*dims)
        result = kinematics.compute_angular_time_derivative(
            data, order=order, window=window
        )
        assert result.dims == tuple(d for d in dims if d != "space")
        # Each series matches its own result as a plain (time, space) input
        for individual in angles.individual.values:
            alone = kinematics.compute_angular_time_derivative(
                _angle_to_vector(angles.sel(individual=individual)),
                order=order,
                window=window,
            )
            xr.testing.assert_allclose(
                result.sel(individual=individual), alone
            )

    @pytest.mark.parametrize("in_degrees", [False, True], ids=["rad", "deg"])
    @pytest.mark.parametrize("window", [None, 5], ids=["raw", "window"])
    @pytest.mark.parametrize(
        "wrapper, order, name",
        [
            pytest.param(
                kinematics.compute_angular_velocity,
                1,
                "angular_velocity",
                id="velocity",
            ),
            pytest.param(
                kinematics.compute_angular_acceleration,
                2,
                "angular_acceleration",
                id="acceleration",
            ),
        ],
    )
    def test_wrappers(self, wrapper, order, name, window, in_degrees):
        """Each wrapper returns the derivative of its order, in degrees if
        requested, named after the computed quantity.
        """
        vector = _rotating_vector(angular_acceleration=4.0)
        vector.attrs["log"] = '[{"operation": "upstream"}]'
        derivative = kinematics.compute_angular_time_derivative(
            vector, order=order, window=window
        )
        assert derivative.name == "angular_time_derivative"
        assert derivative.attrs == {}
        result = wrapper(vector, window=window, in_degrees=in_degrees)
        expected = np.rad2deg(derivative) if in_degrees else derivative
        xr.testing.assert_identical(result, expected.rename(name))

    @pytest.mark.parametrize(
        "data, kwargs, expected_exception, match",
        [
            pytest.param(
                _rotating_vector().values,
                {},
                TypeError,
                "must be an xarray.DataArray",
                id="not_a_dataarray",
            ),
            pytest.param(
                _rotating_vector().rename(time="frame"),
                {},
                ValueError,
                "as dimensions",
                id="no_time_dim",
            ),
            pytest.param(
                xr.DataArray(
                    np.ones((5, 3)),
                    dims=["time", "space"],
                    coords={"time": np.arange(5), "space": ["x", "y", "z"]},
                ),
                {},
                ValueError,
                "must only contain",
                id="3d_space",
            ),
            pytest.param(
                _rotating_angle(),
                {},
                ValueError,
                "as dimensions",
                id="angle_input",
            ),
            pytest.param(
                _rotating_vector(),
                {"order": 0},
                ValueError,
                "Order must be a positive integer",
                id="order_zero",
            ),
            pytest.param(
                _rotating_vector(),
                {"order": 1.0},
                ValueError,
                "Order must be a positive integer",
                id="order_float",
            ),
            *[
                pytest.param(
                    _rotating_vector(),
                    {"window": window},
                    ValueError,
                    "Window must be an odd",
                    id=case,
                )
                for window, case in [
                    (1, "window_too_small"),
                    (0, "window_zero"),
                    (-3, "window_negative"),
                    (4, "window_even"),
                    (5.0, "window_float"),
                ]
            ],
            pytest.param(
                _rotating_vector(),
                {"order": 3, "window": 3},
                ValueError,
                "Window must be an odd integer greater than the order",
                id="window_not_greater_than_order",
            ),
            pytest.param(
                _rotating_vector().assign_coords(time=np.arange(200) ** 1.1),
                {"window": 5},
                ValueError,
                "uniformly sampled",
                id="non_uniform_time",
            ),
            *[
                pytest.param(
                    _rotating_vector(n_frames=1),
                    kwargs,
                    ValueError,
                    "At least 2 time points are required",
                    id=case,
                )
                for kwargs, case in [
                    ({}, "single_frame_raw"),
                    ({"window": 5}, "single_frame_window"),
                ]
            ],
        ],
    )
    def test_invalid_inputs(self, data, kwargs, expected_exception, match):
        """Invalid inputs, windows, non-uniform time with a window, or too
        few time points raise appropriate errors.
        """
        with pytest.raises(expected_exception, match=match):
            kinematics.compute_angular_time_derivative(
                data, **{"order": 1, **kwargs}
            )


@pytest.mark.parametrize("window", [None, 3])
@pytest.mark.parametrize(
    "time_coords",
    [
        [0.0, 2.0, 1.0],
        [0.0, 1.0, 1.0],
    ],
)
def test_compute_angular_velocity_non_monotonic_time_raises(
    time_coords, window
):
    """Non-monotonic or duplicate time coordinates raise ValueError."""
    position = xr.DataArray(
        np.array([[[0.0, 0.0]], [[1.0, 0.0]], [[1.0, 1.0]]]),
        dims=["time", "individual", "space"],
        coords={
            "time": time_coords,
            "individual": ["a0"],
            "space": ["x", "y"],
        },
    )
    with pytest.raises(ValueError, match="strictly monotonically increasing"):
        kinematics.compute_angular_velocity(position, window=window)
