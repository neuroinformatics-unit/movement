import json
import re
from typing import Any

import cv2
import numpy as np
import pytest
import xarray as xr

from movement.transforms import (
    _rotation_matrix_2d_from_angle,
    apply_rigid_transform,
    compute_egocentric_transform,
    compute_homography_transform,
    poses_to_bboxes,
    scale,
    to_egocentric_2d,
)

SPATIAL_COORDS_2D = {"space": ["x", "y"]}
SPATIAL_COORDS_3D = {"space": ["x", "y", "z"]}


def nparray_0_to_23() -> np.ndarray:
    """Create a 2D nparray from 0 to 23."""
    return np.arange(0, 24).reshape(12, 2)


def data_array_with_dims_and_coords(
    data: np.ndarray,
    dims: list | tuple = ("time", "space"),
    coords: dict[str, list[str]] = SPATIAL_COORDS_2D,
    **attributes: Any,
) -> xr.DataArray:
    """Create a DataArray with given data, dimensions, coordinates, and
    attributes (e.g. space_unit or factor).
    """
    return xr.DataArray(
        data,
        dims=dims,
        coords=coords,
        attrs=attributes,
    )


def drop_attrs_log(attrs: dict) -> dict:
    """Drop the log string from attrs to faclitate testing.
    The log string will never exactly match, because datetimes differ.
    """
    attrs_copy = attrs.copy()
    if "log" in attrs:
        attrs_copy.pop("log", None)
    return attrs_copy


@pytest.fixture
def sample_data_2d() -> xr.DataArray:
    """Turn the nparray_0_to_23 into a DataArray."""
    return data_array_with_dims_and_coords(nparray_0_to_23())


@pytest.fixture
def sample_data_3d() -> xr.DataArray:
    """Turn the nparray_0_to_23 into a DataArray with 3D space."""
    return data_array_with_dims_and_coords(
        nparray_0_to_23().reshape(8, 3),
        coords=SPATIAL_COORDS_3D,
    )


@pytest.mark.parametrize(
    ["arguments", "expected_output"],
    [
        pytest.param(
            {"factor": 1, "space_unit": "elephants"},
            data_array_with_dims_and_coords(
                nparray_0_to_23(), space_unit="elephants"
            ),
            id="No scaling, add space_unit",
        ),
        pytest.param(
            {"factor": 2},
            data_array_with_dims_and_coords(nparray_0_to_23() * 2),
            id="Double, no space_unit",
        ),
        pytest.param(
            {"factor": 0.5},
            data_array_with_dims_and_coords(nparray_0_to_23() * 0.5),
            id="Halve, no space_unit",
        ),
        pytest.param(
            {"factor": 0.5, "space_unit": "elephants"},
            data_array_with_dims_and_coords(
                nparray_0_to_23() * 0.5, space_unit="elephants"
            ),
            id="Halve, add space_unit",
        ),
        pytest.param(
            {"factor": [0.5, 2]},
            data_array_with_dims_and_coords(
                nparray_0_to_23() * [0.5, 2],
            ),
            id="x / 2, y * 2",
        ),
        pytest.param(
            {"factor": np.array([0.5, 2]).reshape(1, 2)},
            data_array_with_dims_and_coords(
                nparray_0_to_23() * [0.5, 2],
            ),
            id="x / 2, y * 2, should squeeze to cast across space",
        ),
    ],
)
def test_scale(
    sample_data_2d: xr.DataArray,
    arguments: dict[str, Any],
    expected_output: xr.DataArray,
):
    """Test scaling with different factors and space_units."""
    scaled_data = scale(sample_data_2d, **arguments)
    xr.testing.assert_equal(scaled_data, expected_output)
    assert drop_attrs_log(scaled_data.attrs) == expected_output.attrs


@pytest.mark.parametrize(
    "dims, data_shape",
    [
        (["time", "space"], (3, 2)),
        (["space", "time"], (2, 3)),
        (["time", "individual", "keypoint", "space"], (3, 6, 4, 2)),
        (["time", "individual", "keypoint", "space"], (2, 2, 2, 2)),
    ],
    ids=[
        "time-space",
        "space-time",
        "time-individual-keypoint-space",
        "2x2x2x2",
    ],
)
def test_scale_space_dimension(dims: list[str], data_shape):
    """Test scaling with transposed data along the correct dimension.

    The scaling factor should be broadcasted along the space axis irrespective
    of the order of the dimensions in the input data.
    """
    factor = [0.5, 2]
    numerical_data = np.arange(np.prod(data_shape)).reshape(data_shape)
    data = xr.DataArray(numerical_data, dims=dims, coords=SPATIAL_COORDS_2D)
    scaled_data = scale(data, factor=factor)
    broadcast_list = [1 if dim != "space" else len(factor) for dim in dims]
    expected_output_data = data * np.array(factor).reshape(broadcast_list)

    assert scaled_data.shape == data.shape
    xr.testing.assert_equal(scaled_data, expected_output_data)


@pytest.mark.parametrize(
    ["arguments_1", "arguments_2", "expected_output"],
    [
        pytest.param(
            {"factor": 2, "space_unit": "elephants"},
            {"factor": 0.5, "space_unit": "crabs"},
            data_array_with_dims_and_coords(
                nparray_0_to_23(), space_unit="crabs"
            ),
            id="No net scaling, final crabs space_unit",
        ),
        pytest.param(
            {"factor": 2, "space_unit": "elephants"},
            {"factor": 0.5, "space_unit": None},
            data_array_with_dims_and_coords(nparray_0_to_23()),
            id="No net scaling, no final space_unit",
        ),
        pytest.param(
            {"factor": 2, "space_unit": None},
            {"factor": 0.5, "space_unit": "elephants"},
            data_array_with_dims_and_coords(
                nparray_0_to_23(), space_unit="elephants"
            ),
            id="No net scaling, final elephant space_unit",
        ),
    ],
)
def test_scale_twice(
    sample_data_2d: xr.DataArray,
    arguments_1: dict[str, Any],
    arguments_2: dict[str, Any],
    expected_output: xr.DataArray,
):
    """Test scaling when applied twice.
    The second scaling operation should update the space_unit attribute if
    provided, or remove it if None is passed explicitly or by default.
    """
    output_data_array = scale(
        scale(sample_data_2d, **arguments_1),
        **arguments_2,
    )
    xr.testing.assert_equal(output_data_array, expected_output)
    assert drop_attrs_log(output_data_array.attrs) == expected_output.attrs


@pytest.mark.parametrize(
    "invalid_factor, expected_error_message",
    [
        pytest.param(
            np.zeros((3, 3, 4)),
            "Factor must be an object that can be converted to a 1D numpy"
            " array, got 3D",
            id="3D factor",
        ),
        pytest.param(
            np.zeros(3),
            "Factor shape (3,) does not match the shape "
            "of the space dimension (2,)",
            id="space dimension mismatch",
        ),
    ],
)
def test_scale_value_error(
    sample_data_2d: xr.DataArray,
    invalid_factor: np.ndarray,
    expected_error_message: str,
):
    """Test invalid factors raise correct error type and message."""
    with pytest.raises(ValueError) as error:
        scale(sample_data_2d, factor=invalid_factor)
    assert str(error.value) == expected_error_message


@pytest.mark.parametrize(
    "factor", [2, [1, 2, 0.5]], ids=["uniform scaling", "multi-axis scaling"]
)
def test_scale_3d_space(factor, sample_data_3d: xr.DataArray):
    """Test scaling a DataArray with 3D space."""
    scaled_data = scale(sample_data_3d, factor=factor)
    expected_output = data_array_with_dims_and_coords(
        nparray_0_to_23().reshape(8, 3) * np.array(factor).reshape(1, -1),
        coords=SPATIAL_COORDS_3D,
    )
    xr.testing.assert_equal(scaled_data, expected_output)


@pytest.mark.parametrize(
    "factor",
    [2, [1, 2, 0.5]],
    ids=["uniform scaling", "multi-axis scaling"],
)
def test_scale_invalid_3d_space(factor):
    """Test scaling data with invalid 3D space coordinates."""
    invalid_coords = {"space": ["x", "flubble", "y"]}  # "z" is missing
    invalid_sample_data_3d = data_array_with_dims_and_coords(
        nparray_0_to_23().reshape(8, 3),
        coords=invalid_coords,
    )
    with pytest.raises(ValueError) as error:
        scale(invalid_sample_data_3d, factor=factor)
    assert str(error.value) == (
        "Input data must contain ['z'] in the 'space' coordinates.\n"
    )


def test_scale_log(sample_data_2d: xr.DataArray):
    """Test that the log attribute is correctly populated
    in the scaled data array.
    """

    def verify_log_entry(entry, expected_factor, expected_space_unit):
        """Verify each scale log entry."""
        assert entry["factor"] == expected_factor
        assert entry["space_unit"] == expected_space_unit
        assert entry["operation"] == "scale"
        assert "datetime" in entry

    # scale data twice
    scaled_data = scale(
        scale(sample_data_2d, factor=2, space_unit="elephants"),
        factor=[1, 2],
        space_unit="crabs",
    )

    # verify the log attribute
    assert "log" in scaled_data.attrs
    log_entries = json.loads(scaled_data.attrs["log"])
    assert len(log_entries) == 2
    verify_log_entry(log_entries[0], "2", "'elephants'")
    verify_log_entry(log_entries[1], "[1, 2]", "'crabs'")


@pytest.mark.parametrize(
    ["src_points", "dst_points"],
    [
        pytest.param(
            np.array([[1, 1], [5, 1], [5, 3], [1, 3]], dtype=np.float32),
            np.array([[1, 1], [5, 1], [5, 3], [1, 3]], dtype=np.float32),
            id="Identical rectangles",
        ),
        pytest.param(
            np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32),
            np.array(
                [
                    [3, -1],
                    [4.73205081, 0],
                    [3.98205081, 1.29903811],
                    [2.25000000, 0.299038106],
                ],
                dtype=np.float32,
            ),
            id="Rotated and scaled square",
        ),
        pytest.param(
            np.array(
                [[0, 0], [0.5, 0], [1, 0], [1.0, 0.5], [1, 1], [0, 1]],
                dtype=np.float32,
            ),
            np.array(
                [
                    [3, -1],
                    [3.8660254, -0.5],
                    [4.73205081, 0],
                    [4.35705081, 0.649519053],
                    [3.98205081, 1.29903811],
                    [2.25000000, 0.299038106],
                ],
                dtype=np.float32,
            ),
            id="Rotated and scaled square with collinear points",
        ),
        pytest.param(
            np.array(
                [
                    [0, 0],
                    [5.0e-01, 1.0e-05],
                    [0.5, 0],
                    [1, 0],
                    [1.0, 0.5],
                    [1, 1],
                    [0, 1],
                ],
                dtype=np.float32,
            ),
            np.array(
                [
                    [3, -1],
                    [3.86601790, -0.499987010],
                    [3.8660254, -0.5],
                    [4.73205081, 0],
                    [4.35705081, 0.649519053],
                    [3.98205081, 1.29903811],
                    [2.25000000, 0.299038106],
                ],
                dtype=np.float32,
            ),
            id="Rotated and scaled square with \
                  collinear and degenerate points",
        ),
    ],
)
def test_compute_homography_transform_happy_path(
    src_points: np.ndarray,
    dst_points: np.ndarray,
) -> None:
    expected_transform, _ = cv2.findHomography(
        src_points, dst_points, method=cv2.RANSAC
    )
    computed_transform = compute_homography_transform(src_points, dst_points)
    assert np.allclose(computed_transform, expected_transform, atol=1e-6)


@pytest.mark.parametrize(
    ["src_points", "dst_points", "error"],
    [
        pytest.param(
            np.array([[1, 1, 3], [5, 1, 4]], dtype=np.float32),
            np.array([[1, 1, 4], [5, 1, 5]], dtype=np.float32),
            ValueError("Points must be 2-dimensional."),
            id="Using 3-D points",
        ),
        pytest.param(
            np.array([[[1, 1], [4, 5]], [[5, 1], [4, 5]]], dtype=np.float32),
            np.array([[1, 1], [5, 1]], dtype=np.float32),
            ValueError("Points must be 2-dimensional arrays."),
            id="Using 3-D source array",
        ),
        pytest.param(
            np.array([[1, 1], [5, 1]], dtype=np.float32),
            np.array([[[1, 1], [4, 5]], [[5, 1], [4, 5]]], dtype=np.float32),
            ValueError("Points must be 2-dimensional arrays."),
            id="Using 3-D destination array",
        ),
        pytest.param(
            np.array([[1, 1], [5, 1], [5, 3]], dtype=np.float32),
            np.array([[1, 1], [5, 1]], dtype=np.float32),
            ValueError(
                "Source and destination points must have the same shape."
            ),
            id="Using more source points than destination points",
        ),
        pytest.param(
            np.array([[1, 1], [5, 1]], dtype=np.float32),
            np.array([[1, 1], [5, 1], [5, 3]], dtype=np.float32),
            ValueError(
                "Source and destination points must have the same shape."
            ),
            id="Using more destination points than source points",
        ),
        pytest.param(
            np.array([[1, 1, 3], [5, 1, 5]], dtype=np.float32),
            np.array([[1, 1], [5, 1]], dtype=np.float32),
            ValueError(
                "Source and destination points must have the same shape."
            ),
            id="Using different source points than destination points",
        ),
        pytest.param(
            np.array([[1, 1], [5, 1], [5, 3]], dtype=np.float32),
            np.array([[1, 1], [5, 1], [5, 3]], dtype=np.float32),
            ValueError(
                "Insufficient points to compute the homography transformation."
            ),
            id="Insufficient points",
        ),
        pytest.param(
            np.array(
                [[1, 1], [5, 1], [5, 3], [4.999999, 3]], dtype=np.float32
            ),
            np.array(
                [[1, 1], [5, 1], [5, 3], [4.999999, 3]], dtype=np.float32
            ),
            ValueError(
                "Insufficient points to compute the homography transformation."
            ),
            id="Insufficient points due to degeneracy",
        ),
        pytest.param(
            np.array([[1, 1], [5, 1], [5, 3], [5, 2]], dtype=np.float32),
            np.array([[1, 1], [5, 1], [5, 3], [5, 2]], dtype=np.float32),
            ValueError(
                "Insufficient points to compute the homography transformation."
            ),
            id="Insufficient points due to collinearity",
        ),
    ],
)
def test_compute_homography_transform_invalid_input(
    src_points: np.ndarray, dst_points: np.ndarray, error: ValueError
) -> None:
    with pytest.raises(type(error), match=re.escape(str(error))):
        compute_homography_transform(src_points, dst_points)


# ============= Tests for poses_to_bboxes =============


@pytest.mark.parametrize(
    "padding, expected_shape",
    [
        (0, (1.0, 1.0)),
        (5, (11.0, 11.0)),
        (10.5, (22.0, 22.0)),
        (100, (201.0, 201.0)),
    ],
)
def test_poses_to_bboxes(valid_poses_dataset, padding, expected_shape):
    """Test bounding box computation with various padding values.

    The valid_poses_dataset fixture provides 2 individuals with 3
    keypoints moving in uniform linear motion over 10 frames.
    At each frame t, the bbox shape (before padding) is (1, 1)
    for both individuals.
    """
    position = valid_poses_dataset.position
    pos_da, shape_da = poses_to_bboxes(position, padding=padding)

    # Check dimensions and coordinates
    assert pos_da.dims == ("time", "space", "individual")
    assert shape_da.dims == ("time", "space", "individual")
    assert list(pos_da.coords["space"].values) == ["x", "y"]
    assert list(pos_da.coords["individual"].values) == ["id_0", "id_1"]
    np.testing.assert_array_equal(
        pos_da.coords["time"].values, position.coords["time"].values
    )
    # keypoint dimension must be gone
    assert "keypoint" not in pos_da.dims
    assert "keypoint" not in shape_da.dims

    # At frame 0:
    #   id_0 keypoints: centroid (0,0), left (0,1), right (1,0)
    #     -> bbox centroid (0.5, 0.5), shape (1, 1) + padding
    #   id_1 keypoints: centroid (0,0), left (-1,0), right (0,1)
    #     -> bbox centroid (-0.5, 0.5), shape (1, 1) + padding
    assert np.allclose(pos_da.sel(time=0, individual="id_0"), [0.5, 0.5])
    assert np.allclose(shape_da.sel(time=0, individual="id_0"), expected_shape)
    assert np.allclose(pos_da.sel(time=0, individual="id_1"), [-0.5, 0.5])
    assert np.allclose(shape_da.sel(time=0, individual="id_1"), expected_shape)


@pytest.mark.parametrize(
    "valid_poses_dataset",
    ["single_keypoint_array"],
    indirect=True,
)
def test_poses_to_bboxes_single_keypoint(valid_poses_dataset):
    """Test conversion with single keypoint per individual.

    With a single keypoint, the bbox should have zero width/height.
    """
    position = valid_poses_dataset.position
    pos_da, shape_da = poses_to_bboxes(position)

    # Shape should be zero everywhere (single keypoint -> no span)
    assert np.allclose(shape_da.values, 0.0)

    # The bbox centroid should match the original "centroid" keypoint
    np.testing.assert_allclose(
        pos_da.values, position.sel(keypoint="centroid").values
    )


def test_poses_to_bboxes_with_nan(valid_poses_dataset):
    """Test conversion with NaN values in positions.

    NaN keypoints should be ignored in the bbox calculation.
    """
    position = valid_poses_dataset.position.copy(deep=True)

    # Set "left" keypoint of id_0 at frame 0 to NaN
    position.loc[{"time": 0, "individual": "id_0", "keypoint": "left"}] = (
        np.nan
    )
    # Set "right" keypoint of id_1 at frame 1 to NaN
    position.loc[{"time": 1, "individual": "id_1", "keypoint": "right"}] = (
        np.nan
    )

    pos_da, shape_da = poses_to_bboxes(position)

    # Frame 0, id_0: "left" is NaN,
    # remaining: centroid (x=0,y=0), right (x=1,y=0)
    # -> min (0,0), max (1,0) -> centroid (0.5, 0), shape (1, 0)
    assert np.allclose(pos_da.sel(time=0, individual="id_0"), [0.5, 0.0])
    assert np.allclose(shape_da.sel(time=0, individual="id_0"), [1.0, 0.0])

    # Frame 1, id_1: "right" is NaN,
    # remaining: centroid (x=1,y=-1), left (x=0,y=-1)
    # -> min (0,-1), max (1,-1) -> centroid (0.5, -1), shape (1, 0)
    assert np.allclose(pos_da.sel(time=1, individual="id_1"), [0.5, -1.0])
    assert np.allclose(shape_da.sel(time=1, individual="id_1"), [1.0, 0.0])


def test_poses_to_bboxes_all_nan_frame(valid_poses_dataset):
    """Test frame where all keypoints are NaN for an individual.

    The corresponding bbox position and shape should be NaN for
    that frame and individual.
    """
    position = valid_poses_dataset.position.copy(deep=True)

    # Set all keypoints to NaN for id_0 at frame 1
    position.sel(time=1, individual="id_0").values[:] = np.nan

    pos_da, shape_da = poses_to_bboxes(position)

    # Frame 1, id_0 should be all NaN
    assert np.all(np.isnan(pos_da.sel(time=1, individual="id_0").values))
    assert np.all(np.isnan(shape_da.sel(time=1, individual="id_0").values))

    # Frame 0, id_0 should be unaffected: centroid (0.5, 0.5), shape (1, 1)
    assert np.allclose(pos_da.sel(time=0, individual="id_0"), [0.5, 0.5])
    assert np.allclose(shape_da.sel(time=0, individual="id_0"), [1.0, 1.0])

    # Frame 0, id_1 should be unaffected: centroid (-0.5, 0.5), shape (1, 1)
    assert np.allclose(pos_da.sel(time=0, individual="id_1"), [-0.5, 0.5])
    assert np.allclose(shape_da.sel(time=0, individual="id_1"), [1.0, 1.0])

    # Frame 1, id_1 should be unaffected: centroid (0.5, -0.5), shape (1, 1)
    assert np.allclose(pos_da.sel(time=1, individual="id_1"), [0.5, -0.5])
    assert np.allclose(shape_da.sel(time=1, individual="id_1"), [1.0, 1.0])


def test_poses_to_bboxes_partial_nan_keypoints():
    """Test keypoints with some NaN spatial coordinates.

    Test for the case in which x valid but y is NaN for a
    keypoint - the keypoint should be ignored in the bbox
    calculation.
    """
    # Prepare input pose data
    data = np.array(
        [
            [
                [[1.0], [2.0], [3.0]],  # x coords frame 0
                [[1.0], [np.nan], [3.0]],  # y coords frame 0 - middle kpt NaN
            ],
            [
                [[1.0], [2.0], [3.0]],  # x coords frame 1
                [[1.0], [2.0], [3.0]],  # y coords frame 1 - all valid
            ],
        ]
    )
    position = xr.DataArray(
        data,
        dims=("time", "space", "keypoint", "individual"),
        coords={
            "time": np.arange(2),
            "space": ["x", "y"],
            "keypoint": ["kpt_0", "kpt_1", "kpt_2"],
            "individual": ["id_0"],
        },
    )

    # Compute bboxes arrays from pose data with partial NaN keypoints
    pos_da, shape_da = poses_to_bboxes(position)

    # Frame 0: middle keypoint should be ignored (y is NaN)
    # Valid keypoints (x,y): (1,1), (3,3)
    # -> centroid (2, 2), shape (2, 2)
    assert np.allclose(pos_da.sel(time=0, individual="id_0"), [2.0, 2.0])
    assert np.allclose(shape_da.sel(time=0, individual="id_0"), [2.0, 2.0])

    # Frame 1: all keypoints valid
    # Valid keypoints (x,y): (1,1), (2,2), (3,3)
    # -> centroid (2, 2), shape (2, 2)
    assert np.allclose(pos_da.sel(time=1, individual="id_0"), [2.0, 2.0])
    assert np.allclose(shape_da.sel(time=1, individual="id_0"), [2.0, 2.0])


def test_poses_to_bboxes_degenerate_bbox():
    """Test when all keypoints are co-located produces a zero-size bbox."""
    position = xr.DataArray(
        np.full((2, 2, 3, 1), 5.0),
        dims=("time", "space", "keypoint", "individual"),
        coords={
            "time": np.arange(2),
            "space": ["x", "y"],
            "keypoint": ["kpt_0", "kpt_1", "kpt_2"],
            "individual": ["id_0"],
        },
    )

    pos_da, shape_da = poses_to_bboxes(position)

    # Centroid should match the co-located keypoints, shape should be zero
    assert np.allclose(pos_da.sel(individual="id_0"), [5.0, 5.0])
    assert np.allclose(shape_da.sel(individual="id_0"), [0.0, 0.0])


@pytest.mark.parametrize(
    "position, expected_exception, expected_message",
    [
        (
            xr.DataArray(
                np.full((2, 3, 2, 1), 5.0),
                dims=("time", "space", "keypoint", "individual"),
                coords={
                    "time": np.arange(2),
                    "space": ["x", "y", "z"],
                    "keypoint": ["kpt_0", "kpt_1"],
                    "individual": ["id_0"],
                },
            ),
            ValueError,
            "Dimension 'space' must only contain \\['x', 'y'\\]",
        ),
        (
            xr.Dataset(
                {
                    "position": xr.DataArray(
                        np.ones((2, 2)), dims=("time", "space")
                    )
                }
            ),
            TypeError,
            "Expected an xarray DataArray",
        ),
        (
            xr.DataArray(
                np.zeros((2, 2)),
                dims=("foo", "bar"),
                coords={"foo": ["x", "y"]},
            ),
            ValueError,
            "Input data must contain",
        ),
    ],
)
def test_poses_to_bboxes_invalid_position(
    position, expected_exception, expected_message
):
    """Test that invalid position inputs raise the expected errors."""
    with pytest.raises(expected_exception, match=expected_message):
        poses_to_bboxes(position)


@pytest.mark.parametrize(
    "padding, expected_exception, expected_message",
    [
        (-5, ValueError, "padding must be non-negative"),
        ("10", TypeError, "padding must be a number"),
        ([10], TypeError, "padding must be a number"),
        (None, TypeError, "padding must be a number"),
    ],
)
def test_poses_to_bboxes_invalid_padding(
    valid_poses_dataset, padding, expected_exception, expected_message
):
    """Test that invalid padding values raise the expected errors."""
    with pytest.raises(expected_exception, match=expected_message):
        poses_to_bboxes(valid_poses_dataset.position, padding=padding)


@pytest.mark.parametrize(
    "angle, expected_rotation_matrix",
    [
        (0, [[1, 0], [0, 1]]),
        (-np.pi / 2, [[0, 1], [-1, 0]]),
        (np.pi / 4, [[0.70710678, -0.70710678], [0.70710678, 0.70710678]]),
        (np.pi / 3, [[0.5, -0.8660254], [0.8660254, 0.5]]),
    ],
)
def test_ego_centric_angles_to_rotation_matrix(
    angle, expected_rotation_matrix
):
    """Test that the rotation matrices are computed correctly."""
    angles_da = xr.DataArray([angle], dims="angles")

    rot_mats = _rotation_matrix_2d_from_angle(angles_da, ["x", "y"])

    xr.testing.assert_allclose(
        rot_mats.isel(angles=0),
        xr.DataArray(
            expected_rotation_matrix,
            dims=("space_rot", "space"),
            coords={"space_rot": ["x", "y"], "space": ["x", "y"]},
        ),
    )


def _pad_to_3d(position: xr.DataArray) -> xr.DataArray:
    """Add a z coordinate of zeros to a 2D position array."""
    pad_zeros = (
        xr.zeros_like(position.sel(space="y"))
        .expand_dims("space")
        .assign_coords(space=["z"])
    )
    return xr.concat([position, pad_zeros], dim="space")


def _to_ego(position, **kwargs) -> xr.DataArray:
    """Compute the egocentric transform and apply it to ``position``."""
    origin, rotation = compute_egocentric_transform(position, **kwargs)
    return apply_rigid_transform(
        position, translation=origin, rotation=rotation
    )


# ============= Tests for ego-centric alignment =============


@pytest.mark.parametrize("origin", ["centroid", "left", None])
def test_to_egocentric_2d_centering(valid_poses_dataset, origin):
    """Test that the origin keypoint (or centroid) ends up at zero."""
    aligned = to_egocentric_2d(
        valid_poses_dataset.position, origin=origin, front="right"
    )

    if origin is None:
        expected_zero = aligned.mean(dim="keypoint")
    else:
        expected_zero = aligned.sel(keypoint=origin)

    xr.testing.assert_allclose(expected_zero, xr.zeros_like(expected_zero))


@pytest.mark.parametrize(
    "front, axis, expected_front, expected_opposite",
    [
        ("left", "+x", (1, 0), (0, -1)),
        ("left", "-y", (0, -1), (-1, 0)),
        ("right", "+y", (0, 1), (-1, 0)),
        ("right", "-x", (-1, 0), (0, -1)),
        ("right", "+x", (1, 0), (0, 1)),
    ],
)
def test_egocentric_transform_2d_alignment(
    valid_poses_dataset, front, axis, expected_front, expected_opposite
):
    """Test that a single axis point is rotated onto the requested axis.

    In ``valid_poses_dataset``, "left" and "right" are unit vectors away
    from "centroid", with "left" rotated 90 degrees counter-clockwise from
    "right". Aligning one of them therefore fixes the other one too.
    """
    position = valid_poses_dataset.position
    opposite = "right" if front == "left" else "left"

    aligned = to_egocentric_2d(
        position, origin="centroid", front=front, axis=axis
    )

    for keypoint, expected in [
        (front, expected_front),
        (opposite, expected_opposite),
    ]:
        kpt = aligned.sel(keypoint=keypoint).transpose(..., "space")
        np.testing.assert_allclose(
            kpt.values, np.broadcast_to(expected, kpt.shape), atol=1e-10
        )


def test_to_egocentric_2d_matches_compute_and_apply(valid_poses_dataset):
    """Test that the 2D shortcut equals compute + apply with ``+x``."""
    position = valid_poses_dataset.position
    expected = _to_ego(position, origin="left", axis_points={"+x": "right"})
    result = to_egocentric_2d(position, origin="left", front="right")
    xr.testing.assert_allclose(result, expected)


def test_to_egocentric_2d_log(valid_poses_dataset):
    """Test that ``to_egocentric_2d`` is logged in the attributes."""
    result = to_egocentric_2d(
        valid_poses_dataset.position, origin="centroid", front="right"
    )
    log_entry = json.loads(result.attrs["log"])[-1]
    assert log_entry["operation"] == "to_egocentric_2d"
    assert log_entry["origin"] == "'centroid'"
    assert log_entry["front"] == "'right'"


def test_egocentric_transform_2d_two_axes(valid_poses_dataset):
    """Test a consistent pair of axis points (exact fit)."""
    aligned = _to_ego(
        valid_poses_dataset.position,
        origin="centroid",
        axis_points={"+x": "right", "+y": "left"},
    )
    for keypoint, expected in [("right", (1, 0)), ("left", (0, 1))]:
        kpt = aligned.sel(keypoint=keypoint).transpose(..., "space")
        np.testing.assert_allclose(
            kpt.values, np.broadcast_to(expected, kpt.shape), atol=1e-10
        )


def test_egocentric_transform_axis_weights(valid_poses_dataset):
    """Test that a tiny weight all but removes an axis point from the fit.

    ``{"+x": "right", "-y": "left"}`` is a mirrored configuration that no
    rotation can satisfy. With a tiny weight on ``-y``, only "right"
    effectively counts.
    """
    position = valid_poses_dataset.position
    weighted = _to_ego(
        position,
        origin="centroid",
        axis_points={"+x": "right", "-y": "left"},
        axis_weights={"-y": 1e-12},
    )
    expected = _to_ego(
        position, origin="centroid", axis_points={"+x": "right"}
    )
    xr.testing.assert_allclose(weighted, expected)


@pytest.mark.parametrize("n_space", [2, 3])
@pytest.mark.parametrize(
    "axis_points",
    [
        {"+x": "right"},
        {"+x": "right", "+y": "left"},
        {"+x": "right", "-y": "left"},  # mirrored: no exact rotation exists
    ],
)
def test_egocentric_rotation_is_proper(
    valid_poses_dataset, n_space, axis_points
):
    """Test that rotations are orthogonal with determinant +1."""
    position = valid_poses_dataset.position
    if n_space == 3:
        position = _pad_to_3d(position)

    _, rotation = compute_egocentric_transform(
        position, origin="centroid", axis_points=axis_points
    )
    assert rotation.dims[-2:] == ("space_rot", "space")

    mats = rotation.values.reshape(-1, n_space, n_space)
    identity = np.broadcast_to(np.eye(n_space), mats.shape)
    np.testing.assert_allclose(
        mats @ mats.transpose(0, 2, 1), identity, atol=1e-9
    )
    np.testing.assert_allclose(np.linalg.det(mats), 1.0)


@pytest.mark.parametrize(
    "origin, axis_points",
    [
        ("centroid", {"+x": "left"}),
        ("centroid", {"-y": "right"}),
        ("left", {"+y": "centroid"}),
        ("right", {"-x": "left"}),
        (None, {"+x": "right", "+y": "left"}),
    ],
)
def test_egocentric_transform_2d_inverse(
    valid_poses_dataset, origin, axis_points
):
    """Test that the inverse transform recovers the original positions."""
    position = valid_poses_dataset.position
    ego_origin, rotation = compute_egocentric_transform(
        position, origin=origin, axis_points=axis_points
    )
    aligned = apply_rigid_transform(
        position, translation=ego_origin, rotation=rotation
    )
    restored = apply_rigid_transform(
        aligned, translation=ego_origin, rotation=rotation, inverse=True
    )
    xr.testing.assert_allclose(restored, position)


@pytest.mark.parametrize("origin", ["centroid", None])
def test_egocentric_transform_3d_centering(valid_poses_dataset, origin):
    """Test that the origin keypoint (or centroid) ends up at zero in 3D."""
    aligned = _to_ego(
        _pad_to_3d(valid_poses_dataset.position),
        origin=origin,
        axis_points={"+x": "right", "+y": "left"},
    )

    if origin is None:
        expected_zero = aligned.mean(dim="keypoint")
    else:
        expected_zero = aligned.sel(keypoint=origin)

    xr.testing.assert_allclose(expected_zero, xr.zeros_like(expected_zero))


@pytest.mark.parametrize(
    "axis_points, expected",
    [
        (
            {"+x": "right", "+y": "left"},
            {"right": (1, 0, 0), "left": (0, 1, 0)},
        ),
        (
            {"+x": "right", "+z": "left"},
            {"right": (1, 0, 0), "left": (0, 0, 1)},
        ),
        (
            {"-z": "right", "+y": "left"},
            {"right": (0, 0, -1), "left": (0, 1, 0)},
        ),
    ],
)
def test_egocentric_transform_3d_alignment(
    valid_poses_dataset, axis_points, expected
):
    """Test that two perpendicular axis points are aligned exactly in 3D."""
    aligned = _to_ego(
        _pad_to_3d(valid_poses_dataset.position),
        origin="centroid",
        axis_points=axis_points,
    )
    for keypoint, vec in expected.items():
        kpt = aligned.sel(keypoint=keypoint).transpose(..., "space")
        np.testing.assert_allclose(
            kpt.values, np.broadcast_to(vec, kpt.shape), atol=1e-10
        )


def test_egocentric_transform_3d_inverse(valid_poses_dataset):
    """Test that the inverse transform recovers the original 3D positions."""
    position_3d = _pad_to_3d(valid_poses_dataset.position)
    origin, rotation = compute_egocentric_transform(
        position_3d,
        origin="centroid",
        axis_points={"+x": "right", "+y": "left"},
    )
    aligned = apply_rigid_transform(
        position_3d, translation=origin, rotation=rotation
    )
    restored = apply_rigid_transform(
        aligned, translation=origin, rotation=rotation, inverse=True
    )
    xr.testing.assert_allclose(restored, position_3d)


@pytest.mark.parametrize(
    "n_space, kwargs, expected_message",
    [
        (2, {"axis_points": {}}, "At least one axis_point"),
        (2, {"axis_points": {"+z": "left"}}, "only allowed in 3D"),
        (2, {"axis_points": {"+x": "nose"}}, "nose"),
        (
            2,
            {"origin": "left", "axis_points": {"+x": "left"}},
            "cannot also be an axis point",
        ),
        (
            3,
            {"axis_points": {"+x": "left"}, "axis_weights": {"+y": 1.0}},
            "axis_weights contains axes not in axis_points",
        ),
        *[
            (
                2,
                {
                    "axis_points": {"+x": "left", "+y": "right"},
                    "axis_weights": {"+y": weight},
                },
                "axis_weights must be positive and finite",
            )
            for weight in [0.0, -1.0, np.nan, np.inf]
        ],
    ],
)
def test_compute_egocentric_transform_invalid_input(
    valid_poses_dataset, n_space, kwargs, expected_message
):
    """Test that invalid arguments raise a ValueError."""
    position = valid_poses_dataset.position
    if n_space == 3:
        position = _pad_to_3d(position)
    with pytest.raises(ValueError, match=expected_message):
        compute_egocentric_transform(position, **kwargs)


def test_egocentric_2d_3d_confusion(valid_poses_dataset):
    """Test that 2D-only functions reject 3D data and vice versa."""
    position_2d = valid_poses_dataset.position
    position_3d = _pad_to_3d(position_2d)

    with pytest.raises(ValueError):
        to_egocentric_2d(position_3d, front="left")

    with pytest.raises(ValueError, match="only allowed in 3D"):
        compute_egocentric_transform(
            position_2d, axis_points={"+x": "left", "+z": "right"}
        )

    with pytest.raises(ValueError, match="Expected 2 or 3 spatial"):
        compute_egocentric_transform(
            position_2d.sel(space=["x"]), axis_points={"+x": "left"}
        )


def test_egocentric_transform_with_nan(valid_poses_dataset_with_nan):
    """Test that NaNs in the axis/origin keypoints give NaN frames only.

    In ``valid_poses_dataset_with_nan``, "right" of id_0 is NaN in every
    frame and "centroid" of id_0 is NaN in frames 3, 7 and 8. id_1 has no
    missing values.
    """
    position = valid_poses_dataset_with_nan.position

    # id_0 has no valid "right", so its rotation is NaN everywhere
    _, rotation = compute_egocentric_transform(
        position, origin="centroid", axis_points={"+x": "right"}
    )
    assert rotation.sel(individual="id_0").isnull().all()
    assert rotation.sel(individual="id_1").notnull().all()

    # Missing origin frames are NaN, the rest are finite
    _, rotation = compute_egocentric_transform(
        position, origin="centroid", axis_points={"+y": "left"}
    )
    rot_id0 = rotation.sel(individual="id_0")
    nan_frames = [0, 3, 7, 8]  # left is NaN at 0, centroid at 3, 7, 8
    assert rot_id0.sel(time=nan_frames).isnull().all()
    assert rot_id0.drop_sel(time=nan_frames).notnull().all()


# Frames of id_0 in ``valid_poses_dataset_with_nan`` where "left" (t=0) or
# "centroid" (t=3, 7, 8) is NaN. "right" of id_0 is NaN in every frame.
CENTROID_NAN_FRAMES_ID0 = [0, 3, 7, 8]


@pytest.mark.parametrize("n_space", [2, 3])
def test_egocentric_transform_with_nan_output(
    valid_poses_dataset_with_nan, n_space
):
    """Test which entries of the transformed positions are NaN.

    Frames with an invalid transform are NaN for every keypoint. In all
    other frames, only keypoints that were NaN in the input stay NaN.
    """
    position = valid_poses_dataset_with_nan.position
    if n_space == 3:
        position = _pad_to_3d(position)

    aligned = _to_ego(position, origin="centroid", axis_points={"+y": "left"})
    aligned_id0 = aligned.sel(individual="id_0")

    # Invalid transform: everything NaN
    assert aligned_id0.sel(time=CENTROID_NAN_FRAMES_ID0).isnull().all()

    # Valid transform: NaN only where the input was NaN
    valid_id0 = aligned_id0.drop_sel(time=CENTROID_NAN_FRAMES_ID0)
    assert valid_id0.sel(keypoint=["centroid", "left"]).notnull().all()
    assert valid_id0.sel(keypoint="right").isnull().all()

    # The other individual is unaffected
    assert aligned.sel(individual="id_1").notnull().all()


def test_to_egocentric_2d_with_nan(valid_poses_dataset_with_nan):
    """Test that ``to_egocentric_2d`` propagates NaNs per frame."""
    position = valid_poses_dataset_with_nan.position
    aligned = to_egocentric_2d(position, origin="centroid", front="left")

    nan_frames = aligned.isnull().all(dim=["space", "keypoint"])
    expected = xr.zeros_like(nan_frames, dtype=bool)
    expected.loc[{"individual": "id_0", "time": CENTROID_NAN_FRAMES_ID0}] = (
        True
    )
    xr.testing.assert_equal(nan_frames, expected)


def test_egocentric_transform_with_nan_centroid_origin(
    valid_poses_dataset_with_nan,
):
    """Test the centroid origin (origin=None) with missing keypoints."""
    position = valid_poses_dataset_with_nan.position
    origin, rotation = compute_egocentric_transform(
        position, origin=None, axis_points={"+x": "left"}
    )

    assert origin.notnull().all()

    rot_id0 = rotation.sel(individual="id_0")
    assert rot_id0.sel(time=CENTROID_NAN_FRAMES_ID0).isnull().all()
    assert rot_id0.drop_sel(time=CENTROID_NAN_FRAMES_ID0).notnull().all()
    assert rotation.sel(individual="id_1").notnull().all()


def test_apply_rigid_transform_partial_nan_in_data(valid_poses_dataset):
    """Test that a NaN in one coordinate only affects that keypoint.

    Rotating mixes x and y, so a NaN in x makes both rotated coordinates
    NaN, but other keypoints in the same frame stay finite.
    """
    position_with_a_nan = valid_poses_dataset.position.copy()
    nan_point = {"individual": "id_1", "keypoint": "right", "time": 5}
    position_with_a_nan.loc[nan_point] = np.nan

    # Transform from the clean data, applied to the data with the NaN
    origin, rotation = compute_egocentric_transform(
        valid_poses_dataset.position,
        origin="centroid",
        axis_points={"+x": "left"},
    )
    aligned = apply_rigid_transform(
        position_with_a_nan, translation=origin, rotation=rotation
    )

    assert aligned.sel(nan_point).isnull().all()
    assert aligned.isnull().sum() == aligned.sizes["space"]


@pytest.mark.parametrize("n_space", [2, 3])
def test_egocentric_transform_inverse_with_nan(
    valid_poses_dataset_with_nan, n_space
):
    """Test the round trip with NaNs.

    Points are restored exactly where both the transform and the point
    itself are complete. Otherwise the whole point comes back as NaN,
    because rotating mixes all spatial components. (In 3D, ``_pad_to_3d``
    gives the all-NaN "right" keypoint a z of 0, so it is partly NaN.)
    """
    position = valid_poses_dataset_with_nan.position
    if n_space == 3:
        position = _pad_to_3d(position)

    origin, rotation = compute_egocentric_transform(
        position, origin="centroid", axis_points={"+y": "left"}
    )
    aligned = apply_rigid_transform(
        position, translation=origin, rotation=rotation
    )
    restored = apply_rigid_transform(
        aligned, translation=origin, rotation=rotation, inverse=True
    )

    valid_transform = rotation.notnull().all(dim=["space_rot", "space"])
    valid_point = position.notnull().all(dim="space")
    xr.testing.assert_allclose(
        restored, position.where(valid_transform & valid_point)
    )


def test_apply_rigid_transform_reindexes_to_data(valid_poses_dataset):
    """Test that frames without a transform become NaN, not dropped."""
    position = valid_poses_dataset.position
    origin, rotation = compute_egocentric_transform(
        position, origin="centroid", axis_points={"+x": "right"}
    )
    subset = {"time": slice(0, 4)}
    aligned = apply_rigid_transform(
        position, translation=origin.sel(subset), rotation=rotation.sel(subset)
    )

    assert aligned.sizes == position.sizes
    assert aligned.sel(time=slice(0, 4)).notnull().all()
    assert aligned.sel(time=slice(5, None)).isnull().all()


def test_apply_rigid_transform_space_mismatch(valid_poses_dataset):
    """Test that a transform with other space coords than data fails."""
    position_2d = valid_poses_dataset.position
    position_3d = _pad_to_3d(position_2d)
    origin_2d, rotation_2d = compute_egocentric_transform(
        position_2d, origin="centroid", axis_points={"+x": "right"}
    )
    origin_3d, rotation_3d = compute_egocentric_transform(
        position_3d, origin="centroid", axis_points={"+x": "right"}
    )

    # 2D transform on 3D data, and vice versa
    with pytest.raises(ValueError):
        apply_rigid_transform(
            position_3d, translation=origin_2d, rotation=None
        )
    with pytest.raises(ValueError):
        apply_rigid_transform(
            position_3d, translation=None, rotation=rotation_2d
        )
    with pytest.raises(ValueError):
        apply_rigid_transform(
            position_2d, translation=None, rotation=rotation_3d
        )

    # Missing spatial dimension
    with pytest.raises(ValueError):
        apply_rigid_transform(
            position_2d,
            translation=None,
            rotation=rotation_2d.isel(space_rot=0, drop=True),
        )

    # Same labels in a different order are fine (reindexed by label)
    rot_reordered = rotation_3d.sel(space=["z", "x", "y"])
    xr.testing.assert_allclose(
        apply_rigid_transform(
            position_3d, translation=origin_3d, rotation=rot_reordered
        ),
        apply_rigid_transform(
            position_3d, translation=origin_3d, rotation=rotation_3d
        ),
    )


def test_apply_rigid_transform_rotate_or_translate_only(valid_poses_dataset):
    """Test rotation-only and translation-only modes."""
    position = valid_poses_dataset.position
    origin, rotation = compute_egocentric_transform(
        position, origin="centroid", axis_points={"+x": "right"}
    )

    # Rotation only (e.g. for velocities) preserves vector norms
    velocity = position.differentiate("time")
    rotated = apply_rigid_transform(
        velocity, translation=None, rotation=rotation
    )
    xr.testing.assert_allclose(
        np.hypot(rotated.sel(space="x"), rotated.sel(space="y")),
        np.hypot(velocity.sel(space="x"), velocity.sel(space="y")),
    )

    # Translation only is a plain subtraction
    translated = apply_rigid_transform(
        position, translation=origin, rotation=None
    )
    xr.testing.assert_allclose(translated, position - origin)

    with pytest.raises(ValueError, match="At least one"):
        apply_rigid_transform(position, translation=None, rotation=None)
