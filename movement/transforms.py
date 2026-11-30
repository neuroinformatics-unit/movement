"""Compute and apply spatial transforms."""

import itertools
from collections.abc import Hashable, Mapping
from typing import Literal, cast

import cv2
import numpy as np
import xarray as xr
from numpy.typing import ArrayLike

from movement.utils.logging import log_to_attrs
from movement.utils.vector import convert_to_unit
from movement.validators.arrays import validate_dims_coords

Axis = Literal["+x", "-x", "+y", "-y", "+z", "-z"]
Axis2D = Literal["+x", "-x", "+y", "-y"]
_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


@log_to_attrs
def scale(
    data: xr.DataArray,
    factor: ArrayLike | float,
    space_unit: str | None = None,
) -> xr.DataArray:
    """Scale data by a given factor with an optional unit.

    Parameters
    ----------
    data
        The input data to be scaled.
    factor
        The scaling factor to apply to the data. If factor is a scalar (a
        single float), the data array is uniformly scaled by the same factor.
        If factor is an object that can be converted to a 1D numpy array (e.g.
        a list of floats), the length of the resulting array must match the
        length of data array's space dimension along which it will be
        broadcasted.
    space_unit
        The unit of the scaled data stored as a property in
        ``xarray.DataArray.attrs['space_unit']``. In case of the default
        (``None``) the ``space_unit`` attribute is dropped.

    Returns
    -------
    xarray.DataArray
        The scaled data array.

    Notes
    -----
    This function makes two changes to the resulting data array's attributes
    (:attr:`xarray.DataArray.attrs`) each time it is called:

    - It sets the ``space_unit`` attribute to the value of the parameter
      with the same name, or removes it if ``space_unit=None``.
    - It adds a new entry to the ``log`` attribute of the data array, which
      contains a record of the operations performed, including the
      parameters used, as well as the datetime of the function call.

    Examples
    --------
    Let's imagine a camera viewing a 2D plane from the top, with an
    estimated resolution of 10 pixels per cm. We can scale down
    position data by a factor of 1/10 to express it in cm units.

    >>> from movement.transforms import scale
    >>> ds["position"] = scale(ds["position"], factor=1 / 10, space_unit="cm")
    >>> print(ds["position"].space_unit)
    cm
    >>> print(ds["position"].log)
    [
        {
            "operation": "scale",
            "datetime": "2025-06-05 15:08:16.919947",
            "factor": "0.1",
            "space_unit": "'cm'"
        }
    ]

    Note that the attributes of the scaled data array now contain the assigned
    ``space_unit`` as well as a ``log`` entry with the arguments passed to
    the function.

    We can also scale the two spatial dimensions by different factors.

    >>> ds["position"] = scale(ds["position"], factor=[10, 20])

    The second scale operation restored the x axis to its original scale,
    and scaled up the y axis to twice its original size.
    The log will now contain two entries, but the ``space_unit`` attribute
    has been removed, as it was not provided in the second function call.

    >>> "space_unit" in ds["position"].attrs
    False

    """
    if len(data.coords["space"]) == 2:
        validate_dims_coords(data, {"space": ["x", "y"]})
    else:
        validate_dims_coords(data, {"space": ["x", "y", "z"]})

    if not np.isscalar(factor):
        factor = np.array(factor).squeeze()
        if factor.ndim != 1:
            raise ValueError(
                "Factor must be an object that can be converted to a 1D numpy"
                f" array, got {factor.ndim}D"
            )
        elif factor.shape != data.space.values.shape:
            raise ValueError(
                f"Factor shape {factor.shape} does not match the shape "
                f"of the space dimension {data.space.values.shape}"
            )
        else:
            factor_dims = [1] * data.ndim  # 1s array matching data dimensions
            factor_dims[data.get_axis_num("space")] = factor.shape[0]
            factor = factor.reshape(factor_dims)
    scaled_data = data * factor

    if space_unit is not None:
        scaled_data.attrs["space_unit"] = space_unit
    elif space_unit is None:
        scaled_data.attrs.pop("space_unit", None)
    return scaled_data


def poses_to_bboxes(
    position: xr.DataArray,
    padding: float = 0.0,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Compute bounding box centroid and shape from a poses position array.

    This function computes bounding boxes from pose estimation keypoints by
    finding the minimum and maximum coordinates across all keypoints for each
    individual at each time point. The resulting bounding box is represented
    by its centroid (center point) and shape (width and height).

    Parameters
    ----------
    position : xarray.DataArray
        A 2D poses position array with dimensions
        ``(time, space, keypoint, individual)``, where the ``space``
        coordinate contains exactly ``["x", "y"]``.
    padding : float, optional
        Number of pixels to add as padding around the bounding box in all
        directions. The padding increases both width and height by
        ``2 * padding``. Default is 0.0 (no padding).

    Returns
    -------
    tuple[xarray.DataArray, xarray.DataArray]
        A tuple ``(position, shape)`` where:

        - ``position``: bounding box centroids with dimensions
          ``(time, space, individual)``.
        - ``shape``: bounding box width and height with dimensions
          ``(time, space, individual)``.

    Raises
    ------
    TypeError
        If ``position`` is not an :class:`xarray.DataArray` or if
        ``padding`` is not numeric.
    ValueError
        If the position array is missing required dimensions or coordinates,
        is not 2D, or ``padding`` is negative.

    See Also
    --------
    movement.transforms.scale : Scale spatial coordinates

    Notes
    -----
    - Keypoints with NaN in any spatial coordinate are excluded from bounding
      box calculation. If all keypoints for an individual at a given time are
      NaN, the resulting centroid and shape are NaN.
    - The centroid is calculated as the midpoint of the bounding box:
      ``(min + max) / 2`` for each spatial dimension.
    - The shape is calculated as the span of coordinates plus padding:
      ``width = max_x - min_x + 2*padding`` and
      ``height = max_y - min_y + 2*padding``.
    - When there is only one valid keypoint, the bounding box will have
      zero width and/or height (before padding is applied).

    Examples
    --------
    Compute bounding boxes from a poses dataset with zero padding:

    >>> from movement.transforms import poses_to_bboxes
    >>> bbox_position, bbox_shape = poses_to_bboxes(poses_ds["position"])

    Compute bounding boxes from a poses dataset with 10 pixels of padding:

    >>> bbox_position, bbox_shape = poses_to_bboxes(
    ...     poses_ds["position"], padding=10
    ... )

    """
    if not isinstance(position, xr.DataArray):
        raise TypeError(
            f"Expected an xarray DataArray, but got {type(position)}."
        )
    validate_dims_coords(
        position,
        {"time": [], "space": ["x", "y"], "keypoint": [], "individual": []},
        exact_coords=True,
    )
    if not isinstance(padding, int | float):
        raise TypeError(
            f"padding must be a number, got {type(padding).__name__}"
        )
    if padding < 0:
        raise ValueError(f"padding must be non-negative, got {padding}")

    # A keypoint is valid only if all spatial coordinates are present.
    valid_mask = ~position.isnull().any(dim="space")
    masked = position.where(valid_mask)

    pos_min = masked.min(dim="keypoint", skipna=True)
    pos_max = masked.max(dim="keypoint", skipna=True)

    centroid = (pos_min + pos_max) / 2
    shape = pos_max - pos_min + 2 * padding

    return centroid, shape


def compute_homography_transform(
    src_points: np.ndarray, dst_points: np.ndarray
) -> np.ndarray:
    """Compute a homography transformation matrix.

    Parameters
    ----------
    src_points
        An array of shape (N, 2) representing N source points
        in 2-dimensional space. N >= 4.
    dst_points
        An array of shape (N, 2) representing N destination points
        in 2-dimensional space. N >= 4.

    Returns
    -------
    numpy.ndarray
        A (3, 3) transformation matrix that aligns the
        source points to the destination points.

    Raises
    ------
    ValueError
        If the number of source points does not match
            the number of destination points,
        or if there are insufficient points to
            compute the transformation,
        or if the points are not 2-dimensional,
        or if the points are degenerate or collinear,
            making it impossible to compute a valid homography.

    Notes
    -----
    This function estimates a 3x3 homography matrix using corresponding 2D
    point pairs from two images or planes. A homography describes a
    projective transformation suitable for **planar scenes** where
    perspective effects are present - e.g., when the camera is tilted,
    moved closer, or rotated relative to the plane.

    The transformation preserves straight lines but not
    necessarily parallelism or distances, making it ideal for:

    - Image rectification
    - Perspective warping
    - Planar object tracking

    Important considerations:

    - At least **4 non-collinear, non-degenerate points** are
      required to compute a valid homography transformation.
    - The function internally filters invalid point pairs.
    - The computed homography is most accurate for
      **planar scenes with perspective distortion**,
      where the transformation can be modeled
      as a projective mapping.

    Examples
    --------
    >>> src = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    >>> dst = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], dtype=np.float32)
    >>> H = compute_homography_transform(src, dst)
    >>> print(H.shape)
    (3, 3)

    """
    src_points = np.asarray(src_points, dtype=np.float32)
    dst_points = np.asarray(dst_points, dtype=np.float32)

    _validate_points_shape(src_points, dst_points)

    src_points, dst_points = _filter_invalid_points(src_points, dst_points)
    num_points = src_points.shape[0]

    if num_points < 4:
        raise ValueError(
            "Insufficient points to compute the homography transformation."
        )

    transform_matrix, _ = cv2.findHomography(
        src_points, dst_points, method=cv2.RANSAC
    )

    return transform_matrix


def _validate_points_shape(src_points: np.ndarray, dst_points: np.ndarray):
    """Validate that source and destination point arrays.

    The arrays should have matching 2D shapes.
    """
    if len(src_points.shape) != 2 or len(dst_points.shape) != 2:
        raise ValueError("Points must be 2-dimensional arrays.")

    if src_points.shape != dst_points.shape:
        raise ValueError(
            "Source and destination points must have the same shape."
        )

    dim = src_points.shape[1]
    if dim != 2:
        raise ValueError("Points must be 2-dimensional.")


def _filter_invalid_points(src_pts: np.ndarray, dst_pts: np.ndarray):
    """Remove invalid points.

    Invalid points are duplicate, degenerate, or
    collinear point pairs from the input sets.
    """
    keep_idx: list[int] = []
    obtained_min_non_collinear_set = False
    eps = 1e-6

    for i in range(len(src_pts)):
        # skip duplicates
        if any(
            np.linalg.norm(src_pts[i] - src_pts[j]) < eps for j in keep_idx
        ):
            continue

        subset = np.vstack([src_pts[j] for j in keep_idx] + [src_pts[i]])

        if subset.shape[0] < 3:
            keep_idx.append(i)
            continue
        elif subset.shape[0] == 3 and _is_collinear_set(subset, eps):
            continue

        # If we have at least 3 old points, check that
        # new point is not collinear with any other two
        if not obtained_min_non_collinear_set and subset.shape[0] > 3:
            all_noncollinear_triples = all(
                not _is_collinear_three(
                    src_pts[a], src_pts[b], src_pts[i], eps
                )
                for a, b in itertools.combinations(keep_idx, 2)
            )
            if all_noncollinear_triples:
                obtained_min_non_collinear_set = True
            else:
                continue
        keep_idx.append(i)

    return src_pts[keep_idx], dst_pts[keep_idx]


def _is_collinear_three(a, b, c, eps):
    """Check if three 2D points are collinear via the cross-product method."""
    return (
        abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        <= eps
    )


def _is_collinear_set(points: np.ndarray, eps):
    """Check if a set of 2D points is collinear.

    Uses singular value decomposition (SVD) to determine
    whether all points lie on a single straight line.
    """
    pts = np.array(points)
    pts -= pts.mean(axis=0)
    _, s, _ = np.linalg.svd(pts)
    rank = np.sum(s > eps)
    return rank < 2


def _rotation_matrix_2d_from_angle(
    angle: xr.DataArray, space_coord
) -> xr.DataArray:
    """Build 2D rotation matrices with dims (..., space_rot, space).

    `space_rot` indexes rows, `space` indexes columns
    """
    c = cast("xr.DataArray", np.cos(angle))
    s = cast("xr.DataArray", np.sin(angle))

    row_x = xr.concat([c, -s], dim="space").assign_coords(space=space_coord)
    row_y = xr.concat([s, c], dim="space").assign_coords(space=space_coord)

    return xr.concat([row_x, row_y], dim="space_rot").assign_coords(
        space_rot=space_coord
    )


def _axis_to_vector(axis: Axis, n_space) -> np.ndarray:
    """Convert e.g. '-y' to [0, -1] (2D) or [0, -1, 0] (3D)."""
    if axis[1] not in _AXIS_INDEX:
        raise ValueError("Unknown axis in '{axis}'")

    idx = _AXIS_INDEX[axis[1]]
    if idx >= n_space:
        raise ValueError(f"Axis '{axis}' is not valid for {n_space}D data.")
    vec = np.zeros(n_space)
    vec[idx] = 1.0 if axis[0] == "+" else -1.0
    return vec


def compute_egocentric_transform(
    position: xr.DataArray,
    *,
    origin: Hashable | None = None,
    axis_points: Mapping[Axis, Hashable],
    axis_weights: Mapping[Axis, float] | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Compute the per-frame egocentric transform (2D or 3D).

    The egocentric frame is centred on ``origin`` and rotated so that the
    directions from the origin to the ``axis_points`` keypoints line up
    with the requested axes. The result satisfies
    ``x_ego = rotation @ (x - origin)`` and can be applied with
    :func:`apply_rigid_transform`.

    Parameters
    ----------
    position
        Position data with a ``space`` dimension (``["x", "y"]`` or
        ``["x", "y", "z"]``) and a ``keypoint`` dimension.
    origin
        Name of the keypoint used as the origin. If ``None`` (default),
        the centroid of all keypoints is used.
    axis_points
        Mapping from egocentric axis (``"+x"``, ``"-x"``, ``"+y"``,
        ``"-y"``, ``"+z"``, ``"-z"``) to the keypoint that should point
        along it, e.g. ``{"+x": "snout", "+y": "left_ear"}``.
    axis_weights
        Positive weight per axis in ``axis_points``, setting its influence
        when not all axis points can be matched exactly. Axes not listed
        get weight 1 (default).

    Returns
    -------
    tuple[xarray.DataArray, xarray.DataArray]
        ``(origin, rotation)``: origin positions with dims
        ``(..., space)`` and rotation matrices with dims
        ``(..., space_rot, space)``, one per frame and individual.

    See Also
    --------
    apply_rigid_transform : Apply the computed transform.
    to_egocentric_2d : Shortcut for the common 2D case.

    Notes
    -----
    The rotation is the weighted least-squares fit of the observed
    directions onto the target axes (Wahba's problem), solved via SVD.
    Only directions matter, not distances. In 2D a single axis point
    fixes the rotation; in 3D at least two (non-collinear) ones are
    needed, otherwise the rotation about that axis (roll) is arbitrary.
    Frames where the origin or any axis point is NaN get a NaN rotation.

    Examples
    --------
    >>> from movement.transforms import (
    ...     apply_rigid_transform,
    ...     compute_egocentric_transform,
    ... )
    >>> origin, rotation = compute_egocentric_transform(
    ...     ds["position"],
    ...     origin="neck",
    ...     axis_points={"+x": "snout", "+z": "head_top"},
    ... )
    >>> ego = apply_rigid_transform(
    ...     ds["position"], translation=origin, rotation=rotation
    ... )

    """
    # check dimensionality, space and keypoint required
    validate_dims_coords(position, {"space": [], "keypoint": []})
    n_space_dim = len(position.coords["space"])

    if n_space_dim not in (2, 3):
        raise ValueError(
            f"Expected 2 or 3 spatial dimensions, got {n_space_dim}: "
            f"{list(position.coords['space'].values)}"
        )
    validate_dims_coords(
        position, {"space": ["x", "y", "z"][:n_space_dim]}, exact_coords=True
    )

    # check axis_points
    if len(axis_points) == 0:
        raise ValueError("At least one axis_point required")

    if n_space_dim == 2 and any([axis.endswith("z") for axis in axis_points]):
        raise ValueError("'+z'/'-z' axis are only allowed in 3D data.")

    reference_axes = list(axis_points.keys())  # e.g. ["+x", "-y"]
    keypoints_to_align = list(axis_points.values())  # e.g. ["Nose", "EarL"]

    # Check that no keypoint is appearing twice
    if len(set(keypoints_to_align)) != len(keypoints_to_align):
        raise ValueError("Each keypoint can be used for only one axis.")

    # check that the keypoints are available in position
    validate_dims_coords(position, {"keypoint": keypoints_to_align})

    # check origin not in keypoints
    if origin is not None and origin in keypoints_to_align:
        raise ValueError(
            f"The origin keypoint '{origin}' cannot also be an axis point."
        )
    # check axis_weights
    if axis_weights is None:
        axis_weights = {}
    unknown_axes = [ax for ax in axis_weights if ax not in axis_points]
    if unknown_axes:
        raise ValueError(
            f"axis_weights contains axes not in axis_points: {unknown_axes}"
        )

    # weights must be positive and finite
    weight_values = [float(axis_weights.get(ax, 1.0)) for ax in reference_axes]
    if not all(np.isfinite(w) and w > 0 for w in weight_values):
        raise ValueError("axis_weights must be positive and finite.")

    # Centering, dimension-agnostic
    if origin is None:
        origin_centroid = position.mean(dim="keypoint")
    else:
        origin_centroid = position.sel(keypoint=origin, drop=True)

    # Observed unit vectors, one per axis point: dims (..., axis, space)
    observed = convert_to_unit(
        (position.sel(keypoint=keypoints_to_align) - origin_centroid)
        .rename(keypoint="axis")
        .assign_coords(axis=reference_axes)
    )

    # Target unit vectors in the egocentric frame: dims (axis, space_rot)
    space_coord = position.coords["space"].values
    reference = xr.DataArray(
        np.stack([_axis_to_vector(ax, n_space_dim) for ax in reference_axes]),
        dims=("axis", "space_rot"),
        coords={"axis": reference_axes, "space_rot": space_coord},
    )
    weights = xr.DataArray(
        weight_values,
        dims="axis",
        coords={"axis": reference_axes},
    )

    rotation = xr.apply_ufunc(
        _batched_kabsch,
        observed,
        reference,
        weights,
        input_core_dims=[["axis", "space"], ["axis", "space_rot"], ["axis"]],
        output_core_dims=[["space_rot", "space"]],
    )

    return origin_centroid, rotation


def _batched_kabsch(
    observed: np.ndarray, reference: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Solve Wahba's problem for a batch of vector sets.

    Parameters
    ----------
    observed
        Array of shape ``(..., k, n)``: ``k`` observed vectors of
        dimension ``n`` per batch entry.
    reference
        Array of shape ``(..., k, n)``: the target vectors, broadcastable
        against ``observed``.
    weights
        Array of shape ``(..., k)``: non-negative weight per vector,
        broadcastable against ``observed``.

    Returns
    -------
    numpy.ndarray
        Proper rotation matrices ``R`` of shape ``(..., n, n)`` minimizing
        ``sum_k w_k * ||ref_k - R @ obs_k||^2`` with ``det(R) = +1``.
        Batch entries with any non-finite observed vector are NaN.

    """
    # Weighted cross-covariance H[i, j] = sum_k w_k * obs_k[i] * ref_k[j]
    cross_cov = np.einsum(
        "...ki,...kj,...k->...ij", observed, reference, weights
    )

    n = cross_cov.shape[-1]
    valid = np.isfinite(cross_cov).all(axis=(-2, -1))
    H = np.where(valid[..., None, None], cross_cov, 0.0)

    U, _, Vt = np.linalg.svd(H)
    V = np.swapaxes(Vt, -1, -2)
    Ut = np.swapaxes(U, -1, -2)

    # Flip the last singular direction where needed to avoid reflections
    D = np.broadcast_to(np.eye(n), H.shape).copy()
    D[..., -1, -1] = np.sign(np.linalg.det(V @ Ut))

    R = V @ D @ Ut
    R[~valid] = np.nan
    return R


def apply_rigid_transform(
    data: xr.DataArray,
    *,
    translation: xr.DataArray | None,
    rotation: xr.DataArray | None,
    inverse: bool = False,
) -> xr.DataArray:
    """Apply ``rotation @ (data - translation)``, or its inverse.

    Pass ``translation=None`` to only rotate (e.g. for velocities), or
    ``rotation=None`` to only translate. At least one must be given.

    Parameters
    ----------
    data
        Data with a ``space`` dimension (``["x", "y"]`` or
        ``["x", "y", "z"]``), e.g. position or velocity.
    translation
        Origin to subtract, with dims ``(..., space)``, as returned by
        :func:`compute_egocentric_transform`.
    rotation
        Rotation matrices with dims ``(..., space_rot, space)``, as
        returned by :func:`compute_egocentric_transform`.
    inverse
        If True, apply the inverse transform
        ``rotation.T @ data + translation``, mapping egocentric coordinates
        back to world coordinates.

    Returns
    -------
    xarray.DataArray
        The transformed data, with the same dims and coords as ``data``.

    Raises
    ------
    ValueError
        If neither ``translation`` nor ``rotation`` is given, or their
        spatial coordinates do not match those of ``data``.

    See Also
    --------
    compute_egocentric_transform : Compute ``translation`` and ``rotation``.

    Notes
    -----
    ``translation`` and ``rotation`` are reindexed onto the coordinates of
    ``data`` before being applied. Entries of ``data`` with no matching
    transform (e.g. frames missing from the transform) are therefore NaN
    in the output. NaNs in the transform itself (e.g. frames where the
    rotation could not be estimated) also propagate to the output.

    Examples
    --------
    Rotate velocities into the egocentric frame (no translation):

    >>> from movement.kinematics import compute_velocity
    >>> ego_velocity = apply_rigid_transform(
    ...     compute_velocity(ds["position"]),
    ...     translation=None,
    ...     rotation=rotation,
    ... )

    Map egocentric positions back to world coordinates:

    >>> world = apply_rigid_transform(
    ...     ego, translation=origin, rotation=rotation, inverse=True
    ... )

    """
    if translation is None and rotation is None:
        raise ValueError(
            "At least one of translation or rotation must be given."
        )

    validate_dims_coords(data, {"space": ["x", "y"]})
    space_coord = data.coords["space"].values.tolist()
    space_dims = {"space", "space_rot"}

    def _reindex_like_data(transform: xr.DataArray) -> xr.DataArray:
        """Reindex shared non-spatial dims to ``data``, filling with NaN."""
        indexers = {
            dim: data.indexes[dim]
            for dim in transform.dims
            if dim in data.indexes and dim not in space_dims
        }
        return transform.reindex(indexers)

    # The spatial dims are reindexed only to fix their order. They must
    # carry the same labels as ``data`` (in any order): a missing label
    # would otherwise silently fill the output with NaN.
    if translation is not None:
        validate_dims_coords(
            translation, {"space": space_coord}, exact_coords=True
        )
        translation = _reindex_like_data(translation).reindex(
            space=space_coord
        )

    if rotation is not None:
        validate_dims_coords(
            rotation,
            {"space_rot": space_coord, "space": space_coord},
            exact_coords=True,
        )
        rotation = _reindex_like_data(rotation).reindex(
            space=space_coord, space_rot=space_coord
        )
        if inverse:
            # Transpose the matrices by swapping the two spatial dims
            rotation = rotation.rename(space="_space_tmp").rename(
                space_rot="space", _space_tmp="space_rot"
            )

    result = data
    if translation is not None and not inverse:
        result = result - translation
    if rotation is not None:
        result = xr.dot(rotation, result, dim="space").rename(
            space_rot="space"
        )
    if translation is not None and inverse:
        result = result + translation

    result = result.transpose(*data.dims, ...)
    result.attrs = data.attrs.copy()
    return result


@log_to_attrs
def to_egocentric_2d(
    position: xr.DataArray,
    *,
    origin: Hashable | None = None,
    front: Hashable,
    axis: Axis2D = "+x",
) -> xr.DataArray:
    """Transform 2D positions so that ``front`` points along ``axis``.

    Shortcut for :func:`compute_egocentric_transform` with
    ``axis_points={axis: front}``, followed by
    :func:`apply_rigid_transform`.

    Parameters
    ----------
    position
        2D position data with dims including ``space`` (with coordinates
        ``["x", "y"]``) and ``keypoint``.
    origin
        Name of the keypoint used as the origin of the egocentric frame.
        If ``None`` (default), the centroid of all keypoints is used.
    front
        Name of the keypoint defining the heading direction.
    axis
        Egocentric axis that ``front`` is rotated onto: one of ``"+x"``
        (default), ``"-x"``, ``"+y"`` or ``"-y"``.

    Returns
    -------
    xarray.DataArray
        ``position`` in egocentric coordinates: ``origin`` at (0, 0) and
        ``front`` on the given ``axis``. Frames where ``origin`` or
        ``front`` is NaN are NaN.

    Examples
    --------
    >>> from movement.transforms import to_egocentric_2d
    >>> ego = to_egocentric_2d(
    ...     ds["position"], origin="tail_base", front="snout"
    ... )

    Make the animal face "up" (along +y) instead:

    >>> ego = to_egocentric_2d(
    ...     ds["position"], origin="tail_base", front="snout", axis="+y"
    ... )

    """
    validate_dims_coords(position, {"space": ["x", "y"]}, exact_coords=True)

    ego_origin, rotation = compute_egocentric_transform(
        position, origin=origin, axis_points={axis: front}
    )
    return apply_rigid_transform(
        position, translation=ego_origin, rotation=rotation
    )
