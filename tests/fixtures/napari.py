import string
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from napari.components import ViewerModel
from napari.layers.base import ActionType

from movement.io import save_poses
from movement.napari.layer_wiring import on_points_data_changed
from movement.napari.loader_widgets import POINTS_LAYER_KEY, DataLoader


@pytest.fixture
def headless_napari_viewer():
    """Return a headless napari viewer model."""
    return ViewerModel()


@pytest.fixture
def valid_poses_path_and_ds(valid_poses_dataset, tmp_path):
    """Return a (path, dataset) pair representing a poses dataset
    with data for 10 frames.

    The fixture is derived from the `valid_poses_dataset` fixture.
    """
    out_path = tmp_path / "ds.csv"
    save_poses.to_dlc_file(valid_poses_dataset, out_path)
    return (out_path, valid_poses_dataset)


@pytest.fixture
def valid_poses_path_and_ds_short(valid_poses_dataset, tmp_path):
    """Return a (path, dataset) pair representing a poses dataset
    with data for 5 frames.

    The fixture is derived from the `valid_poses_dataset` fixture.
    """
    # Modify the dataset to have only 5 frames
    valid_poses_dataset = valid_poses_dataset.sel(time=slice(0, 5))

    # Export as a DLC-csv file
    out_path = tmp_path / "ds_short.csv"
    save_poses.to_dlc_file(
        valid_poses_dataset, out_path, split_individuals=False
    )

    return (out_path, valid_poses_dataset)


@pytest.fixture
def valid_poses_path_and_ds_with_localised_nans(valid_poses_dataset, tmp_path):
    """Return a factory of (path, dataset) pairs representing
    valid pose datasets with NaN values at specific locations.
    """
    # Make a deep-copy of the valid dataset to avoid modifying the
    # original fixture
    ds = valid_poses_dataset.copy(deep=True)

    def _valid_poses_path_and_ds_with_localised_nans(
        nan_location, filename="ds_with_nans.csv"
    ):
        """Return a valid poses dataset and corresponding file with NaN values
        at specific locations.

        The ``nan_location`` parameter is a dictionary that specifies which
        coordinates to set to NaN.

        The dataset is modified from the `valid_poses_dataset` which represents
        2 individuals ("id_0" and "id_1") with up to 3 keypoints ("centroid",
        "left", "right") moving in uniform linear motion for 10 frames in 2D
        space.
        """
        # Express NaN location in time in "time" coordinates
        if nan_location["time"] == "start":
            time_point = 0
        elif nan_location["time"] == "middle":
            time_point = ds.coords["time"][ds.coords["time"].shape[0] // 2]
        elif nan_location["time"] == "end":
            time_point = ds.coords["time"][-1]

        # Set the selected values to NaN
        ds.position.loc[
            {
                "individual": nan_location["individual"],
                "keypoint": nan_location["keypoint"],
                "time": time_point,
            }
        ] = np.nan

        # Export as a DLC-csv file
        out_path = tmp_path / filename
        save_poses.to_dlc_file(ds, out_path, split_individuals=False)

        return (out_path, ds)

    return _valid_poses_path_and_ds_with_localised_nans


@pytest.fixture
def valid_poses_path_and_ds_nan_start(
    valid_poses_path_and_ds_with_localised_nans,
):
    """Return a (path, dataset) pair representing a poses dataset
    with 2 individuals ("id_0" and "id_1") and 3 keypoints
    ("centroid", "left", "right") moving in uniform linear
    motion for 10 frames in 2D space, with all NaN values for the
    first frame.
    """
    out_path, ds = valid_poses_path_and_ds_with_localised_nans(
        {
            "time": "start",
            "individual": ["id_0", "id_1"],
            "keypoint": ["centroid", "left", "right"],
        },
        filename="ds_with_nan_start.csv",
    )
    return (out_path, ds)


@pytest.fixture
def valid_poses_path_and_ds_nan_end(
    valid_poses_path_and_ds_with_localised_nans,
):
    """Return a (path, dataset) pair representing a poses dataset
    with 2 individuals ("id_0" and "id_1") and 3 keypoints
    ("centroid", "left", "right") moving in uniform linear
    motion for 10 frames in 2D space, with all NaN values for the
    last frame.
    """
    out_path, ds = valid_poses_path_and_ds_with_localised_nans(
        {
            "time": "end",
            "individual": ["id_0", "id_1"],
            "keypoint": ["centroid", "left", "right"],
        },
        filename="ds_with_nan_end.csv",
    )
    return (out_path, ds)


@pytest.fixture
def sample_layer_data(rng):
    """Return a dictionary of sample data for each napari layer type."""
    n_frames = 2000
    # One row per frame, holding the frame index in the layer's time column,
    # so that every layer type below really spans ``n_frames`` frames. A row
    # count is not a frame count: layers can hold many rows within a single
    # frame, so the time column has to be set explicitly.
    frame_idx = np.arange(n_frames)
    sample_points_data = np.column_stack(
        (frame_idx, rng.random((n_frames, 2)))
    )
    sample_image_data = rng.random((n_frames, 200, 200))
    sample_tracks_data = np.column_stack(
        (
            np.tile([1, 2, 3, 4], n_frames // 4),
            frame_idx,
            rng.random((n_frames, 2)),
        )
    )
    sample_labels_data = rng.integers(0, 2, (200, 200))
    # rectangles, with the 4 vertices of each one in the same frame
    sample_shapes_data = np.concatenate(
        (
            np.repeat(frame_idx.reshape(n_frames, 1, 1), 4, axis=1),
            rng.random((n_frames, 4, 2)),
        ),
        axis=2,
    )
    sample_surface_data = (
        rng.random((4, 2)),  # vertices
        np.array([[0, 1, 2], [1, 2, 3]]),  # faces
        np.linspace(0, 1, 4),  # values
    )
    sample_vector_data = rng.random((100, 2, 2))

    return {
        "Points": sample_points_data,
        "Image": sample_image_data,
        "Tracks": sample_tracks_data,
        "Labels": sample_labels_data,
        "Shapes": sample_shapes_data,
        "Surface": sample_surface_data,
        "Vectors": sample_vector_data,
        "n_frames": n_frames,
    }


@pytest.fixture
def sample_properties_with_factorized():
    """Return a factory of properties dataframes with the specified property
    column and a factorized version of the same property (with the suffix
    "_factorized"). The maximum number of unique values for the property is 26.
    """

    def _sample_properties_with_factorized(property_name, n_unique_values):
        """Return a properties dataframe with the specified property column,
        some string values assigned to it and a factorized version of the same
        property (with the suffix "_factorized"). The maximum number of unique
        values is 26.
        """
        # Each unique value is repeated 3 times in the dataframe
        n_repeats = 3

        list_unique_properties = list(string.ascii_uppercase[:n_unique_values])
        properties_df = pd.DataFrame(
            {property_name: list_unique_properties * n_repeats}
        )

        # Factorize the color property
        codes, _ = pd.factorize(properties_df[property_name])
        properties_df[property_name + "_factorized"] = codes

        return properties_df

    return _sample_properties_with_factorized


@pytest.fixture
def move_point():
    """Return a factory that simulates a user dragging a single point
    to a new position in a loaded ``DataLoader``'s Points layer.

    Looks up the point by its ``frame``/``keypoint``/``individual``
    (rather than a raw row index), so callers don't need to reason
    about how NaN-filtering may have shifted row positions.
    """

    def _move_point(loader, frame, keypoint, individual, new_y, new_x):
        live_features = loader.points_layer.features
        edit_idx = int(
            np.flatnonzero(
                (live_features["time"] == frame)
                & (live_features["keypoint"] == keypoint)
                & (live_features["individual"] == individual)
            )[0]
        )
        loader.points_layer.data[edit_idx, 1] = new_y
        loader.points_layer.data[edit_idx, 2] = new_x

        mock_event = Mock()
        mock_event.source = loader.points_layer
        mock_event.action = ActionType.CHANGED
        mock_event.data_indices = (edit_idx,)
        on_points_data_changed(mock_event)

    return _move_point


@pytest.fixture
def remove_point():
    """Return a factory that simulates a user deleting a single point
    from a loaded ``DataLoader``'s Points layer.

    Looks up the point by its ``frame``/``keypoint``/``individual``
    (rather than a raw row index), so callers don't need to reason
    about how NaN-filtering or earlier edits may have shifted row
    positions. Returns the row index that was removed.
    """

    def _remove_point(loader, frame, keypoint, individual):
        live_features = loader.points_layer.features
        edit_idx = int(
            np.flatnonzero(
                (live_features["time"] == frame)
                & (live_features["keypoint"] == keypoint)
                & (live_features["individual"] == individual)
            )[0]
        )
        loader.points_layer.remove([edit_idx])
        return edit_idx

    return _remove_point


@pytest.fixture
def loaded_data_loader(make_napari_viewer_proxy):
    """Return a factory of DataLoader widgets with loaded data.

    By default, a DataLoader object is instantiated from scratch,
    but it also accepts an existing ``loader`` as an argument
    (this can be useful e.g. when it is owned by a ``MovementMetaWidget``).
    """

    def _loaded_data_loader(filepath, ds, loader=None):
        """Return a DataLoader widget with the input data loaded."""
        if loader is None:
            loader = DataLoader(make_napari_viewer_proxy())
        loader.file_path_edit.setText(str(filepath))
        loader.source_software_combo.setCurrentText(
            ds.attrs["source_software"]
        )
        loader.fps_spinbox.setValue(ds.attrs.get("fps", 1.0))
        loader._on_load_clicked()
        return loader

    return _loaded_data_loader


@pytest.fixture
def loader_with_edited_point(
    valid_poses_path_and_ds, loaded_data_loader, move_point
):
    """Return a loaded ``DataLoader`` with one point dragged (edited)."""
    filepath, ds = valid_poses_path_and_ds
    loader = loaded_data_loader(filepath, ds)
    move_point(
        loader,
        frame=2,
        keypoint="centroid",
        individual="id_0",
        new_y=100,
        new_x=200,
    )
    return loader


@pytest.fixture
def loader_with_two_edited_individuals(
    valid_poses_path_and_ds, loaded_data_loader, move_point
):
    """Return a loaded ``DataLoader`` with three edited points across two
    individuals: ``id_0`` and ``id_1`` both on frame 2 (a shared frame),
    and ``id_1`` again on frame 5.

    Enough to exercise both the "one bar per frame" (lanes collapsed)
    and "one bar per (frame, individual)" (individuals displayed)
    behaviours of
    :class:`~movement.napari.edit_timeline_widget.EditTimelineWidget`.
    """
    filepath, ds = valid_poses_path_and_ds
    loader = loaded_data_loader(filepath, ds)
    for individual, frame in (("id_0", 2), ("id_1", 2), ("id_1", 5)):
        move_point(
            loader,
            frame=frame,
            keypoint="centroid",
            individual=individual,
            new_y=100,
            new_x=200,
        )
    return loader


@pytest.fixture
def click_on_timeline():
    """Return a factory that simulates a click on an
    :class:`~movement.napari.edit_timeline_widget.EditTimelineWidget`
    timeline, at the given x (frame) position. Pass ``dblclick=True`` to
    simulate a double-click instead (``xdata`` is then unused, matching
    ``_handle_click``'s own early return for that case).
    """

    def _click_on_timeline(edit_timeline_widget, xdata=None, dblclick=False):
        edit_timeline_widget._handle_click(
            Mock(dblclick=dblclick, xdata=xdata)
        )

    return _click_on_timeline


@pytest.fixture
def add_movement_points():
    """Return a factory that adds a movement Points layer to a viewer.

    The layer has one point per entry in ``individuals`` (all at the
    origin), with the ``edited`` and ``individual`` features and the
    metadata flag that mark it as a movement-loaded layer. Any extra
    keyword arguments are forwarded to ``viewer.add_points``.
    """

    def _add(viewer, individuals=("id_0",), edited=None, **kwargs):
        n = len(individuals)
        return viewer.add_points(
            np.zeros((n, 2)),
            features={
                "edited": np.array([False] * n if edited is None else edited),
                "individual": np.array(list(individuals)),
            },
            metadata={POINTS_LAYER_KEY: True},
            **kwargs,
        )

    return _add
