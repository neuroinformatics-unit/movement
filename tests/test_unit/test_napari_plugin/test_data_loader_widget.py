"""Unit tests for loader widgets in the napari plugin.

We instantiate the DataLoader widget in each test instead of using a fixture.
This is because mocking widget methods would not work after the widget is
instantiated (the methods would have already been connected to signals).
"""

import warnings
from contextlib import nullcontext as does_not_raise
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from napari.components.dims import RangeTuple
from napari.layers import (
    Image,
    Labels,
    Points,
    Shapes,
    Surface,
    Tracks,
    Vectors,
)
from napari.layers.base import ActionType
from napari.settings import get_settings
from napari.utils.events import EmitterGroup
from qtpy.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QLineEdit,
    QPushButton,
)

from movement.io.load import get_supported_source_software
from movement.napari.convert import LoadedData, ds_to_napari_layers
from movement.napari.layer_wiring import (
    MAX_FRAME_IDX_KEY,
    MOVEMENT_LAYER_KEY,
    is_movement_points_layer,
    on_points_data_changed,
    set_point_symbol_by_edited,
    update_frame_slider_range,
)
from movement.napari.loader_widgets import (
    GUI_UNSUPPORTED_SOURCE_SOFTWARE,
    DataLoader,
    _make_boxes_layer,
    _make_points_layer,
    _make_tracks_layer,
)


# ------------------- tests for widget instantiation--------------------------#
def test_data_loader_widget_instantiation(make_napari_viewer_proxy):
    """Test that the loader widget is properly instantiated."""
    # Instantiate the data loader widget
    data_loader_widget = DataLoader(make_napari_viewer_proxy())

    # Check that the widget has the expected number of rows
    assert data_loader_widget.layout().rowCount() == 4

    # Check that the expected widgets are present in the layout
    expected_widgets = [
        (QComboBox, "source_software_combo"),
        (QDoubleSpinBox, "fps_spinbox"),
        (QLineEdit, "file_path_edit"),
        (QPushButton, "load_button"),
        (QPushButton, "browse_button"),
    ]
    assert all(
        data_loader_widget.findChild(widget_type, widget_name) is not None
        for widget_type, widget_name in expected_widgets
    ), "Some widgets are missing."

    # Make sure that layer tooltips are enabled
    assert get_settings().appearance.layer_tooltip_visibility is True

    # Test the frame slider update is connected to layer events as a
    # partial (which napari holds as a strong reference and therefore
    # outlives the widget).
    assert all(
        any(
            isinstance(cb, partial) and cb.func is update_frame_slider_range
            for cb in event.callbacks
            if not isinstance(cb, EmitterGroup)
        )
        for event in [
            data_loader_widget.viewer.layers.events.inserted,
            data_loader_widget.viewer.layers.events.removed,
        ]
    )


# --------test connection between widget methods and buttons/events----------#
@pytest.mark.parametrize("button", ["browse", "load"])
def test_button_connected_to_on_clicked(
    make_napari_viewer_proxy, mocker, button
):
    """Test that clicking a button calls the right function."""
    mock_method = mocker.patch(
        f"movement.napari.loader_widgets.DataLoader._on_{button}_clicked"
    )
    data_loader_widget = DataLoader(make_napari_viewer_proxy())
    button = data_loader_widget.findChild(QPushButton, f"{button}_button")
    button.click()
    mock_method.assert_called_once()


def test_source_software_combo_items(make_napari_viewer_proxy):
    """Test that the combo lists all registered loaders the GUI supports,
    plus the netCDF option, and excludes the unsupported ones.
    """
    data_loader_widget = DataLoader(make_napari_viewer_proxy())
    combo = data_loader_widget.source_software_combo
    items = {combo.itemText(i) for i in range(combo.count())}
    expected = (
        set(get_supported_source_software()) - GUI_UNSUPPORTED_SOURCE_SOFTWARE
    )
    assert items == expected


def test_source_software_combo_connected_to_handler(
    make_napari_viewer_proxy, mocker
):
    """Test that changing the source software combo calls the right handler."""
    mock_method = mocker.patch(
        "movement.napari.loader_widgets.DataLoader._on_source_software_changed"
    )
    # Initializing the widget will trigger the first call in __init__
    data_loader_widget = DataLoader(make_napari_viewer_proxy())

    # Resetting the mock
    mock_method.reset_mock()

    netcdf_text = "movement"
    data_loader_widget.source_software_combo.setCurrentText(netcdf_text)
    mock_method.assert_called_once_with(netcdf_text)


@pytest.mark.parametrize(
    "layer_type",
    [Points, Image, Tracks, Labels, Shapes, Surface, Vectors],
)
def test_on_layer_added_and_deleted(
    layer_type, sample_layer_data, make_napari_viewer_proxy, mocker
):
    """Test the frame slider update is called when a layer is added/removed."""
    # Mock the frame slider check function.
    # We need to mock the function before the widget connects it. This is
    # because the connection is a `partial`, which holds a
    # direct reference to the function object, rather than looking it up
    # by its name. Patching only swaps what the module attribute points to.
    mock_frame_slider_check = mocker.patch(
        "movement.napari.layer_wiring.update_frame_slider_range"
    )

    # Create a mock napari viewer and wire the mocked callback
    data_loader_widget = DataLoader(make_napari_viewer_proxy())

    # Add a sample layer to the viewer
    mock_layer = layer_type(
        data=sample_layer_data[layer_type.__name__],
        name="mock_layer",
    )
    data_loader_widget.viewer.add_layer(mock_layer)

    # Check that the slider check method was called once
    mock_frame_slider_check.assert_called_once()
    mock_frame_slider_check.reset_mock()

    # Delete the layer
    data_loader_widget.viewer.layers.remove(mock_layer)

    # Check that the slider check method was called once
    mock_frame_slider_check.assert_called_once()


# ------------------- tests for widget methods--------------------------------#
# In these tests we check if calling a widget method has the expected effects
@pytest.mark.parametrize(
    "choice, fps_enabled, tooltip_contains",
    [
        ("movement", False, "read directly \nfrom the file"),
        ("SLEAP", True, "Set the frames per second"),
        ("DeepLabCut", True, "Set the frames per second"),
    ],
)
def test_on_source_software_changed_sets_fps_state(
    make_napari_viewer_proxy, choice, fps_enabled, tooltip_contains
):
    """Test that changing the source software updates the fps spinbox.
    Both the enabled/disabled state and the tooltip should be updated.
    """
    data_loader_widget = DataLoader(make_napari_viewer_proxy())

    # initial state: fps spinbox enabled with the default tooltip
    assert data_loader_widget.fps_spinbox.isEnabled()
    assert (
        data_loader_widget.fps_spinbox.toolTip()
        == data_loader_widget.fps_default_tooltip
    )

    # call the handler directly
    data_loader_widget._on_source_software_changed(choice)

    # Assert enabled state
    assert data_loader_widget.fps_spinbox.isEnabled() is fps_enabled
    # Assert tooltip content
    assert tooltip_contains in data_loader_widget.fps_spinbox.toolTip()


@pytest.mark.parametrize(
    "file_path",
    [
        str(
            pytest.DATA_PATHS.get("DLC_single-wasp.predictions.h5").parent
        ),  # valid file path poses
        str(
            pytest.DATA_PATHS.get("VIA_single-crab_MOCA-crab-1.csv").parent
        ),  # valid file path bboxes
        "",  # empty string, simulate user canceling the dialog
    ],
)
def test_on_browse_clicked(file_path, make_napari_viewer_proxy, mocker):
    """Test that the _on_browse_clicked method correctly sets the
    file path in the QLineEdit widget (file_path_edit).
    The file path is provided by mocking the return of the
    QFileDialog.getOpenFileName method.
    """
    # Instantiate the napari viewer and the data loader widget
    viewer = make_napari_viewer_proxy()
    data_loader_widget = DataLoader(viewer)

    # Mock the QFileDialog.getOpenFileName method to return the file path
    mocker.patch(
        "movement.napari.loader_widgets.QFileDialog.getOpenFileName",
        return_value=(file_path, None),  # tuple(file_path, filter)
    )
    # Simulate the user clicking the 'Browse' button
    data_loader_widget._on_browse_clicked()
    # Check that the file path edit text has been updated
    assert data_loader_widget.file_path_edit.text() == file_path


@pytest.mark.parametrize(
    "source_software, expected_file_filter",
    [
        ("DeepLabCut", "*.csv *.h5"),
        ("SLEAP", "*.h5 *.slp"),
        ("LightningPose", "*.csv"),
        ("VIA-tracks", "*.csv"),
        ("COCO", "*.json"),
        ("movement", "*.nc"),
    ],
)
def test_on_browse_clicked_file_filters(
    source_software, expected_file_filter, make_napari_viewer_proxy, mocker
):
    """Test that the file dialog is opened with the correct filters."""
    data_loader_widget = DataLoader(make_napari_viewer_proxy())
    data_loader_widget.source_software_combo.setCurrentText(source_software)
    mock_file_dialog = mocker.patch(
        "movement.napari.loader_widgets.QFileDialog.getOpenFileName",
        return_value=("", None),
    )
    data_loader_widget._on_browse_clicked()
    mock_file_dialog.assert_called_once_with(
        data_loader_widget,
        caption="Open file containing tracked data",
        filter=f"Valid data files ({expected_file_filter})",
    )


def test_on_load_clicked_without_file_path(make_napari_viewer_proxy, capsys):
    """Test that clicking 'Load' without a file path shows a warning."""
    # Instantiate the napari viewer and the data loader widget
    viewer = make_napari_viewer_proxy()
    data_loader_widget = DataLoader(viewer)
    # Call the _on_load_clicked method (pretend the user clicked "Load")
    data_loader_widget._on_load_clicked()
    captured = capsys.readouterr()
    assert "No file path specified." in captured.out


@pytest.mark.parametrize(
    "filename, source_software, tracks_array_shape, is_bbox",
    [
        (
            "VIA_single-crab_MOCA-crab-1.csv",
            "VIA-tracks",
            (35, 4),
            True,
        ),  # single individual, no keypoints (bboxes)
        (
            "VIA_multiple-crabs_5-frames_labels.csv",
            "VIA-tracks",
            (430, 4),
            True,
        ),  # multiple individuals, no keypoints (bboxes)
        (
            "SLEAP_single-mouse_EPM.predictions.slp",
            "SLEAP",
            (110910, 4),
            False,
        ),  # single individual, multiple keypoints
        (
            "DLC_single-wasp.predictions.h5",
            "DeepLabCut",
            (2170, 4),
            False,
        ),  # single individual, multiple keypoints
        (
            "DLC_two-mice.predictions.csv",
            "DeepLabCut",
            (1439976, 4),
            False,
        ),  # two individuals, multiple keypoints
        (
            "SLEAP_three-mice_Aeon_mixed-labels.analysis.h5",
            "SLEAP",
            (1803, 4),
            False,
        ),  # three individuals, one keypoint
        (
            "MOVE_two-mice_octagon.analysis.nc",
            "movement",
            (126000, 4),
            False,
        ),
        (
            "MOVE_single-crab_MOCA-crab-1_linear-interp.nc",
            "movement",
            (168, 4),
            True,
        ),
    ],
)
def test_on_load_clicked_with_valid_file_path(
    filename,
    source_software,
    tracks_array_shape,
    is_bbox,
    make_napari_viewer_proxy,
    caplog,
):
    """Test clicking 'Load' with a valid file path.

    This test checks that the `_on_load_clicked` method causes the following:
    - sets the `file_name` attribute and stores the loaded data on the
      Points layer
    - emits a series of expected log messages
    - adds a Points layer to the viewer (with the expected name)
    - sets the playback fps to the specified value
    """
    # Instantiate the napari viewer and the data loader widget
    viewer = make_napari_viewer_proxy()
    data_loader_widget = DataLoader(viewer)

    # Set the file path to a valid file
    file_path = pytest.DATA_PATHS.get(filename)
    data_loader_widget.file_path_edit.setText(file_path.as_posix())

    # Set the source software
    data_loader_widget.source_software_combo.setCurrentText(source_software)

    # Set the fps to 60
    data_loader_widget.fps_spinbox.setValue(60)

    # Call the _on_load_clicked method (pretend the user clicked "Load")
    data_loader_widget._on_load_clicked()

    # Check the class attributes from the input data
    assert data_loader_widget.source_software == source_software
    assert Path(data_loader_widget.file_path) == file_path
    assert data_loader_widget.file_name == file_path.name

    # Check that a Points layer was added to the viewer, with the
    # loaded data stored in its metadata
    points_layer = viewer.layers[0]
    assert points_layer.name == f"points: {file_path.name}"
    loaded = points_layer.metadata[MOVEMENT_LAYER_KEY].loaded
    assert isinstance(loaded, LoadedData)
    assert loaded.data.shape == tracks_array_shape
    # Only bboxes datasets add a boxes layer
    assert len(viewer.layers) == (3 if is_bbox else 2)

    # Check that a Tracks layer was added to the viewer
    tracks_layer = viewer.layers[1]
    assert tracks_layer.name == f"tracks: {file_path.name}"

    # Check that a Shapes layer was added to the viewer if the data is bboxes
    if is_bbox:
        boxes_layer = viewer.layers[2]
        assert boxes_layer.name == f"boxes: {file_path.name}"

    # Check that the points layer is set as active
    assert viewer.layers.selection.active == points_layer

    # Check the frame slider is set to the first frame
    assert viewer.dims.current_step[0] == 0

    # Check that the expected log messages were emitted
    expected_log_messages = {
        "Converted dataset to a napari Tracks array.",
        f"Tracks array shape: {tracks_array_shape}",
        "Added tracked dataset as a napari Points layer.",
        "Added tracked dataset as a napari Tracks layer.",
    }

    if is_bbox:
        expected_log_messages.add(
            "Added tracked dataset as a napari Shapes layer."
        )
    log_messages = {record.getMessage() for record in caplog.records}
    assert expected_log_messages <= log_messages


@pytest.mark.parametrize(
    "filename, source_software, set_fps, expected_fps",
    [
        # For netCDF files, fps should be read from file metadata
        (
            "MOVE_two-mice_octagon.analysis.nc",
            "movement",
            1.0,
            50.0,  # fps from file overwrites set_fps
        ),
        # For non-netCDF files, fps should be the value set by the user
        (
            "DLC_single-wasp.predictions.h5",
            "DeepLabCut",
            30.0,
            30.0,  # set_fps persists
        ),
    ],
    ids=["netcdf_file", "dlc_file"],
)
def test_fps_handling_on_load(
    filename,
    source_software,
    set_fps,
    expected_fps,
    make_napari_viewer_proxy,
):
    """Test that FPS is correctly handled when loading files.

    For netCDF files (.nc), the FPS should be read from file metadata.
    For all other file types, the FPS should be the value set in the spinbox.
    """
    # Instantiate the napari viewer and the data loader widget
    viewer = make_napari_viewer_proxy()
    data_loader_widget = DataLoader(viewer)

    # Set the file path
    file_path = pytest.DATA_PATHS.get(filename)
    data_loader_widget.file_path_edit.setText(file_path.as_posix())

    # Set the source software
    data_loader_widget.source_software_combo.setCurrentText(source_software)
    # Set the fps spinbox to the desired value
    data_loader_widget.fps_spinbox.setValue(set_fps)

    # Load the file
    data_loader_widget._on_load_clicked()

    # Check that the fps attribute matches the expected value
    assert data_loader_widget.fps == expected_fps
    # Check that the value of the fps spinbox has also been updated
    assert data_loader_widget.fps_spinbox.value() == expected_fps


@pytest.mark.parametrize(
    "fixture_name, source_software, expected_message",
    [
        # load_dataset rejects the file (validator-specific failures are
        # covered in the validator tests)
        (
            "wrong_extension_file",
            "DeepLabCut",
            "Unsupported format for 'DeepLabCut'",
        ),
        # File loads, but the dataset cannot be shown as napari layers
        ("valid_netcdf_file_3d", "movement", "Only 2D data"),
        (
            "valid_netcdf_file_multiview",
            "movement",
            "Unsupported dimension(s) ['view']",
        ),
    ],
    ids=["load-fails", "3d-data", "multiview-data"],
)
def test_on_load_clicked_with_invalid_file(
    make_napari_viewer_proxy,
    mocker,
    fixture_name,
    source_software,
    expected_message,
    request,
):
    """Test that errors from loading invalid files, or files that cannot be
    shown as napari layers (e.g. 3D or multi-view), are shown to the user
    and no layers are added.
    """
    viewer = make_napari_viewer_proxy()
    data_loader_widget = DataLoader(viewer)
    mock_show_error = mocker.patch("movement.napari.loader_widgets.show_error")
    file_path = request.getfixturevalue(fixture_name)
    data_loader_widget.file_path_edit.setText(str(file_path))
    data_loader_widget.source_software_combo.setCurrentText(source_software)
    data_loader_widget._on_load_clicked()

    mock_show_error.assert_called_once()
    error_message = mock_show_error.call_args.args[0]
    assert error_message.startswith("Failed to load dataset")
    assert expected_message in error_message
    assert len(viewer.layers) == 0


# ------------------- tests for dimension slider ----------------------------#
# These tests check that the frame slider is set to the expected range
@pytest.mark.parametrize(
    "nan_time_location",
    ["start", "middle", "end"],
)
@pytest.mark.parametrize(
    "nan_individuals",
    [["id_0"], ["id_0", "id_1"]],
    ids=["one_individual", "all_individuals"],
)
@pytest.mark.parametrize(
    "nan_keypoints",
    [["centroid"], ["centroid", "left", "right"]],
    ids=["one_keypoint", "all_keypoints"],
)
def test_dimension_slider_with_nans(
    valid_poses_path_and_ds,
    nan_time_location,
    nan_individuals,
    nan_keypoints,
    make_napari_viewer_proxy,
):
    """Test that the dimension slider is set to the total number of frames
    when data layers with NaNs are loaded, and stays there after a point edit.

    napari recomputes ``dims.range`` from the live (NaN-filtered) layer extent
    on every data edit, which would drop the padding for leading/trailing
    all-NaN frames. ``update_frame_slider_range`` is wired to the Points
    layer's ``events.data`` to re-pad it, so the range (and the playhead) must
    not shift when a point is dragged.
    """
    # Get data with nans at the expected locations
    nan_location = {
        "time": nan_time_location,
        "individual": nan_individuals,
        "keypoint": nan_keypoints,
    }
    file_path, ds = valid_poses_path_and_ds(nan_location=nan_location)

    # Define the expected frame index with the NaN value
    if nan_location["time"] == "start":
        expected_frame = ds.coords["time"][0]
    elif nan_location["time"] == "middle":
        expected_frame = ds.coords["time"][ds.coords["time"].shape[0] // 2]
    elif nan_location["time"] == "end":
        expected_frame = ds.coords["time"][-1]

    # Load the data loader widget
    viewer = make_napari_viewer_proxy()
    data_loader_widget = DataLoader(viewer)

    # Read sample data with a NaN at the specified
    # location (start, middle, or end)
    data_loader_widget.file_path_edit.setText(file_path.as_posix())
    data_loader_widget.source_software_combo.setCurrentText("DeepLabCut")

    # Check the data contains nans where expected
    assert (
        ds.position.sel(
            individual=nan_location["individual"],
            keypoint=nan_location["keypoint"],
            time=expected_frame,
        )
        .isnull()
        .all()
    )

    # Call the _on_load_clicked method
    # (to pretend the user clicked "Load")
    data_loader_widget._on_load_clicked()

    # Check the frame slider is set to the full range of frames
    full_range = RangeTuple(start=0.0, stop=ds.position.shape[0] - 1, step=1.0)
    assert viewer.dims.range[0] == full_range

    # Edit a point via the real .data setter (what a drag does under the
    # hood): this makes napari recompute dims.range from the live extent.
    # The range must still span the full frame count, NaN frames included.
    new_data = data_loader_widget.points_layer.data.copy()
    new_data[0, 1:] = [100, 200]
    data_loader_widget.points_layer.data = new_data
    assert viewer.dims.range[0] == full_range


# Factory arguments of ``valid_poses_path_and_ds`` for the
# dimension slider tests
LONG: dict = {}  # 10 frames
SHORT = {"n_frames": 5}
NAN_START = {
    "nan_location": {
        "time": "start",
        "individual": ["id_0", "id_1"],
        "keypoint": ["centroid", "left", "right"],
    }
}
NAN_END = {
    "nan_location": {
        "time": "end",
        "individual": ["id_0", "id_1"],
        "keypoint": ["centroid", "left", "right"],
    }
}


@pytest.mark.parametrize(
    "list_input_data",
    [[LONG, SHORT], [SHORT, LONG]],
    ids=["long_first", "short_first"],
)
def test_dimension_slider_multiple_files(
    list_input_data, valid_poses_path_and_ds, make_napari_viewer_proxy
):
    """Test that the dimension slider is set to the maximum number of frames
    when multiple data layers are loaded.
    """
    # Get the datasets to load (paths and ds)
    list_paths, list_datasets = zip(
        *(valid_poses_path_and_ds(**kwargs) for kwargs in list_input_data),
        strict=True,
    )

    # Get the maximum number of frames from all datasets
    max_frames = max(ds.sizes["time"] for ds in list_datasets)

    # Load the data loader widget
    viewer = make_napari_viewer_proxy()
    data_loader_widget = DataLoader(viewer)

    # Load each dataset in order
    for file_path in list_paths:
        data_loader_widget.file_path_edit.setText(file_path.as_posix())
        data_loader_widget.source_software_combo.setCurrentText("DeepLabCut")
        data_loader_widget._on_load_clicked()

    # Check the frame slider is as expected
    assert viewer.dims.range[0] == RangeTuple(
        start=0.0, stop=max_frames - 1, step=1.0
    )


@pytest.mark.parametrize(
    "list_input_data",
    [
        # one with NaNs at the start remains after deletion
        [LONG, NAN_START],
        # one with NaNs at the end remains after deletion
        [LONG, NAN_END],
        # two remain after deletion, the longest one with NaNs at the end
        [LONG, SHORT, NAN_END],
    ],
)
def test_dimension_slider_with_deletion(
    list_input_data,
    valid_poses_path_and_ds,
    make_napari_viewer_proxy,
):
    """Test that the dimension slider keeps spanning all frames after
    the layers of the first loaded dataset are deleted.

    The remaining datasets have all-NaN frames at the start or end.
    NaN points are not added to the napari layers, so the layers'
    extents alone do not cover all frames. ``update_frame_slider_range``,
    connected to layer removal, must widen the slider range back to
    cover them.
    """
    # Get the input data to load (paths and ds)
    list_paths, list_datasets = zip(
        *(valid_poses_path_and_ds(**kwargs) for kwargs in list_input_data),
        strict=True,
    )

    # Get the maximum number of frames from all datasets
    max_frames = max(ds.sizes["time"] for ds in list_datasets)

    # Load each dataset as a points layer in napari
    viewer = make_napari_viewer_proxy()
    data_loader_widget = DataLoader(viewer)
    for file_path in list_paths:
        data_loader_widget.file_path_edit.setText(file_path.as_posix())
        data_loader_widget.source_software_combo.setCurrentText("DeepLabCut")
        data_loader_widget._on_load_clicked()

    # Check the frame slider after loading all data
    assert viewer.dims.range[0] == RangeTuple(
        start=0.0, stop=max_frames - 1, step=1.0
    )

    # Remove all layers (points and tracks) of the first loaded dataset
    for layer in [
        ly for ly in viewer.layers if ly.name.endswith(list_paths[0].name)
    ]:
        viewer.layers.remove(layer)
    assert len(viewer.layers) == 2 * (len(list_paths) - 1)

    # Update maximum number of frames from the remaining layers
    max_frames = max(ds.sizes["time"] for ds in list_datasets[1:])

    # Check the frame slider after deletion
    assert viewer.dims.range[0] == RangeTuple(
        start=0.0, stop=max_frames - 1, step=1.0
    )


@pytest.mark.parametrize(
    "layer_type",
    [
        Points,
        Image,
        Tracks,
        Shapes,
    ],
)
@pytest.mark.parametrize(
    "input_file, source_software",
    [
        ("VIA_single-crab_MOCA-crab-1.csv", "VIA-tracks"),
        ("DLC_single-wasp.predictions.h5", "DeepLabCut"),
    ],
)
def test_dimension_slider_with_layer_types(
    layer_type,
    input_file,
    source_software,
    sample_layer_data,
    make_napari_viewer_proxy,
):
    """Test the slider update attends to all the expected layer types."""
    # Create a mock napari viewer
    viewer = make_napari_viewer_proxy()
    data_loader_widget = DataLoader(viewer)

    # Load a sample dataset as a points layer
    file_path = pytest.DATA_PATHS.get(input_file)
    data_loader_widget.file_path_edit.setText(file_path.as_posix())
    data_loader_widget.source_software_combo.setCurrentText(source_software)
    data_loader_widget._on_load_clicked()

    # Get number of frames in pose data
    n_frames_data = viewer.layers[0].metadata[MAX_FRAME_IDX_KEY]

    # Load mock data as the relevant layer type
    mock_layer = layer_type(
        data=sample_layer_data[layer_type.__name__],
        name="mock_layer",
    )
    viewer.add_layer(mock_layer)

    assert sample_layer_data["n_frames"] > n_frames_data

    # Check the frame slider is set to the max number of frames of the
    # mock data
    assert viewer.dims.range[0] == RangeTuple(
        start=0.0, stop=sample_layer_data["n_frames"] - 1, step=1.0
    )


def test_deletion_all_layers(make_napari_viewer_proxy):
    """Test there are no errors when all layers are deleted."""
    # Load the data loader widget
    viewer = make_napari_viewer_proxy()
    data_loader_widget = DataLoader(viewer)

    # Load a dataset
    file_path = pytest.DATA_PATHS.get("DLC_single-wasp.predictions.h5")
    data_loader_widget.file_path_edit.setText(file_path.as_posix())
    data_loader_widget.source_software_combo.setCurrentText("DeepLabCut")
    data_loader_widget._on_load_clicked()

    # Delete all layers
    with does_not_raise():
        viewer.layers.clear()


@pytest.mark.parametrize(
    "add_layer",
    [
        pytest.param(lambda v: v.add_shapes(), id="empty_shapes"),
        pytest.param(lambda v: v.add_points(), id="empty_points"),
    ],
)
def test_empty_layer_excluded_from_frame_slider_update(
    make_napari_viewer_proxy, add_layer
):
    """Test that empty layers don't cause an error in frame slider update.

    Empty Shapes and Points layers carry no MAX_FRAME_IDX_KEY, so they are
    not candidates in update_frame_slider_range and cannot contribute an
    extent of their own.
    """
    viewer = make_napari_viewer_proxy()
    loader = DataLoader(viewer)
    add_layer(viewer)

    with does_not_raise():
        update_frame_slider_range(loader.viewer)


# ------------------- tests for layers style ----------------------------#
@pytest.mark.parametrize(
    (
        "filename, source_software, "
        "expected_text_feature, expected_color_feature"
    ),
    [
        (
            "VIA_multiple-crabs_5-frames_labels.csv",
            "VIA-tracks",
            "individual",
            "individual",
        ),
        (
            "SLEAP_single-mouse_EPM.predictions.slp",
            "SLEAP",
            "keypoint",
            "keypoint",
        ),
        (
            "DLC_two-mice.predictions.csv",
            "DeepLabCut",
            "keypoint",
            "individual",
        ),
        (
            "SLEAP_three-mice_Aeon_mixed-labels.analysis.h5",
            "SLEAP",
            "individual",
            "individual",
        ),
    ],
    ids=[
        "multiple individuals, no keypoints",
        "single individual, multiple keypoints",
        "multiple individuals, multiple keypoints",
        "multiple individuals, one keypoint",
    ],
)
def test_add_points_and_tracks_layer_style(
    filename,
    source_software,
    make_napari_viewer_proxy,
    expected_text_feature,
    expected_color_feature,
    caplog,
):
    """Test that the data is loaded as a Points, Tracks, and
    (if applicable) Shapes layer with the markers/edges and text
    following the expected features.
    """
    # Instantiate the napari viewer and the data loader widget
    viewer = make_napari_viewer_proxy()
    data_loader_widget = DataLoader(viewer)

    # Load data
    file_path = pytest.DATA_PATHS.get(filename)
    data_loader_widget.file_path_edit.setText(file_path.as_posix())
    data_loader_widget.source_software_combo.setCurrentText(source_software)
    data_loader_widget._on_load_clicked()

    # Check no warnings were emitted
    log_messages = {record.getMessage() for record in caplog.records}
    assert not any("Warning" in message for message in log_messages)

    # Get the layers
    points_layer = viewer.layers[0]
    tracks_layer = viewer.layers[1]
    if source_software == "VIA-tracks":
        bboxes_layer = viewer.layers[2]

    # Check that _factorized columns are excluded from Points layer features
    # (these are internal and should not appear in tooltips)
    points_feature_cols = list(points_layer.features.keys())
    assert not any(col.endswith("_factorized") for col in points_feature_cols)

    # Check that _factorized column is present in Tracks layer features
    # (needed for coloring)
    tracks_feature_cols = list(tracks_layer.features.keys())
    assert any(col.endswith("_factorized") for col in tracks_feature_cols)

    # Check the text follows the expected feature
    assert points_layer.text.string.feature == expected_text_feature
    if source_software == "VIA-tracks":
        assert bboxes_layer.text.string.feature == expected_text_feature

    # Check the color of the point markers and shape edges follows
    # the expected feature (we check there are as many unique colors
    # as there are unique values in the expected feature)
    points_layer_colormap_sorted = np.unique(points_layer.face_color, axis=0)
    assert (
        points_layer_colormap_sorted.shape[0]
        == np.unique(points_layer.features[expected_color_feature]).shape[0]
    )
    if source_software == "VIA-tracks":
        bboxes_layer_colormap_sorted = np.unique(
            bboxes_layer.edge_color, axis=0
        )
        n_colors_in_colormap = bboxes_layer_colormap_sorted.shape[0]
        n_values_in_features = np.unique(
            bboxes_layer.features[expected_color_feature + "_factorized"]
        ).shape[0]
        assert n_colors_in_colormap == n_values_in_features

    # Check the color of the text follows the expected feature
    assert points_layer.text.color.feature == expected_color_feature
    if source_software == "VIA-tracks":
        assert bboxes_layer.text.color.feature == expected_color_feature

    # Check the color of the tracks follows the expected feature
    assert tracks_layer.color_by == expected_color_feature + "_factorized"

    # Check the colormap for markers, text and tracks is the same
    # name
    assert tracks_layer.colormap == points_layer.face_colormap.name
    if source_software == "VIA-tracks":
        assert tracks_layer.colormap == bboxes_layer.edge_colormap.name
    # values
    text_colormap_sorted = np.r_[
        [
            np.array(v)
            for v in points_layer.text.color.colormap.colormap.values()
        ]
    ]
    text_colormap_sorted = text_colormap_sorted[
        text_colormap_sorted[:, 0].argsort()
    ]
    np.testing.assert_allclose(
        points_layer_colormap_sorted, text_colormap_sorted, atol=1e-7
    )
    if source_software == "VIA-tracks":
        np.testing.assert_allclose(
            bboxes_layer_colormap_sorted, text_colormap_sorted, atol=1e-7
        )


@pytest.mark.parametrize(
    "filename",
    [
        "VIA_single-crab_MOCA-crab-1.csv",
        "VIA_multiple-crabs_5-frames_labels.csv",
    ],
    ids=["fewer than 16 individuals", "16 or more individuals"],
)
def test_boxes_layer_edge_colors_are_categorical(
    filename, make_napari_viewer_proxy
):
    """Test that box edges are coloured categorically, without warnings.

    Regression test: napari guesses the colour mode of the integer
    feature used for ``edge_color``, so box edges were categorical (with a
    warning) below 16 individuals and continuous otherwise. Casting the
    feature to object dtype makes napari always treat it as
    categorical, so box edges use the colour cycle and match each
    individual's points.
    """
    file_path = pytest.DATA_PATHS.get(filename)
    loader = DataLoader(make_napari_viewer_proxy())
    loader.file_path_edit.setText(file_path.as_posix())
    loader.source_software_combo.setCurrentText("VIA-tracks")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        loader._on_load_clicked()
    assert not any("looks like categorical" in str(w.message) for w in record)

    boxes_layer, points_layer = loader.bboxes_layer, loader.points_layer
    assert boxes_layer.edge_color_mode == "cycle"
    edge_color_by_id = dict(
        zip(
            boxes_layer.features["individual"],
            map(tuple, boxes_layer.edge_color),
            strict=True,
        )
    )
    face_color_by_id = dict(
        zip(
            points_layer.features["individual"],
            map(tuple, points_layer.face_color),
            strict=True,
        )
    )
    assert edge_color_by_id == face_color_by_id


def test_set_point_symbol_by_edited_no_edited_feature_is_noop(
    valid_poses_path_and_ds, loaded_data_loader
):
    """Test that ``_set_point_symbol_by_edited`` leaves symbols unchanged
    when the layer has no ``edited`` feature yet (nothing dragged so far).
    """
    filepath, ds = valid_poses_path_and_ds()
    loader = loaded_data_loader(filepath, ds)

    original_symbol = loader.points_layer.symbol.copy()
    set_point_symbol_by_edited(loader.points_layer)

    np.testing.assert_array_equal(loader.points_layer.symbol, original_symbol)


def test_on_points_data_changed_ignores_tracks_layer(
    valid_poses_path_and_ds, loaded_data_loader
):
    """Test that the callback does not modify a layer's features
    when the data change occurs on a non-Points layer.

    Verifies that `on_points_data_changed` returns early
    without modifying confidence when `event.source` is not a
    `napari.layers.Points` instance.
    """
    filepath, ds = valid_poses_path_and_ds()
    loader = loaded_data_loader(filepath, ds)

    # Get tracks layer data and confidence
    tracks_layer = next(
        layer for layer in loader.viewer.layers if isinstance(layer, Tracks)
    )
    original_tracks_confidence = tracks_layer.features["confidence"].copy()

    # Mock a change in the tracks layer;
    # assumes index 0's confidence is non-NaN in the fixture;
    # this is true for valid_poses_path_and_ds which has all
    # confidence values non-nan
    mock_event = Mock()
    mock_event.source = tracks_layer
    mock_event.action = ActionType.CHANGED
    mock_event.data_indices = (0,)

    on_points_data_changed(mock_event)

    # Check tracks layer features are unchanged
    np.testing.assert_array_equal(
        tracks_layer.features["confidence"],
        original_tracks_confidence,
    )


@pytest.mark.parametrize(
    "action_type",
    [
        ActionType.ADDED,
        ActionType.ADDING,
        ActionType.REMOVING,
        ActionType.CHANGING,
    ],
)
def test_on_points_data_changed_ignores_unhandled_action_types(
    action_type, valid_poses_path_and_ds, loaded_data_loader
):
    """Test that the callback leaves confidence untouched for other events.

    Verifies that :func:`on_points_data_changed` leaves
    ``confidence`` untouched for action types it does not act on:
    ``ADDING``, ``ADDED``, ``REMOVING``, and ``CHANGING``
    (in-progress drag). The two action types it does handle,
    ``ActionType.CHANGED`` (completed drag) and ``ActionType.REMOVED``
    (completed removal), are covered elsewhere.
    """
    filepath, ds_loaded = valid_poses_path_and_ds()
    loader = loaded_data_loader(filepath, ds_loaded)

    original_confidence = loader.points_layer.features["confidence"].copy()

    mock_event = Mock()
    mock_event.source = loader.points_layer
    mock_event.action = action_type
    mock_event.data_indices = (0,)

    on_points_data_changed(mock_event)

    pd.testing.assert_series_equal(
        loader.points_layer.features["confidence"],
        original_confidence,
    )


def test_on_points_data_changed_syncs_tracks_layer(
    valid_poses_path_and_ds, loaded_data_loader, move_point
):
    """Test that dragging a point updates the corresponding Tracks layer.

    Verifies that :func:`on_points_data_changed` writes a
    moved point's new (frame, y, x) to the same row in the Tracks
    layer, and leaves every other row untouched.
    """
    filepath, ds = valid_poses_path_and_ds()
    loader = loaded_data_loader(filepath, ds)

    original_tracks_data = loader.tracks_layer.data.copy()

    move_point(
        loader,
        frame=5,
        keypoint="centroid",
        individual="id_0",
        new_y=100,
        new_x=200,
    )

    # `edited` flags exactly the dragged row; use it to partition rows
    edited = loader.points_layer.features["edited"]
    moved_index = int(np.flatnonzero(edited)[0])
    new_position = loader.points_layer.data[moved_index]

    # The dragged row is updated to the new position in the Tracks layer...
    np.testing.assert_array_equal(
        loader.tracks_layer.data[moved_index, 1:], new_position
    )
    # ...while every non-edited row is untouched.
    np.testing.assert_array_equal(
        loader.tracks_layer.data[~edited], original_tracks_data[~edited]
    )


def test_on_points_data_changed_preserves_tracks_color_by(
    valid_poses_path_and_ds, loaded_data_loader, move_point
):
    """Test that dragging a point leaves the Tracks layer's colouring intact.

    Regression test for GH issue #573: setting ``Tracks.data`` resets
    the layer's features to empty, which transiently invalidates
    ``color_by`` and triggers a spurious "Previous color_by key ...
    not present in features" warning. ``set_tracks_layer_data``
    restores ``color_by`` and the ``*_factorized`` feature right after,
    so both should be unchanged once a drag completes.
    """
    filepath, ds = valid_poses_path_and_ds()
    loader = loaded_data_loader(filepath, ds)

    color_by = loader.tracks_layer.color_by
    original_factorized = loader.tracks_layer.features[color_by].copy()

    move_point(
        loader,
        frame=5,
        keypoint="centroid",
        individual="id_0",
        new_y=100,
        new_x=200,
    )

    assert loader.tracks_layer.color_by == color_by
    np.testing.assert_array_equal(
        loader.tracks_layer.features[color_by], original_factorized
    )


def test_on_points_data_removes_tracks_layer_row(
    valid_poses_path_and_ds, loaded_data_loader, remove_point
):
    """Test that deleting a point removes the matching row from Tracks.

    Verifies that `on_points_data_changed` reacts to
    the real ``ActionType.REMOVED`` event fired by napari's own
    ``Points.remove`` by dropping the same row from the companion
    Tracks layer, leaving every other row untouched.
    """
    filepath, ds = valid_poses_path_and_ds()
    loader = loaded_data_loader(filepath, ds)

    original_tracks = loader.tracks_layer.data.copy()

    edit_idx = remove_point(
        loader, frame=5, keypoint="centroid", individual="id_0"
    )
    assert len(loader.tracks_layer.data) == len(original_tracks) - 1

    # Rows before the deleted one are untouched; rows after it have
    # shifted up by one position, as ``np.delete`` does.
    np.testing.assert_array_equal(
        loader.tracks_layer.data[:edit_idx],
        original_tracks[:edit_idx],
    )  # is everything before the deleted row identical?
    np.testing.assert_array_equal(
        loader.tracks_layer.data[edit_idx:],
        original_tracks[edit_idx + 1 :],
    )  # did everything survive after the deleted row and shifted
    # down by exactly one index to fill the gap?


@pytest.mark.parametrize(
    "sequence", ["drag_delete_drag", "delete_drag_delete"]
)
def test_on_points_data_changed_consecutive_edits(
    valid_poses_path_and_ds,
    loaded_data_loader,
    move_point,
    remove_point,
    sequence,
):
    """Test that interleaved drags and deletes keep tracks layer in sync.

    Regression test for the Points and Tracks layers falling out of
    sync after a mix of edit types in the same session. Each sequence
    touches three distinct points, so row-index shifts caused by an
    earlier deletion don't affect later lookups (both fixtures look
    points up by frame/keypoint/individual, not raw row index).
    """
    filepath, ds = valid_poses_path_and_ds()
    loader = loaded_data_loader(filepath, ds)
    n_original = len(loader.tracks_layer.data)

    point_a = {"frame": 1, "keypoint": "centroid", "individual": "id_0"}
    point_b = {"frame": 4, "keypoint": "left", "individual": "id_1"}
    point_c = {"frame": 7, "keypoint": "right", "individual": "id_0"}

    if sequence == "drag_delete_drag":
        move_point(loader, **point_a, new_y=111, new_x=222)
        remove_point(loader, **point_b)
        move_point(loader, **point_c, new_y=333, new_x=444)
        last_moved, new_y, new_x = point_c, 333, 444
        n_expected = n_original - 1
    else:
        remove_point(loader, **point_a)
        move_point(loader, **point_b, new_y=111, new_x=222)
        remove_point(loader, **point_c)
        last_moved, new_y, new_x = point_b, 111, 222
        n_expected = n_original - 2

    assert len(loader.points_layer.data) == n_expected
    assert len(loader.tracks_layer.data) == n_expected

    live_features = loader.points_layer.features
    idx = int(
        np.flatnonzero(
            (live_features["time"] == last_moved["frame"])
            & (live_features["keypoint"] == last_moved["keypoint"])
            & (live_features["individual"] == last_moved["individual"])
        )[0]
    )
    np.testing.assert_array_equal(
        loader.tracks_layer.data[idx, 1:],
        [last_moved["frame"], new_y, new_x],
    )


def test_update_points_layers_editable_toggles_with_axis_order(
    valid_poses_path_and_ds, loaded_data_loader
):
    """Test that ``editable`` follows whether frame is the sliced axis.

    Rolling the displayed axes, or switching to a 3D view, means a
    point drag could touch a different frame (see
    ``frame_axis_is_sliced``), so the Points layer should
    become non-editable; restoring the default order/2D view should
    make it editable again.
    """
    filepath, ds = valid_poses_path_and_ds()
    loader = loaded_data_loader(filepath, ds)

    assert loader.points_layer.editable

    # Roll the axes so frame is no longer the sliced axis.
    loader.viewer.dims.order = (1, 0, 2)
    assert not loader.points_layer.editable

    # Restore the default order.
    loader.viewer.dims.order = (0, 1, 2)
    assert loader.points_layer.editable

    # Switch to a 3D view.
    loader.viewer.dims.ndisplay = 3
    assert not loader.points_layer.editable

    # Back to the default 2D view.
    loader.viewer.dims.ndisplay = 2
    assert loader.points_layer.editable


def test_on_points_data_changed_second_drag_extends_edited(
    valid_poses_path_and_ds, loaded_data_loader
):
    """Test that a second, multi-point drag extends the ``edited`` feature.

    The first drag creates the ``edited`` column. The second drag moves
    two points at once, as napari does for a multi-point selection,
    updating the existing ``edited`` column and covering multi-point
    drags in the same test. Also checks that dragged points'
    marker symbol is changed to "ring", while untouched points keep the
    default "disc" symbol.
    """
    filepath, ds = valid_poses_path_and_ds()
    loader = loaded_data_loader(filepath, ds)

    def drag(indices):
        mock_event = Mock()
        mock_event.source = loader.points_layer
        mock_event.action = ActionType.CHANGED
        mock_event.data_indices = indices
        on_points_data_changed(mock_event)

    # First drag: creates `edited`, one point moved
    drag((0,))
    assert loader.points_layer.features["edited"][0]
    assert loader.points_layer.symbol[0] == "ring"

    # Second drag: updates the existing `edited`, moving two points
    # (1, 2) at once in a single event
    drag((1, 2))

    edited = loader.points_layer.features["edited"]
    confidence = loader.points_layer.features["confidence"]
    symbol = loader.points_layer.symbol
    assert edited[[0, 1, 2]].all()  # all dragged points flagged
    assert not edited[3:].any()  # untouched points stay False
    assert np.isnan(confidence[[0, 1, 2]]).all()  # confidence set to NaN
    assert not np.isnan(confidence[3:]).any()  # untouched points untouched
    assert (symbol[[0, 1, 2]] == "ring").all()  # all dragged points ringed
    assert (symbol[3:] == "disc").all()  # untouched points stay disc


def test_add_points_layer_shows_edited_symbol_for_previously_edited_points(
    valid_poses_dataset, tmp_path, make_napari_viewer_proxy
):
    """Test that points already flagged as ``edited`` when a dataset is
    loaded are shown with the "ring" marker symbol immediately, without
    requiring a fresh drag in this session.
    """
    ds = valid_poses_dataset
    ds.attrs["source_software"] = "movement"
    ds["edited"] = xr.full_like(ds["confidence"], False, dtype=bool)
    ds["edited"].loc[
        {"individual": "id_0", "keypoint": "centroid", "time": 0}
    ] = True

    file_path = tmp_path / "ds_with_edited.nc"
    ds.to_netcdf(file_path)

    loader = DataLoader(make_napari_viewer_proxy())
    loader.file_path_edit.setText(str(file_path))
    loader.source_software_combo.setCurrentText("movement")
    loader._on_load_clicked()

    edited = loader.points_layer.features["edited"]
    symbol = loader.points_layer.symbol
    assert (symbol[edited] == "ring").all()
    assert (symbol[~edited] == "disc").all()


@pytest.mark.parametrize(
    "dataset, n_nan",
    [
        # id_0: 3 centroid, 1 left and 10 right positions
        ("valid_poses_dataset_with_nan", 14),
        # id_0 is missing at 3 frames
        ("valid_bboxes_dataset_with_nan", 3),
    ],
    ids=["poses", "bboxes"],
)
def test_make_layers(dataset, n_nan, request):
    """Build every layer that loading a dataset adds without a viewer.

    Rows with NaN positions are dropped from all layers, the Points
    layer is recognised as a movement layer, boxes are built for bboxes
    only, and edits can be reset for poses only.
    """
    ds = request.getfixturevalue(dataset)
    is_bbox = ds.attrs["ds_type"] == "bboxes"
    data, bboxes, features = ds_to_napari_layers(ds)
    loaded = LoadedData(data, features)

    tracks = _make_tracks_layer("file.csv", loaded)
    points = _make_points_layer("file.csv", loaded, tracks)
    layers = {"points": points, "tracks": tracks}
    assert (bboxes is not None) == is_bbox
    if is_bbox:
        layers["boxes"] = _make_boxes_layer("file.csv", loaded, bboxes)
        assert isinstance(layers["boxes"], Shapes)
        # Boxes are colored by individual codes, computed over the whole
        # loaded table, with object dtype so napari treats them as categories
        codes, _ = pd.factorize(features["individual"])
        pd.testing.assert_series_equal(
            layers["boxes"].features["individual_factorized"],
            pd.Series(
                codes[~loaded.position_is_nan],
                dtype=object,
                name="individual_factorized",
            ),
            check_index=False,
        )

    for kind, layer in layers.items():
        assert layer.name == f"{kind}: file.csv"
        assert len(layer.data) == len(data) - n_nan
        assert layer.metadata[MAX_FRAME_IDX_KEY] == ds.sizes["time"] - 1
    assert is_movement_points_layer(points)
    assert hasattr(points.events, "edits_reset") == (not is_bbox)
