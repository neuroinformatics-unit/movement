"""Test the callbacks in ``movement.napari.layer_wiring``.

Layer and viewer callbacks should remain active independently of the
``DataLoader`` widget lifetime, keeping the Points and Tracks layers in
sync after the movement panel is closed. These tests verify
that expectation, and that the viewer callbacks themselves behave.
"""

import gc
import weakref
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from napari.components.dims import RangeTuple
from napari.layers import Tracks
from napari.layers.base import ActionType
from qtpy.QtCore import QCoreApplication, QEvent

from movement.napari.layer_wiring import (
    MAX_FRAME_IDX_KEY,
    MOVEMENT_LAYER_KEY,
    connect_viewer_callbacks,
    on_points_data_changed,
    set_point_symbol_by_edited,
    update_frame_slider_range,
)
from movement.napari.loader_widgets import DataLoader
from movement.napari.meta_widget import MovementMetaWidget


@pytest.fixture
def orphan_viewer_and_layers(valid_poses_path_and_ds, loaded_data_loader):
    """Return viewer and layers of a loaded dataset whose widget is gc-ed."""
    # Get loader widget
    loader = loaded_data_loader(*valid_poses_path_and_ds())
    points_layer = loader.viewer.layers.selection.active
    tracks_layer = points_layer.metadata[MOVEMENT_LAYER_KEY].tracks_layer

    # Get weak reference to loader widget
    loader_ref = weakref.ref(loader)

    viewer = loader.viewer

    # Delete widget and run garbage collection, as the
    # napari GUI eventually does after the movement panel is closed.
    del loader
    gc.collect()

    # Check there are no strong references to the loader anymore
    assert loader_ref() is None, "DataLoader was not garbage collected"

    return viewer, points_layer, tracks_layer


def simulate_point_drag(points_layer, edit_idx, new_position):
    """Move a point and emit the event napari emits after a drag."""
    points_layer.data[edit_idx, 1:] = new_position
    points_layer.events.data(
        value=points_layer.data,
        action=ActionType.CHANGED,
        data_indices=(edit_idx,),
        vertex_indices=((),),
    )


def test_point_edit_syncs_tracks_layer_after_widget_closed(
    orphan_viewer_and_layers,
):
    """Test that dragging a point updates the Tracks layer if widget gc-ed."""
    # Get layers of a loader widget that has been garbage-collected
    _, points_layer, tracks_layer = orphan_viewer_and_layers

    # Simulate point dragging
    edit_idx = 5
    edit_array = [100, 200]
    simulate_point_drag(points_layer, edit_idx, edit_array)

    # Check the edited boolean for the dragged point
    assert points_layer.features["edited"][edit_idx]

    # Check the tracks layer holds the edited coordinates
    np.testing.assert_array_equal(tracks_layer.data[edit_idx, 2:], edit_array)


def test_point_removal_syncs_tracks_layer_after_widget_closed(
    orphan_viewer_and_layers,
):
    """Test that deleting a point removes Tracks layer row if widget gc-ed."""
    # Get layers of a loader widget that has been garbage-collected
    _, points_layer, tracks_layer = orphan_viewer_and_layers

    # Get tracks layer prior state
    removed_idx = 5
    n_rows = tracks_layer.data.shape[0]
    expected_next_row = tracks_layer.data[removed_idx + 1].copy()

    # Delete the point, as napari's delete tool does
    points_layer.remove([removed_idx])

    # Check tracks layer data has one less row
    assert tracks_layer.data.shape[0] == n_rows - 1

    # Check the data at the removed index has moved one row
    np.testing.assert_array_equal(
        tracks_layer.data[removed_idx], expected_next_row
    )


def _assert_tracks_match_points(points_layer, tracks_layer):
    """Check the Tracks layer holds the Points layer's (frame, y, x) rows."""
    assert sorted(map(tuple, tracks_layer.data[:, 1:])) == sorted(
        map(tuple, points_layer.data)
    )


def test_added_point_syncs_tracks_layer(orphan_viewer_and_layers):
    """Test that adding a point, then dragging and deleting it, keeps the
    Tracks layer in sync with the Points layer.
    """
    _, points_layer, tracks_layer = orphan_viewer_and_layers
    # Delete a point, then add it back at the same frame, with the
    # identity of the previous point on the same track
    removed_idx = 5
    frame = points_layer.data[removed_idx, 0]
    track_id = tracks_layer.data[removed_idx, 0]
    points_layer.remove([removed_idx])
    points_layer.selected_data = {removed_idx - 1}
    points_layer.add([[frame, 10.0, 20.0]])
    _assert_tracks_match_points(points_layer, tracks_layer)
    # The added point joins its track
    is_added = (tracks_layer.data[:, 1] == frame) & (
        tracks_layer.data[:, 2:] == [10.0, 20.0]
    ).all(axis=1)
    assert tracks_layer.data[is_added, 0].tolist() == [track_id]

    added_idx = len(points_layer.data) - 1
    simulate_point_drag(points_layer, added_idx, [30.0, 40.0])
    _assert_tracks_match_points(points_layer, tracks_layer)

    points_layer.remove([added_idx])
    _assert_tracks_match_points(points_layer, tracks_layer)


def test_rolling_axes_disables_editing_after_widget_closed(
    orphan_viewer_and_layers,
):
    """Test that rolling the axes still disables point editing."""
    # Check points layer is editable after widget is gc-ed
    viewer, points_layer, _ = orphan_viewer_and_layers
    assert points_layer.editable

    # Change order of dimensions in viewer
    # and corresponding change in points layer
    viewer.dims.order = (1, 0, 2)
    assert not points_layer.editable

    viewer.dims.order = (0, 1, 2)
    assert points_layer.editable


def test_3d_view_disables_editing_after_widget_closed(
    orphan_viewer_and_layers,
):
    """Test that switching to a 3D view still disables point editing.

    ``connect_viewer_callbacks`` wires ``update_points_layers_editable``
    to the ``ndisplay`` event as well as to ``order``.
    """
    # Check points layer is editable after widget is gc-ed
    viewer, points_layer, _ = orphan_viewer_and_layers
    assert points_layer.editable

    # Switch to a 3D view, where a drag could move a point to another frame
    viewer.dims.ndisplay = 3
    assert not points_layer.editable

    # Back to the default 2D view
    viewer.dims.ndisplay = 2
    assert points_layer.editable


def test_layer_wiring_survives_closing_metawidget(
    make_napari_viewer_proxy,
    valid_poses_path_and_ds,
    loaded_data_loader,
):
    """Test the layer wiring survives closing the movement panel.

    Unlike the tests above, which drop the ``DataLoader`` directly, this
    exercises the teardown path the napari GUI actually takes: clicking
    the panel's "x" calls ``QtViewerDockWidget.destroyOnClose``, which
    calls ``viewer.window.remove_dock_widget``.
    """
    # Instantiate and dock meta-widget
    viewer = make_napari_viewer_proxy()
    meta_widget = MovementMetaWidget(viewer)
    dock_widget = viewer.window.add_dock_widget(meta_widget, name="movement")

    # Get loader in meta_widget with data loaded
    loader = loaded_data_loader(
        *valid_poses_path_and_ds(),
        loader=meta_widget.findChild(DataLoader),
    )
    points_layer = loader.viewer.layers.selection.active
    tracks_layer = points_layer.metadata[MOVEMENT_LAYER_KEY].tracks_layer

    # Get weak reference to the loader widget
    loader_ref = weakref.ref(loader)

    # Close the movement panel, as clicking its "x" does
    viewer.window.remove_dock_widget(dock_widget)
    del meta_widget, dock_widget, loader

    # `remove_dock_widget` deletes the dock widget with `deleteLater`,
    # which only runs once Qt processes events. Run it now: since
    # PyQt6 6.12 the dock widget holds on to the meta-widget until
    # it is deleted.
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    # Ensure the loader is gc-ed before asserting
    # (`remove_dock_widget` re-parents the meta-widget to None,
    # so the loader is reclaimed by ordinary Python gc once the
    # last reference to it is dropped).
    gc.collect()
    assert loader_ref() is None, "DataLoader was not garbage collected"

    # Check a point drag still syncs the Tracks layer
    edit_idx = 5
    edit_array = [100, 200]
    simulate_point_drag(points_layer, edit_idx, edit_array)

    assert points_layer.features["edited"][edit_idx]
    np.testing.assert_array_equal(tracks_layer.data[edit_idx, 2:], edit_array)


def test_connect_viewer_callbacks_twice_does_not_duplicate(
    headless_napari_viewer,
):
    """Test that wiring a viewer twice does not duplicate the callbacks."""
    # Wire the viewer callbacks once
    viewer = headless_napari_viewer
    connect_viewer_callbacks(viewer)

    # Count callbacks linked to the viewer, for each of the four events
    # `connect_viewer_callbacks` wires: layers "inserted" and "removed",
    # and dimensions "order" and "ndisplay".
    emitters = [
        viewer.layers.events.inserted,
        viewer.layers.events.removed,
        viewer.dims.events.order,
        viewer.dims.events.ndisplay,
    ]
    n_callbacks_per_emitter = [len(emitter.callbacks) for emitter in emitters]

    # Connect the callbacks to the viewer again
    connect_viewer_callbacks(viewer)

    # The number of callbacks should not increase
    assert [
        len(emitter.callbacks) for emitter in emitters
    ] == n_callbacks_per_emitter


# ---- update_frame_slider_range ------------------------------------------
# We ensure movement layers get their full frame span back, even if there are
# frames with all nan data. Layers movement did not create should keep the
# range napari sets.


# The movement layers below all span 100 frames (indices 0 to 99);
# what differs between tests is how many leading or trailing frames
# NaN-trimming dropped.
N_FRAMES = 100


def get_viewer_with_trimmed_points(
    viewer, first_frame_w_data, last_frame_w_data=None
):
    """Get a napari viewer with a movement-like NaN-trimmed Points layer.

    The layer holds points for ``first_frame_w_data..last_frame_w_data`` only,
    assuming the remaining leading or trailing frames are all-NaN and dropped.

    It declares the true last frame index (``N_FRAMES - 1``) in its metadata
    the way ``DataLoader`` does.
    """
    if last_frame_w_data is None:
        last_frame_w_data = N_FRAMES - 1

    frames = np.arange(first_frame_w_data, last_frame_w_data + 1)

    return viewer.add_points(
        # one point per frame, with columns (frame, y, x)
        np.column_stack((frames, np.full((frames.size, 2), 10.0))),
        metadata={MAX_FRAME_IDX_KEY: N_FRAMES - 1},
    )


@pytest.mark.parametrize(
    "first_frame_w_data, last_frame_w_data",
    [
        pytest.param(
            51,
            N_FRAMES - 1,
            id="leading_nans",
        ),
        pytest.param(
            0,
            49,
            id="trailing_nans",
        ),
    ],
)
def test_frame_slider_range_covers_nan_trimmed_frames(
    headless_napari_viewer,
    first_frame_w_data,
    last_frame_w_data,
):
    """Test frame slider update on a movement layer with all-NaN frames."""
    # The layer holds data for first_frame_w_data..last_frame_w_data only,
    # the remaining leading or trailing frames were dropped as all-NaN
    get_viewer_with_trimmed_points(
        headless_napari_viewer,
        first_frame_w_data,
        last_frame_w_data,
    )

    # check napari only sees the trimmed extent
    assert headless_napari_viewer.dims.range[0] == RangeTuple(
        first_frame_w_data, last_frame_w_data, 1.0
    )

    # call frame slider update
    update_frame_slider_range(headless_napari_viewer)

    # check the dropped frames are added back
    assert headless_napari_viewer.dims.range[0] == RangeTuple(
        0.0, N_FRAMES - 1, 1.0
    )


@pytest.mark.parametrize(
    "n_frames_video, expected_frame_range",
    [
        pytest.param(
            200,
            RangeTuple(0.0, 199.0, 1.0),  # matches video range
            id="video_longer_than_data",
        ),
        pytest.param(
            70,
            RangeTuple(0.0, N_FRAMES - 1, 1.0),  # matches movement data range
            id="video_shorter_than_data",
        ),
    ],
)
def test_frame_slider_range_w_non_movement_layers(
    headless_napari_viewer, n_frames_video, expected_frame_range
):
    """Test the frame slider with a non-movement layer of different lengths."""
    # Get a viewer with movement data spanning frame indices 20 to 49.
    # Full span is 0 to 99.
    get_viewer_with_trimmed_points(
        headless_napari_viewer,
        first_frame_w_data=20,
        last_frame_w_data=49,
    )

    # Add an Image layer with a mock video
    headless_napari_viewer.add_image(np.zeros((n_frames_video, 8, 8)))

    # Update the frame slider
    update_frame_slider_range(headless_napari_viewer)

    # The viewer range should match the largest span
    assert headless_napari_viewer.dims.range[0] == expected_frame_range


def test_frame_slider_range_ignores_row_count(headless_napari_viewer, rng):
    """Test that frame slider is not triggered by row count in layer data."""
    # A movement layer with data spanning all frames
    get_viewer_with_trimmed_points(
        headless_napari_viewer, first_frame_w_data=0
    )

    # Add a layer with 500 points, all of them in frame 0;
    # the 500 rows in this array should not trigger a frame range update
    headless_napari_viewer.add_points(
        np.column_stack((np.zeros(500), rng.random((500, 2))))
    )

    # Trigger frame slider update
    update_frame_slider_range(headless_napari_viewer)

    # The frame range should span the movement data only
    assert headless_napari_viewer.dims.range[0] == RangeTuple(
        0.0, N_FRAMES - 1, 1.0
    )


def test_set_point_symbol_by_edited_no_edited_feature_is_noop(
    valid_poses_path_and_ds, loaded_points_layer
):
    """Test that ``_set_point_symbol_by_edited`` leaves symbols unchanged
    when the layer has no ``edited`` feature yet (nothing dragged so far).
    """
    filepath, ds = valid_poses_path_and_ds()
    points_layer = loaded_points_layer(filepath, ds)

    original_symbol = points_layer.symbol.copy()
    set_point_symbol_by_edited(points_layer)

    np.testing.assert_array_equal(points_layer.symbol, original_symbol)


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
    action_type, valid_poses_path_and_ds, loaded_points_layer
):
    """Test that only a completed drag changes confidence.

    Verifies that :func:`on_points_data_changed` leaves
    ``confidence`` untouched for ``ADDED`` (which only resyncs the
    Tracks layer) and for the in-progress actions ``ADDING``,
    ``REMOVING`` and ``CHANGING``. Completed drags
    (``ActionType.CHANGED``) are covered elsewhere.
    """
    filepath, ds_loaded = valid_poses_path_and_ds()
    points_layer = loaded_points_layer(filepath, ds_loaded)

    original_confidence = points_layer.features["confidence"].copy()

    mock_event = Mock()
    mock_event.source = points_layer
    mock_event.action = action_type
    mock_event.data_indices = (0,)

    on_points_data_changed(mock_event)

    pd.testing.assert_series_equal(
        points_layer.features["confidence"],
        original_confidence,
    )


def test_on_points_data_changed_syncs_tracks_layer(
    valid_poses_path_and_ds, loaded_points_layer, move_point
):
    """Test that dragging a point updates the corresponding Tracks layer.

    Verifies that :func:`on_points_data_changed` writes a
    moved point's new (frame, y, x) to the same row in the Tracks
    layer, and leaves every other row untouched.
    """
    filepath, ds = valid_poses_path_and_ds()
    points_layer = loaded_points_layer(filepath, ds)
    tracks_layer = points_layer.metadata[MOVEMENT_LAYER_KEY].tracks_layer

    original_tracks_data = tracks_layer.data.copy()

    move_point(
        points_layer,
        frame=5,
        keypoint="centroid",
        individual="id_0",
        new_y=100,
        new_x=200,
    )

    # `edited` flags exactly the dragged row; use it to partition rows
    edited = points_layer.features["edited"]
    moved_index = int(np.flatnonzero(edited)[0])
    new_position = points_layer.data[moved_index]

    # The dragged row is updated to the new position in the Tracks layer...
    np.testing.assert_array_equal(
        tracks_layer.data[moved_index, 1:], new_position
    )
    # ...while every non-edited row is untouched.
    np.testing.assert_array_equal(
        tracks_layer.data[~edited], original_tracks_data[~edited]
    )


def test_on_points_data_changed_preserves_tracks_color_by(
    valid_poses_path_and_ds, loaded_points_layer, move_point
):
    """Test that dragging a point leaves the Tracks layer's colouring intact.

    Regression test for GH issue #573: setting ``Tracks.data`` resets
    the layer's features to empty, which transiently invalidates
    ``color_by`` and triggers a spurious "Previous color_by key ...
    not present in features" warning. ``sync_tracks_layer``
    restores ``color_by`` and the ``*_factorized`` feature right after,
    so both should be unchanged once a drag completes.
    """
    filepath, ds = valid_poses_path_and_ds()
    points_layer = loaded_points_layer(filepath, ds)
    tracks_layer = points_layer.metadata[MOVEMENT_LAYER_KEY].tracks_layer

    color_by = tracks_layer.color_by
    original_factorized = tracks_layer.features[color_by].copy()

    move_point(
        points_layer,
        frame=5,
        keypoint="centroid",
        individual="id_0",
        new_y=100,
        new_x=200,
    )

    assert tracks_layer.color_by == color_by
    np.testing.assert_array_equal(
        tracks_layer.features[color_by], original_factorized
    )


def test_on_points_data_removes_tracks_layer_row(
    valid_poses_path_and_ds, loaded_points_layer, remove_point
):
    """Test that deleting a point removes the matching row from Tracks.

    Verifies that `on_points_data_changed` reacts to
    the real ``ActionType.REMOVED`` event fired by napari's own
    ``Points.remove`` by dropping the same row from the companion
    Tracks layer, leaving every other row untouched.
    """
    filepath, ds = valid_poses_path_and_ds()
    points_layer = loaded_points_layer(filepath, ds)
    tracks_layer = points_layer.metadata[MOVEMENT_LAYER_KEY].tracks_layer

    original_tracks = tracks_layer.data.copy()

    edit_idx = remove_point(
        points_layer, frame=5, keypoint="centroid", individual="id_0"
    )
    assert len(tracks_layer.data) == len(original_tracks) - 1

    # Rows before the deleted one are untouched; rows after it have
    # shifted up by one position, as ``np.delete`` does.
    np.testing.assert_array_equal(
        tracks_layer.data[:edit_idx],
        original_tracks[:edit_idx],
    )  # is everything before the deleted row identical?
    np.testing.assert_array_equal(
        tracks_layer.data[edit_idx:],
        original_tracks[edit_idx + 1 :],
    )  # did everything survive after the deleted row and shifted
    # down by exactly one index to fill the gap?


@pytest.mark.parametrize(
    "sequence", ["drag_delete_drag", "delete_drag_delete"]
)
def test_on_points_data_changed_consecutive_edits(
    valid_poses_path_and_ds,
    loaded_points_layer,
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
    points_layer = loaded_points_layer(filepath, ds)
    tracks_layer = points_layer.metadata[MOVEMENT_LAYER_KEY].tracks_layer
    n_original = len(tracks_layer.data)

    point_a = {"frame": 1, "keypoint": "centroid", "individual": "id_0"}
    point_b = {"frame": 4, "keypoint": "left", "individual": "id_1"}
    point_c = {"frame": 7, "keypoint": "right", "individual": "id_0"}

    if sequence == "drag_delete_drag":
        move_point(points_layer, **point_a, new_y=111, new_x=222)
        remove_point(points_layer, **point_b)
        move_point(points_layer, **point_c, new_y=333, new_x=444)
        last_moved, new_y, new_x = point_c, 333, 444
        n_expected = n_original - 1
    else:
        remove_point(points_layer, **point_a)
        move_point(points_layer, **point_b, new_y=111, new_x=222)
        remove_point(points_layer, **point_c)
        last_moved, new_y, new_x = point_b, 111, 222
        n_expected = n_original - 2

    assert len(points_layer.data) == n_expected
    assert len(tracks_layer.data) == n_expected

    live_features = points_layer.features
    idx = int(
        np.flatnonzero(
            (live_features["time"] == last_moved["frame"])
            & (live_features["keypoint"] == last_moved["keypoint"])
            & (live_features["individual"] == last_moved["individual"])
        )[0]
    )
    np.testing.assert_array_equal(
        tracks_layer.data[idx, 1:],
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
    points_layer = loader.viewer.layers.selection.active

    assert points_layer.editable

    # Roll the axes so frame is no longer the sliced axis.
    loader.viewer.dims.order = (1, 0, 2)
    assert not points_layer.editable

    # Restore the default order.
    loader.viewer.dims.order = (0, 1, 2)
    assert points_layer.editable

    # Switch to a 3D view.
    loader.viewer.dims.ndisplay = 3
    assert not points_layer.editable

    # Back to the default 2D view.
    loader.viewer.dims.ndisplay = 2
    assert points_layer.editable


def test_on_points_data_changed_second_drag_extends_edited(
    valid_poses_path_and_ds, loaded_points_layer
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
    points_layer = loaded_points_layer(filepath, ds)

    def drag(indices):
        mock_event = Mock()
        mock_event.source = points_layer
        mock_event.action = ActionType.CHANGED
        mock_event.data_indices = indices
        on_points_data_changed(mock_event)

    # First drag: creates `edited`, one point moved
    drag((0,))
    assert points_layer.features["edited"][0]
    assert points_layer.symbol[0] == "ring"

    # Second drag: updates the existing `edited`, moving two points
    # (1, 2) at once in a single event
    drag((1, 2))

    edited = points_layer.features["edited"]
    confidence = points_layer.features["confidence"]
    symbol = points_layer.symbol
    assert edited[[0, 1, 2]].all()  # all dragged points flagged
    assert not edited[3:].any()  # untouched points stay False
    assert np.isnan(confidence[[0, 1, 2]]).all()  # confidence set to NaN
    assert not np.isnan(confidence[3:]).any()  # untouched points untouched
    assert (symbol[[0, 1, 2]] == "ring").all()  # all dragged points ringed
    assert (symbol[3:] == "disc").all()  # untouched points stay disc
