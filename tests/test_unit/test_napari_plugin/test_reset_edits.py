"""Reset dragged and deleted pose points to their loaded state."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from napari.components import ViewerModel
from napari.layers import Points, Tracks
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QApplication, QMessageBox

from movement.napari import layer_wiring as wiring
from movement.napari.convert import LoadedData, napari_layers_to_ds
from movement.napari.edit_timeline_widget import (
    EditControlsWidget,
    EditTimelineWidget,
)
from movement.napari.loader_widgets import DataLoader
from movement.napari.meta_widget import MovementMetaWidget


@pytest.fixture
def loaded_poses_layers():
    """Create two tracks with two frames and their loaded state."""
    viewer = ViewerModel()
    data = np.array(
        [[0, 0, 1, 2], [0, 1, 3, 4], [1, 0, 5, 6], [1, 1, 7, 8]], dtype=float
    )
    features = {
        "confidence": np.array([0.1, 0.2, 0.3, 0.4]),
        "individual": np.array(["a", "a", "b", "b"]),
        "time": data[:, 1].copy(),
        "edited": np.array([True, False, False, False]),
    }
    loaded_features = pd.DataFrame(features)
    tracks = Tracks(data.copy(), features=features)
    points = Points(
        data[:, 1:].copy(),
        features=features,
        metadata={
            wiring.MOVEMENT_LAYER_KEY: wiring.MovementLayerState(
                LoadedData(data.copy(), loaded_features), tracks
            ),
        },
    )
    wiring.add_edits_reset_event(points)
    viewer.add_layer(points)
    viewer.add_layer(tracks)
    wiring.set_point_symbol_by_edited(points)
    points.events.data.connect(wiring.on_points_data_changed)
    return points, tracks, data, features, viewer


@pytest.mark.parametrize(
    "frame, expected_tracks, expected_edited",
    [
        pytest.param(
            None,
            [[0, 0, 1, 2], [0, 1, 3, 4], [1, 0, 5, 6], [1, 1, 7, 8]],
            [True, False, False, False],
            id="all-frames",
        ),
        pytest.param(
            0,
            [[0, 0, 1, 2], [0, 1, 100, 200], [1, 0, 5, 6], [1, 1, 7, 8]],
            [True, True, False, False],
            id="first-frame",
        ),
        pytest.param(
            1,
            [[0, 1, 3, 4], [1, 1, 7, 8]],
            [False, False],
            id="second-frame",
        ),
    ],
)
def test_reset_restores_deleted_points_and_keeps_other_edits(
    loaded_poses_layers, frame, expected_tracks, expected_edited
):
    """Restore the selected frame without undoing another frame's edits."""
    points, tracks, original, features, viewer = loaded_poses_layers
    points.data[1, 1:] = [100, 200]
    points.events.data(action="changed", data_indices=(1,))
    points.remove([0, 2])
    wiring.reset_edits(points, frame=frame)
    np.testing.assert_array_equal(tracks.data, expected_tracks)
    np.testing.assert_array_equal(
        tracks.features["track_id"], np.asarray(expected_tracks)[:, 0]
    )
    np.testing.assert_array_equal(
        points.data, np.asarray(expected_tracks)[:, 1:]
    )
    np.testing.assert_array_equal(points.features["edited"], expected_edited)
    expected = points.data.copy()
    wiring.reset_edits(points, frame=frame)
    np.testing.assert_array_equal(points.data, expected)


@pytest.mark.parametrize("frame", [None, 2])
def test_reset_skips_missing_loaded_positions(loaded_poses_layers, frame):
    """An originally missing point must stay absent after reset."""
    points, tracks, original, features, viewer = loaded_poses_layers
    state = points.metadata[wiring.MOVEMENT_LAYER_KEY]
    loaded_features = state.loaded.features
    loaded_positions = np.vstack([original, [1, 2, np.nan, np.nan]])
    points.metadata[wiring.MOVEMENT_LAYER_KEY] = dataclasses.replace(
        state,
        loaded=LoadedData(
            loaded_positions.copy(),
            pd.concat(
                [
                    loaded_features,
                    loaded_features.iloc[[-1]],
                ],
                ignore_index=True,
            ),
        ),
    )
    wiring.reset_edits(points, frame=frame)
    np.testing.assert_array_equal(tracks.data, original)
    np.testing.assert_array_equal(
        points.metadata[wiring.MOVEMENT_LAYER_KEY].loaded.data,
        loaded_positions,
    )
    assert "position_is_nan" not in points.features


@pytest.mark.parametrize("frame", [None, 1])
def test_reset_emits_edits_reset_event(loaded_poses_layers, frame):
    """Reset notifies via ``edits_reset``, not as a data change."""
    points = loaded_poses_layers[0]
    data_events, reset_events = [], []
    points.events.data.connect(data_events.append)
    # napari clears event.source after emission, so record it here
    points.events.edits_reset.connect(
        lambda e: reset_events.append((e.source, e.frame))
    )
    wiring.reset_edits(points, frame=frame)
    assert data_events == []
    assert reset_events == [(points, frame)]


def test_reset_all_restores_loaded_features_and_symbols(loaded_poses_layers):
    """Keep edits that were already in the loaded file, including styling."""
    points, tracks, original, features, viewer = loaded_poses_layers
    symbols = points.symbol.copy()
    points.remove([0, 1, 2])
    wiring.reset_edits(points)
    np.testing.assert_array_equal(tracks.data, original)
    for key, values in features.items():
        np.testing.assert_array_equal(points.features[key], values)
    np.testing.assert_array_equal(points.symbol, symbols)


def test_reset_controls_and_timeline(loaded_poses_layers, qtbot, monkeypatch):
    """Buttons restore points and refresh timeline flags without OpenGL."""
    points, tracks, original, features, viewer = loaded_poses_layers
    monkeypatch.setattr(
        EditControlsWidget, "_confirm_reset_all", lambda self: True
    )
    controls = EditControlsWidget(napari_viewer=viewer)
    timeline = EditTimelineWidget(viewer)
    qtbot.addWidget(controls)
    qtbot.addWidget(timeline)
    assert controls.reset_frame_button.isEnabled()
    assert controls.reset_all_button.isEnabled()
    viewer.dims.order = (1, 0, 2)
    qtbot.waitUntil(lambda: not controls.reset_frame_button.isEnabled())
    assert controls.reset_all_button.isEnabled()
    viewer.dims.order = (0, 1, 2)
    qtbot.waitUntil(controls.reset_frame_button.isEnabled)
    points.data[1, 1:] = [100, 200]
    points.events.data(action="changed", data_indices=(1,))
    points.remove([2])
    viewer.dims.set_current_step(0, 1)
    controls.reset_frame_button.click()
    np.testing.assert_array_equal(tracks.data[1], original[1])
    assert len(points.data) == 3
    controls.reset_all_button.click()
    np.testing.assert_array_equal(tracks.data, original)
    np.testing.assert_array_equal(timeline._edited_frames, [0])
    assert wiring.removed_points(points)[0].size == 0
    viewer.layers.remove(tracks)
    qtbot.waitUntil(lambda: not controls.reset_all_button.isEnabled())


def test_reset_inactive_pose_keeps_active_timeline(loaded_poses_layers, qtbot):
    """Resetting another pose layer does not change the displayed timeline."""
    points, _, original, features, viewer = loaded_poses_layers
    timeline = EditTimelineWidget(viewer)
    qtbot.addWidget(timeline)
    other = Points(
        original[:, 1:].copy(),
        features={key: values.copy() for key, values in features.items()},
        metadata={
            wiring.MOVEMENT_LAYER_KEY: wiring.MovementLayerState(
                LoadedData(
                    original.copy(),
                    points.metadata[
                        wiring.MOVEMENT_LAYER_KEY
                    ].loaded.features.copy(),
                ),
                # No companion Tracks layer: this layer is never reset
                tracks_layer=None,
            ),
            wiring.MAX_FRAME_IDX_KEY: 1,
        },
    )
    wiring.add_edits_reset_event(other)
    viewer.add_layer(other)
    viewer.layers.selection.active = other
    other.remove([3])
    assert timeline.active_layer is other
    # frame 0 was edited at load, frame 1 has the point just removed
    qtbot.waitUntil(lambda: list(timeline._edited_frames) == [0, 1])

    wiring.reset_edits(points)

    assert timeline.active_layer is other
    np.testing.assert_array_equal(timeline._edited_frames, [0, 1])


def test_reset_controls_without_loaded_pose(qtbot):
    """Reset is unavailable for unrelated points or an empty viewer."""
    viewer = ViewerModel()
    controls = EditControlsWidget(napari_viewer=viewer)
    qtbot.addWidget(controls)
    assert not controls.reset_all_button.isEnabled()
    viewer.add_points([[0, 1, 2]])
    controls._update_reset_enabled()
    assert not controls.reset_frame_button.isEnabled()
    assert not controls.reset_all_button.isEnabled()


@pytest.mark.parametrize(
    "button_text, reset_expected",
    [
        pytest.param("Reset all frames", True, id="confirm"),
        pytest.param("Cancel", False, id="cancel"),
    ],
)
def test_reset_all_requires_confirmation(
    loaded_poses_layers, qtbot, button_text, reset_expected
):
    """Only explicit confirmation restores points; cancel keeps edits."""
    points, tracks, original, features, viewer = loaded_poses_layers
    controls = EditControlsWidget(napari_viewer=viewer)
    qtbot.addWidget(controls)
    points.remove([0])
    edited = tracks.data.copy()
    shown = {}

    def answer_dialog():
        box = QApplication.activeModalWidget()
        assert isinstance(box, QMessageBox)
        shown["default"] = box.defaultButton().text()
        (button,) = [
            b
            for b in box.buttons()
            if b.text().replace("&", "") == button_text
        ]
        button.click()

    QTimer.singleShot(0, answer_dialog)
    controls.reset_all_button.click()
    assert shown["default"].replace("&", "") == "Cancel"
    expected = original if reset_expected else edited
    np.testing.assert_array_equal(tracks.data, expected)


def test_loaded_state_roundtrip(
    valid_poses_path_and_ds,
    loaded_data_loader,
    move_point,
    remove_point,
):
    """Resetting all edits restores the loaded state on export,
    including originally missing points.
    """
    path, ds = valid_poses_path_and_ds(
        nan_location={
            "time": "start",
            "keypoint": "centroid",
            "individual": "id_0",
        }
    )
    loader = loaded_data_loader(path, ds)
    points = loader.points_layer

    def to_ds():
        return napari_layers_to_ds(
            points.data,
            points.features,
            points.metadata[wiring.MOVEMENT_LAYER_KEY].loaded,
        )

    loaded = to_ds()
    move_point(
        loader,
        frame=1,
        keypoint="centroid",
        individual="id_0",
        new_y=100,
        new_x=200,
    )
    remove_point(loader, frame=2, keypoint="left", individual="id_1")
    wiring.reset_edits(points)
    restored = to_ds()
    xr.testing.assert_allclose(restored.position, loaded.position)
    xr.testing.assert_allclose(restored.confidence, loaded.confidence)
    assert (
        restored.position.sel(time=0, keypoint="centroid", individual="id_0")
        .isnull()
        .all()
    )


def test_reset_restores_tracks_color_codes(
    valid_poses_path_and_ds, loaded_data_loader
):
    """Tracks keep their color codes when a whole individual is restored."""
    path, ds = valid_poses_path_and_ds()
    loader = loaded_data_loader(path, ds)
    points, tracks = loader.points_layer, loader.tracks_layer
    color_by = tracks.color_by
    loaded_codes = tracks.features[color_by].to_numpy()

    # Delete every point of the last individual (non-zero color code),
    # then reset all edits
    individuals = points.features["individual"]
    last = (individuals == individuals.iloc[-1]).to_numpy()
    points.remove(np.flatnonzero(last).tolist())
    # The removal reached the Tracks layer, so reset has rows to restore
    assert len(tracks.data) == (~last).sum()
    wiring.reset_edits(points)

    assert tracks.color_by == color_by
    np.testing.assert_array_equal(
        tracks.features[color_by].to_numpy(), loaded_codes
    )


def test_reset_in_docked_widget(
    make_napari_viewer_proxy,
    valid_poses_path_and_ds,
    loaded_data_loader,
    qtbot,
    monkeypatch,
):
    """Exercise reset buttons through the real viewer and docked timeline."""
    monkeypatch.setattr(
        EditControlsWidget, "_confirm_reset_all", lambda self: True
    )
    viewer = make_napari_viewer_proxy()
    widget = MovementMetaWidget(viewer)
    qtbot.addWidget(widget)
    loader = widget.findChild(DataLoader)
    path, ds = valid_poses_path_and_ds()
    loaded_data_loader(path, ds, loader=loader)
    points = loader.points_layer
    tracks = points.metadata[wiring.MOVEMENT_LAYER_KEY].tracks_layer
    original = tracks.data.copy()
    points.data[0, 1:] += 50
    points.events.data(action="changed", data_indices=(0,))
    qtbot.waitUntil(widget.edit_controls.reset_frame_button.isEnabled)
    assert widget.edit_timeline_widget is not None
    viewer.dims.set_current_step(0, int(original[0, 1]))
    widget.edit_controls.reset_frame_button.click()
    np.testing.assert_array_equal(tracks.data, original)
    points.remove([0])
    widget.edit_controls.reset_all_button.click()
    np.testing.assert_array_equal(tracks.data, original)
    assert wiring.removed_points(points)[0].size == 0
