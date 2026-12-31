"""Unit tests for the video export widget in the napari plugin."""

from pathlib import Path

import numpy as np
import pytest
from qtpy.QtWidgets import QFormLayout

from movement.napari.loader_widgets import DATASET_ATTRS_KEY
from movement.napari.video_export_widget import (
    DISABLED_TOOLTIP,
    ENABLED_TOOLTIP,
    VideoExporter,
)


@pytest.fixture
def video_exporter(headless_napari_viewer, qtbot):
    """Return a video export widget attached to a headless viewer."""
    widget = VideoExporter(headless_napari_viewer)
    qtbot.addWidget(widget)
    return widget


def test_video_exporter_instantiation(video_exporter):
    """Test that the widget is created with the expected defaults."""
    assert isinstance(video_exporter.layout(), QFormLayout)
    assert video_exporter.layout().rowCount() == 4
    assert video_exporter.start_spinbox.objectName() == "video_start_spinbox"
    assert video_exporter.stop_spinbox.objectName() == "video_stop_spinbox"
    assert video_exporter.fps_spinbox.objectName() == "video_fps_spinbox"
    assert video_exporter.export_button.objectName() == "export_video_button"
    assert not video_exporter.export_button.isEnabled()
    assert video_exporter.export_button.toolTip() == DISABLED_TOOLTIP
    assert video_exporter.start_spinbox.maximum() == 0
    assert video_exporter.stop_spinbox.maximum() == 0
    assert video_exporter.fps_spinbox.value() == 30.0


def test_frame_range_updates_with_layers(video_exporter, qtbot):
    """Test that adding and removing layers updates the frame range
    and enables or disables the export button.
    """
    viewer = video_exporter.viewer

    layer = viewer.add_image(np.zeros((5, 8, 8)))
    qtbot.wait(10)

    assert video_exporter.start_spinbox.maximum() == 4
    assert video_exporter.stop_spinbox.maximum() == 4
    assert video_exporter.stop_spinbox.value() == 4
    assert video_exporter.export_button.isEnabled()
    assert video_exporter.export_button.toolTip() == ENABLED_TOOLTIP

    viewer.layers.remove(layer)
    qtbot.wait(10)

    assert video_exporter.start_spinbox.maximum() == 0
    assert video_exporter.stop_spinbox.maximum() == 0
    assert not video_exporter.export_button.isEnabled()
    assert video_exporter.export_button.toolTip() == DISABLED_TOOLTIP


def test_frame_range_for_2d_layer(video_exporter, qtbot):
    """Test that a 2D layer without a frame axis exports a single frame."""
    video_exporter.viewer.add_image(np.zeros((8, 8)))
    qtbot.wait(10)

    assert video_exporter.start_spinbox.maximum() == 0
    assert video_exporter.stop_spinbox.maximum() == 0


def test_start_frame_cannot_exceed_stop_frame(video_exporter, qtbot):
    """Test that moving the start frame past the stop frame moves the
    stop frame along.
    """
    video_exporter.viewer.add_image(np.zeros((5, 8, 8)))
    qtbot.wait(10)

    video_exporter.start_spinbox.setValue(3)
    assert video_exporter.stop_spinbox.minimum() == 3
    assert video_exporter.stop_spinbox.value() == 4

    video_exporter.start_spinbox.setValue(4)
    assert video_exporter.stop_spinbox.value() == 4


def test_fps_updates_from_selected_movement_layer(video_exporter):
    """Test that selecting a movement layer adopts its dataset fps,
    including when another layer is selected on top of it.
    """
    viewer = video_exporter.viewer
    layer = viewer.add_points(
        np.zeros((1, 2)),
        metadata={DATASET_ATTRS_KEY: {"fps": 25.0}},
    )
    viewer.layers.selection.active = layer
    assert video_exporter.fps_spinbox.value() == 25.0

    other = viewer.add_image(np.zeros((8, 8)))
    viewer.layers.selection.active = other
    assert video_exporter.fps_spinbox.value() == 25.0


def test_export_video_writes_selected_frames(video_exporter, tmp_path, mocker):
    """Test that exporting renders the selected frames in order, writes
    them through imageio, and restores the viewer's frame.
    """
    viewer = video_exporter.viewer
    viewer.add_image(np.zeros((5, 8, 8)))
    video_exporter._update_frame_range()
    video_exporter.start_spinbox.setValue(1)
    video_exporter.stop_spinbox.setValue(3)
    video_exporter.fps_spinbox.setValue(2.0)
    viewer.dims.current_step = (4, 0, 0)

    frames = [
        np.full((8, 8, 4), fill_value=i, dtype=np.uint8) for i in range(3)
    ]
    rendered_steps = []

    def capture():
        rendered_steps.append(viewer.dims.current_step[0])
        return frames[len(rendered_steps) - 1]

    mocker.patch.object(video_exporter, "_capture_frame", side_effect=capture)
    writer = mocker.Mock()
    mock_get_writer = mocker.patch(
        "movement.napari.video_export_widget.imageio.get_writer",
        return_value=writer,
    )
    out_path = tmp_path / "out.mp4"
    mocker.patch(
        "movement.napari.video_export_widget.QFileDialog.getSaveFileName",
        return_value=(str(out_path), None),
    )
    mock_info = mocker.patch("movement.napari.video_export_widget.show_info")

    video_exporter._on_export_clicked()

    mock_get_writer.assert_called_once_with(
        out_path, fps=2.0, codec="libx264", quality=8, macro_block_size=2
    )
    assert writer.append_data.call_count == 3
    for call, frame in zip(
        writer.append_data.call_args_list, frames, strict=True
    ):
        np.testing.assert_array_equal(call.args[0], frame[..., :3])
    writer.close.assert_called_once()
    assert rendered_steps == [1, 2, 3]
    assert viewer.dims.current_step[0] == 4
    assert video_exporter.export_button.isEnabled()
    mock_info.assert_called_once()


def test_export_video_appends_mp4_suffix(video_exporter, tmp_path, mocker):
    """Test that the .mp4 suffix is appended when the user omits it."""
    viewer = video_exporter.viewer
    viewer.add_image(np.zeros((5, 8, 8)))
    video_exporter._update_frame_range()
    video_exporter.start_spinbox.setValue(0)
    video_exporter.stop_spinbox.setValue(0)
    mocker.patch.object(
        video_exporter,
        "_capture_frame",
        return_value=np.zeros((8, 8, 4), dtype=np.uint8),
    )
    writer = mocker.Mock()
    mock_get_writer = mocker.patch(
        "movement.napari.video_export_widget.imageio.get_writer",
        return_value=writer,
    )
    mocker.patch(
        "movement.napari.video_export_widget.QFileDialog.getSaveFileName",
        return_value=(str(tmp_path / "out"), None),
    )

    video_exporter._on_export_clicked()

    written_path = mock_get_writer.call_args.args[0]
    assert Path(written_path) == tmp_path / "out.mp4"
    writer.close.assert_called_once()


def test_export_video_cancelled_dialog(video_exporter, mocker):
    """Test that cancelling the file dialog does not export anything."""
    mock_get_writer = mocker.patch(
        "movement.napari.video_export_widget.imageio.get_writer"
    )
    mocker.patch(
        "movement.napari.video_export_widget.QFileDialog.getSaveFileName",
        return_value=("", None),
    )

    video_exporter._on_export_clicked()

    mock_get_writer.assert_not_called()


def test_export_video_failure_shows_error(video_exporter, tmp_path, mocker):
    """Test that rendering failures are reported and resources are
    cleaned up, including restoring the viewer's frame.
    """
    viewer = video_exporter.viewer
    viewer.add_image(np.zeros((5, 8, 8)))
    video_exporter._update_frame_range()
    viewer.dims.current_step = (2, 0, 0)
    mocker.patch.object(
        video_exporter,
        "_capture_frame",
        side_effect=RuntimeError("boom"),
    )
    writer = mocker.Mock()
    mocker.patch(
        "movement.napari.video_export_widget.imageio.get_writer",
        return_value=writer,
    )
    mocker.patch(
        "movement.napari.video_export_widget.QFileDialog.getSaveFileName",
        return_value=(str(tmp_path / "out.mp4"), None),
    )
    mock_error = mocker.patch("movement.napari.video_export_widget.show_error")
    mock_info = mocker.patch("movement.napari.video_export_widget.show_info")

    video_exporter._on_export_clicked()

    writer.close.assert_called_once()
    assert viewer.dims.current_step[0] == 2
    assert video_exporter.export_button.isEnabled()
    mock_error.assert_called_once()
    message = mock_error.call_args.args[0]
    assert "Failed to export video" in message
    assert "boom" in message
    mock_info.assert_not_called()


def test_export_video_invalid_path_shows_error(
    video_exporter, tmp_path, mocker
):
    """Test that validation errors show an error notification."""
    viewer = video_exporter.viewer
    viewer.add_image(np.zeros((5, 8, 8)))
    video_exporter._update_frame_range()
    mock_get_writer = mocker.patch(
        "movement.napari.video_export_widget.imageio.get_writer"
    )
    mocker.patch(
        "movement.napari.video_export_widget.QFileDialog.getSaveFileName",
        return_value=(str(tmp_path / "out.mp4"), None),
    )
    mocker.patch(
        "movement.napari.video_export_widget.validate_file_path",
        side_effect=ValueError("bad path"),
    )
    mock_error = mocker.patch("movement.napari.video_export_widget.show_error")

    video_exporter._on_export_clicked()

    mock_get_writer.assert_not_called()
    mock_error.assert_called_once()
    assert "bad path" in mock_error.call_args.args[0]
    assert video_exporter.export_button.isEnabled()
