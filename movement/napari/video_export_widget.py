"""Widget for exporting the current napari view as an MP4 video."""

from pathlib import Path

import imageio.v2 as imageio
from napari.utils.notifications import show_error, show_info
from napari.viewer import Viewer
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QPushButton,
    QSpinBox,
    QWidget,
)

from movement.napari.loader_widgets import DATASET_ATTRS_KEY
from movement.utils.logging import logger
from movement.validators.files import validate_file_path

DISABLED_TOOLTIP = "Open at least one layer in the viewer to export a video"
ENABLED_TOOLTIP = "Export the current viewer view as an MP4 video"


class VideoExporter(QWidget):
    """Widget for exporting the current viewer view to an MP4 video.

    The video is rendered frame by frame by capturing the viewer canvas at
    each step of the frame axis. All visible layers and overlays are
    included, so the visualisation can be staged interactively in napari
    before exporting.

    Attributes
    ----------
    start_spinbox
        Spin box selecting the first frame to export.
    stop_spinbox
        Spin box selecting the last frame to export.
    fps_spinbox
        Spin box selecting the frame rate of the exported video.
    export_button
        Button that opens a file dialog and exports the video.

    """

    def __init__(self, napari_viewer: Viewer, parent=None):
        """Initialize the video exporter widget."""
        super().__init__(parent=parent)
        self.viewer = napari_viewer
        self.setLayout(QFormLayout())
        self._create_controls()
        self.viewer.layers.events.inserted.connect(
            self._schedule_update_frame_range
        )
        self.viewer.layers.events.removed.connect(
            self._schedule_update_frame_range
        )
        self.viewer.layers.selection.events.active.connect(
            self._on_active_layer_changed
        )
        self._update_frame_range()

    def _create_controls(self):
        """Create the spin boxes and the export button."""
        self.start_spinbox = QSpinBox()
        self.start_spinbox.setObjectName("video_start_spinbox")
        self.start_spinbox.setMinimum(0)
        self.start_spinbox.setToolTip("First frame to include in the video")
        self.start_spinbox.valueChanged.connect(self._on_start_frame_changed)

        self.stop_spinbox = QSpinBox()
        self.stop_spinbox.setObjectName("video_stop_spinbox")
        self.stop_spinbox.setMinimum(0)
        self.stop_spinbox.setToolTip("Last frame to include in the video")

        self.fps_spinbox = QDoubleSpinBox()
        self.fps_spinbox.setObjectName("video_fps_spinbox")
        self.fps_spinbox.setMinimum(0.1)
        self.fps_spinbox.setMaximum(1000.0)
        self.fps_spinbox.setDecimals(2)
        self.fps_spinbox.setSingleStep(1.0)
        self.fps_spinbox.setValue(30.0)
        self.fps_spinbox.setToolTip("Frame rate of the exported video")

        self.export_button = QPushButton("Export video")
        self.export_button.setObjectName("export_video_button")
        self.export_button.clicked.connect(self._on_export_clicked)

        self.layout().addRow("Start frame:", self.start_spinbox)
        self.layout().addRow("Stop frame:", self.stop_spinbox)
        self.layout().addRow("FPS:", self.fps_spinbox)
        self.layout().addRow(self.export_button)

    def _on_start_frame_changed(self, value: int):
        """Keep the stop frame at or after the start frame."""
        self.stop_spinbox.setMinimum(value)

    def _schedule_update_frame_range(self, event=None):
        """Update the frame range once the viewer dimensions settle."""
        QTimer.singleShot(0, self._update_frame_range)

    def _update_frame_range(self):
        """Fit the frame spin boxes to the viewer's frame axis."""
        has_layers = len(self.viewer.layers) > 0
        max_frame = max(self._n_frames() - 1, 0) if has_layers else 0
        self.start_spinbox.setMaximum(max_frame)
        self.stop_spinbox.setMaximum(max_frame)
        self.stop_spinbox.setMinimum(self.start_spinbox.value())
        self.stop_spinbox.setValue(max_frame)
        self.export_button.setEnabled(has_layers)
        self.export_button.setToolTip(
            ENABLED_TOOLTIP if has_layers else DISABLED_TOOLTIP
        )

    def _n_frames(self) -> int:
        """Return the number of frames along the viewer's frame axis."""
        dims = self.viewer.dims
        if dims.ndim <= dims.ndisplay:
            return 1
        return max(int(dims.nsteps[0]), 1)

    def _on_active_layer_changed(self, event=None):
        """Adopt the dataset fps when a movement layer is selected."""
        active = self.viewer.layers.selection.active
        layers = [active, *self.viewer.layers]
        for layer in layers:
            metadata = getattr(layer, "metadata", None) or {}
            attrs = metadata.get(DATASET_ATTRS_KEY) or {}
            fps = attrs.get("fps")
            if fps is not None:
                self.fps_spinbox.setValue(float(fps))
                return

    def _capture_frame(self):
        """Capture the current viewer canvas as an RGBA image."""
        return self.viewer.screenshot(canvas_only=True)

    def _render_frames(self, start: int, stop: int):
        """Yield canvas captures for each frame from start to stop.

        The viewer's original frame is restored when rendering ends,
        including when rendering fails or the generator is closed early.
        """
        original_step = self.viewer.dims.current_step
        current_step = list(original_step)
        try:
            for frame in range(start, stop + 1):
                current_step[0] = frame
                self.viewer.dims.current_step = tuple(current_step)
                QApplication.processEvents()
                yield self._capture_frame()
        finally:
            self.viewer.dims.current_step = original_step

    def export_video(self, file_path: str | Path):
        """Export the selected frames to an MP4 video at ``file_path``."""
        writer = imageio.get_writer(
            file_path,
            fps=self.fps_spinbox.value(),
            codec="libx264",
            quality=8,
            macro_block_size=2,
        )
        frames = self._render_frames(
            self.start_spinbox.value(), self.stop_spinbox.value()
        )
        try:
            for frame in frames:
                writer.append_data(frame[..., :3])
        finally:
            frames.close()
            writer.close()

    def _on_export_clicked(self):
        """Ask for a destination file and export the video."""
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            caption="Export video as",
            filter="MP4 video (*.mp4)",
        )
        if not file_path:
            return
        if not file_path.lower().endswith(".mp4"):
            file_path += ".mp4"
        self.export_button.setEnabled(False)
        try:
            valid_path = validate_file_path(
                file_path, permission="w", suffixes={".mp4"}
            )
            self.export_video(valid_path)
        except Exception as e:
            show_error(f"Failed to export video to '{file_path}': {e}")
            return
        finally:
            self.export_button.setEnabled(len(self.viewer.layers) > 0)
        logger.info(f"Exported video to '{valid_path}'.")
        show_info(f"Exported video to '{valid_path}'.")
