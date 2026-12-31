"""Widget for saving movement datasets from napari layers."""

from typing import cast

from napari.layers import Points
from napari.utils.notifications import show_error, show_info
from napari.viewer import Viewer
from qtpy.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QPushButton,
    QWidget,
)

from movement.io import save_dataset
from movement.io.save import TargetSoftware, get_supported_target_software
from movement.napari.convert import napari_layers_to_ds
from movement.napari.loader_widgets import (
    DATASET_ATTRS_KEY,
    POINTS_LAYER_KEY,
    POINTS_PROPERTIES_KEY,
)
from movement.utils.logging import logger
from movement.validators.files import validate_file_path

DISABLED_TOOLTIP = "Select a points layer containing tracked data"
ENABLED_TOOLTIP = (
    "Save currently selected points layer to the selected file format"
)

SUFFIX_LABELS = {
    ".nc": "netCDF",
    ".csv": "CSV",
    ".h5": "HDF5",
    ".nwb": "NWB",
}


class DataSaver(QWidget):
    """Widget for saving a tracked data layer to a file."""

    def __init__(self, napari_viewer: Viewer, parent=None):
        """Initialize the data saver widget."""
        super().__init__(parent=parent)
        self.viewer = napari_viewer
        self.setLayout(QFormLayout())
        self._create_target_software_widget()
        self._create_save_button()
        self.viewer.layers.selection.events.changed.connect(
            self._on_napari_layer_selection_changed
        )
        self._update_save_button_state()

    def _create_target_software_widget(self):
        """Create a combo box for selecting the target software format."""
        self.target_software_combo = QComboBox()
        self.target_software_combo.setObjectName("target_software_combo")
        self.target_software_combo.addItems(
            sorted(get_supported_target_software(), key=str.lower)
        )
        self.target_software_combo.setCurrentText("movement")
        self.target_software_combo.setToolTip(
            "Target software format for saving the tracked data"
        )
        self.layout().addRow("target software:", self.target_software_combo)

    def _create_save_button(self):
        """Create a button to save the selected points layer to file."""
        self.save_button = QPushButton("Save")
        self.save_button.setObjectName("save_button")
        self.save_button.setEnabled(False)
        self.save_button.setToolTip(DISABLED_TOOLTIP)
        self.save_button.clicked.connect(self._on_save_clicked)
        self.layout().addRow(self.save_button)

    def _on_napari_layer_selection_changed(self, event=None):
        """Update the save button's enabled state and tooltip."""
        self._update_save_button_state()

    def _update_save_button_state(self):
        """Enable the save button only when a valid points layer is active."""
        layer = self.viewer.layers.selection.active
        is_valid = self._is_valid_points_layer(layer)
        self.save_button.setEnabled(is_valid)
        self.save_button.setToolTip(
            ENABLED_TOOLTIP if is_valid else DISABLED_TOOLTIP
        )

    def closeEvent(self, event):
        """Disconnect signals when the widget is closed."""
        self.viewer.layers.selection.events.changed.disconnect(
            self._on_napari_layer_selection_changed
        )
        super().closeEvent(event)

    def _dialog_filters(
        self, target_software: TargetSoftware
    ) -> dict[str, str]:
        """Return file dialog filters and their suffixes for a format."""
        suffixes = sorted(
            get_supported_target_software().get(target_software, set())
        )
        filters = {}
        for suffix in suffixes:
            label = SUFFIX_LABELS.get(suffix, suffix.lstrip(".").upper())
            filters[f"{target_software} ({label}) (*{suffix})"] = suffix
        if not filters:
            filters["All files (*)"] = ""
        return filters

    def _ensure_suffix(
        self,
        file_path: str,
        selected_filter: str | None,
        filters: dict[str, str],
    ) -> str:
        """Append the selected format's suffix if none is present."""
        suffixes = [suffix for suffix in filters.values() if suffix]
        if any(
            file_path.lower().endswith(suffix.lower()) for suffix in suffixes
        ):
            return file_path
        suffix = filters.get(
            selected_filter or "", suffixes[0] if suffixes else ""
        )
        return file_path + suffix

    def _on_save_clicked(self):
        """Reconstruct a dataset from the selected layer and save it."""
        # The button is only enabled for a valid movement points layer
        # (see _update_save_button_state), so the active layer is safe
        # to use.
        layer = self.viewer.layers.selection.active
        target_software = cast(
            "TargetSoftware", self.target_software_combo.currentText()
        )
        filters = self._dialog_filters(target_software)
        dialog_filter = ";;".join(filters)

        file_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            caption="Save dataset as",
            filter=dialog_filter,
        )
        # A blank string is returned if the user cancels the dialog
        if not file_path:
            return
        file_path = self._ensure_suffix(file_path, selected_filter, filters)

        try:
            valid_path = validate_file_path(
                file_path,
                permission="w",
                suffixes={suffix for suffix in filters.values() if suffix},
            )
            ds = napari_layers_to_ds(
                points_as_napari=layer.data,
                properties=layer.properties,
                properties_with_nans=layer.metadata[POINTS_PROPERTIES_KEY],
                attrs=layer.metadata[DATASET_ATTRS_KEY],
            )
            save_dataset(ds, valid_path, target_software=target_software)
        except Exception as e:
            show_error(f"Failed to save dataset to '{file_path}': {e}")
            return

        logger.info(f"Saved dataset to '{valid_path}'.")
        show_info(f"Saved dataset to '{valid_path}'.")

    def _is_valid_points_layer(self, layer) -> bool:
        """Return True if the layer is a points layer with tracked data."""
        return isinstance(layer, Points) and layer.metadata.get(
            POINTS_LAYER_KEY, False
        )
