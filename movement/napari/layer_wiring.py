"""Layer callbacks that must outlive the widget connecting them.

Put a callback here if it should be active as long as the viewer
or a layer exists (rather than sharing lifetime with a widget that
can be closed).

- Typical candidates are callbacks that mutate layer state (data, features,
  symbols, ``editable``): that state is part of the user's work and may be
  saved to a file later, so it must survive the widget being closed.
- A callback that only refreshes a widget's own UI (a dropdown, a table, a
  button) can stay a method on that widget: once the widget is gone there is
  nothing left to update, which is fine.

"""

import warnings
from dataclasses import dataclass
from functools import partial
from weakref import WeakSet

import numpy as np
import pandas as pd
from napari.components.dims import RangeTuple
from napari.layers import Points, Tracks
from napari.layers.base import ActionType
from napari.utils.events import Event

from movement.napari.convert import (
    LoadedData,
    removed_points_mask,
)
from movement.napari.layer_styles import (
    EDITED_POINT_SYMBOL,
    PointsStyle,
    color_feature,
)

# Metadata keys stored on movement layers.
# - MOVEMENT_LAYER_KEY holds the MovementLayerState of a movement Points
#   layer, and marks the layer as movement-created.
# - MAX_FRAME_IDX_KEY holds the last frame index of the source data,
#   including leading/trailing all-NaN frames (which are dropped from the
#   napari layer data array). Set on the Points, Tracks and Shapes layers.
#
# Poses Points layers also carry an extra ``events.edits_reset`` event
# (see add_edits_reset_event), emitted by reset_edits once Points and
# Tracks are consistent again. Its ``frame`` attribute is the reset frame,
# or None if all frames were reset.
MOVEMENT_LAYER_KEY: str = "movement"
MAX_FRAME_IDX_KEY: str = "movement_max_frame_idx"


@dataclass(frozen=True)
class MovementLayerState:
    """State of a movement Points layer, stored in its metadata."""

    loaded: LoadedData
    """The data as loaded, incl. the NaN rows dropped from the live
    layer. Used to reconstruct the dataset on save and as the state
    that edits are reset to. Never modified."""

    tracks_layer: Tracks
    """The companion Tracks layer, kept in sync with the Points layer."""


# ---- Layer helpers -------------------------------------
def movement_layer_state(layer) -> MovementLayerState | None:
    """Return the state of a movement Points layer, else None."""
    layer = getattr(layer, "__wrapped__", layer)
    if not isinstance(layer, Points):
        return None
    state = layer.metadata.get(MOVEMENT_LAYER_KEY)
    return state if isinstance(state, MovementLayerState) else None


def is_movement_points_layer(layer) -> bool:
    """Return ``True`` for a movement-loaded napari Points layer."""
    return movement_layer_state(layer) is not None


def active_movement_points_layer(viewer):
    """Return the active movement Points layer, else the last one, else None.

    Prefers napari's active selection, but falls back to scanning the layer
    list so a Points layer is still found when the active selection is
    something else or unset.
    """
    active = viewer.layers.selection.active
    if is_movement_points_layer(active):
        return getattr(active, "__wrapped__", active)
    for layer in reversed(viewer.layers):
        if is_movement_points_layer(layer):
            return getattr(layer, "__wrapped__", layer)
    return None


def _codes(loaded: LoadedData, features: pd.DataFrame, column: str):
    """Code each row's ``column`` value by its order in the loaded table."""
    uniques = pd.Index(pd.unique(loaded.features[column]))
    return uniques.get_indexer(pd.Index(features[column]))


def tracks_features(
    loaded: LoadedData, features: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Return features with integer codes of the color feature.

    Tracks and Shapes layers are colored by the ``<feature>_factorized``
    column. The codes follow the loaded table, so a value keeps its
    color after edits. ``features`` defaults to the loaded features.
    """
    features = loaded.features if features is None else features
    feature = color_feature(loaded.features)
    codes = _codes(loaded, features, feature)
    return features.assign(**{f"{feature}_factorized": codes})


def track_ids(loaded: LoadedData, features: pd.DataFrame) -> np.ndarray:
    """Return the napari track ID of each row of ``features``.

    Each (individual, keypoint) pair is one track, numbered in the
    order of the loaded table, as ``ds_to_napari_layers`` does.
    """
    ids = np.zeros(len(features), dtype=int)
    for column in ("individual", "keypoint"):
        if column in loaded.features:
            n_values = loaded.features[column].nunique()
            ids = ids * n_values + _codes(loaded, features, column)
    return ids


def removed_points(layer: Points) -> tuple[np.ndarray, np.ndarray]:
    """Return the frames and individuals of points removed from ``layer``.

    Removal is defined by :func:`~movement.napari.convert.removed_points_mask`,
    the same rule used to flag points as ``edited`` on save.

    Parameters
    ----------
    layer
        A movement Points layer. Its loaded state is read from
        its :class:`MovementLayerState`.

    Returns
    -------
    frames : numpy.ndarray
        Frame index of each removed point.
    individuals : numpy.ndarray
        Individual of each removed point, aligned with ``frames``.
        Both arrays are empty if the layer was not created by ``movement``.

    """
    state = movement_layer_state(layer)
    if state is None:
        return np.array([], dtype=int), np.array([], dtype=object)
    loaded = state.loaded
    removed = removed_points_mask(loaded, layer.data[:, 0], layer.features)
    individuals = loaded.features["individual"].to_numpy()
    return loaded.point_keys.frames[removed], individuals[removed]


def edited_points(layer: Points) -> pd.DataFrame:
    """Return the frame and individual of each edited point of ``layer``.

    Edited points are those dragged (flagged ``edited`` and still in the
    layer) and those removed (see :func:`removed_points`), one row per
    point, dragged points first.
    """
    frames, individuals = removed_points(layer)
    removed = pd.DataFrame({"frame": frames, "individual": individuals})
    features = layer.features
    if "edited" in features:
        edited = features["edited"].to_numpy(dtype=bool)
        moved = pd.DataFrame(
            {
                "frame": layer.data[edited, 0],
                "individual": features["individual"].to_numpy()[edited],
            }
        )
        removed = pd.concat([moved, removed], ignore_index=True)
    return removed


# ---- Callbacks with viewer lifetime --------------------

# Keep a set of viewers already wired by connect_viewer_callbacks,
# so we don't wire them twice. We use a WeakSet so tracking a viewer here
# does not prevent it from being garbage-collected when it is no longer used.
_WIRED_VIEWERS: WeakSet = WeakSet()


def connect_viewer_callbacks(viewer) -> None:
    """Wire the layer callbacks to a viewer, skipping if already wired.

    These wirings last as long as the viewer, no matter which widget requested
    them.
    """
    # Check if viewer has been wired by this function
    viewer = getattr(viewer, "__wrapped__", viewer)
    if viewer in _WIRED_VIEWERS:
        return

    # Connect relevant layer callbacks to the viewer.
    # Connect frame slider range update to layer events
    for action in (
        "inserted",
        "removed",
    ):
        getattr(viewer.layers.events, action).connect(
            partial(update_frame_slider_range, viewer)
        )

    # Point drags are only guaranteed to stay within their own frame
    # when frame is the sliced (non-displayed) axis in a 2D view. If
    # axes are rolled or a 3D view is used in the viewer, disable editing
    # rather than risk a drag moving a point onto a different frame.
    for event in (
        viewer.dims.events.order,
        viewer.dims.events.ndisplay,
    ):
        event.connect(partial(update_points_layers_editable, viewer))

    # Update set
    _WIRED_VIEWERS.add(viewer)


def update_frame_slider_range(viewer, event=None):
    """Widen the frame slider range to cover NaN-trimmed frames.

    napari derives ``viewer.dims.range`` from the world-coordinate union of
    all layer extents, and it does so before this callback runs. Movement's
    layers have their leading/trailing all-NaN rows dropped, so a dataset
    that starts or ends with NaNs yields an extent — and therefore a slider
    range — narrower than the real frame span.

    Extend napari's range to cover the true span of every movement layer,
    but never replace it: layers movement did not create (a video the user
    opened, another plugin's layer) keep the range napari computed for them,
    including any scale or translate they carry.
    """
    max_frame_indices = [
        ly.metadata[MAX_FRAME_IDX_KEY]
        for ly in viewer.layers
        if MAX_FRAME_IDX_KEY in getattr(ly, "metadata", {})
    ]
    if not max_frame_indices:
        return

    current_range = viewer.dims.range[0]
    start = min(current_range.start, 0.0)
    stop = max(current_range.stop, *max_frame_indices)

    if (start, stop) != (current_range.start, current_range.stop):
        viewer.dims.range = (
            RangeTuple(start=start, stop=stop, step=current_range.step),
        ) + viewer.dims.range[1:]


def frame_axis_is_sliced(viewer) -> bool:
    """Determine whether the frame axis is the sliced axis in a 2D view."""
    return viewer.dims.ndisplay == 2 and viewer.dims.order[0] == 0


def update_points_layers_editable(viewer, event=None):
    """Disable point editing while the frame axis isn't sliced.

    Connected to ``viewer.dims.events.order``/``ndisplay``.
    It disables editing on every movement Points layer if
    the viewer axes are rolled or switched to 3D; napari greys
    out the select/add/delete controls.
    """
    is_editable = frame_axis_is_sliced(viewer)
    for layer in viewer.layers:
        if is_movement_points_layer(layer):
            layer.editable = is_editable


# ---- Callbacks with layer lifetime --------------------
def set_point_symbol_by_edited(layer: Points) -> None:
    """Show points flagged as edited with a distinct marker symbol."""
    edited = layer.features.get("edited")
    if edited is None or not edited.any():
        return
    symbols = np.asarray(layer.symbol).copy()
    symbols[edited.to_numpy(dtype=bool)] = EDITED_POINT_SYMBOL
    layer.symbol = symbols


def on_points_data_changed(event):
    """Keep the corresponding Tracks layer in sync with the Points layer.

    Connected to ``points_layer.events.data``. After a point is dragged
    (``ActionType.CHANGED``), deleted (``ActionType.REMOVED``) or added
    (``ActionType.ADDED``), the Tracks layer is rebuilt from the Points
    layer via `sync_tracks_layer`.

    Dragged points also get a NaN confidence score, are marked as
    edited, and get the ``EDITED_POINT_SYMBOL`` marker so edited points
    are visually distinguishable.
    """
    layer = event.source
    if not isinstance(layer, Points):
        return
    if event.action not in (
        ActionType.CHANGED,
        ActionType.REMOVED,
        ActionType.ADDED,
    ):
        return

    if event.action == ActionType.CHANGED:
        moved_indices = list(event.data_indices)
        features = layer.features.copy()
        if "edited" not in features:
            features["edited"] = False
        moved_rows = features.index[moved_indices]
        features.loc[moved_rows, "confidence"] = np.nan
        features.loc[moved_rows, "edited"] = True
        layer.features = features
        set_point_symbol_by_edited(layer)

    sync_tracks_layer(layer)


def sync_tracks_layer(points_layer: Points) -> None:
    """Rebuild the companion Tracks layer from the Points layer.

    Users edit the Points layer directly, by dragging, deleting or
    adding points. The Tracks layer has no interactive editing of its
    own, so it is rebuilt from the Points layer after each edit. Rows
    are matched by their identity, not by their position, so the
    Points layer's row order does not matter.
    """
    state: MovementLayerState = points_layer.metadata[MOVEMENT_LAYER_KEY]
    features = points_layer.features
    data = np.column_stack(
        (track_ids(state.loaded, features), points_layer.data)
    )
    tracks_layer = state.tracks_layer
    color_by = tracks_layer.color_by
    # Setting ``.data`` resets the layer's features to empty, which
    # transiently invalidates ``color_by`` (napari warns and falls back
    # to "track_id"), although the same features and ``color_by`` are
    # restored right after. Suppress that spurious warning.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*Previous color_by key.*",
            category=UserWarning,
        )
        tracks_layer.data = data
        tracks_layer.features = tracks_features(state.loaded, features)
        tracks_layer.color_by = color_by


def add_edits_reset_event(points_layer: Points) -> None:
    """Register the ``edits_reset`` event emitted by `reset_edits`.

    Must be called before the layer is added to the viewer, so that
    widgets tracking newly inserted layers can connect to it.
    """
    points_layer.events.add(edits_reset=Event)


def reset_edits(points_layer: Points, frame: int | None = None) -> None:
    """Restore loaded points for one frame, or all frames if None.

    The loaded state is read from the layer's :class:`MovementLayerState`
    (positions, confidence, ``edited`` flags and which points were
    present), so it includes edits saved in the input file. Deleted
    points are restored too.
    """
    loaded = points_layer.metadata[MOVEMENT_LAYER_KEY].loaded
    loaded_features = loaded.features
    # NaN rows are never shown in the layers, so never restore them
    restore = ~loaded.position_is_nan
    keep = np.zeros(len(points_layer.data), dtype=bool)
    if frame is not None:
        restore &= loaded.data[:, 1] == frame
        keep = points_layer.data[:, 0] != frame
    data = np.concatenate([points_layer.data[keep], loaded.data[restore, 1:]])
    # Add columns missing on either side as False,
    # so pd.concat doesn't fill them with NaN
    columns = points_layer.features.columns.union(
        loaded_features.columns, sort=False
    )
    features = pd.concat(
        [
            points_layer.features[keep].reindex(
                columns=columns, fill_value=False
            ),
            loaded_features[restore].reindex(
                columns=columns, fill_value=False
            ),
        ],
        ignore_index=True,
    )
    # Order rows by track, then frame, as on load
    order = np.lexsort((data[:, 0], track_ids(loaded, features)))
    # Kept points keep their current symbol; restored points are derived
    # from their loaded edited flag, as on load
    loaded_edited = (
        loaded_features["edited"].to_numpy()[restore]
        if "edited" in loaded_features
        else np.zeros(restore.sum(), bool)
    )
    symbols = np.concatenate(
        [
            np.asarray(points_layer.symbol, dtype=object)[keep],
            np.where(loaded_edited, EDITED_POINT_SYMBOL, PointsStyle.symbol),
        ]
    )[order]
    # Avoid interpreting restoration as a user drag or deletion. Notify
    # observers once, via a dedicated event, after Points and Tracks are
    # consistent again.
    with points_layer.events.data.blocker():
        points_layer.data = data[order]
        points_layer.features = features.iloc[order]
        points_layer.symbol = symbols
        points_layer.selected_data = set()
        sync_tracks_layer(points_layer)
    points_layer.events.edits_reset(frame=frame)
