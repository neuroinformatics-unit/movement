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
from movement.napari.layer_styles import EDITED_POINT_SYMBOL, PointsStyle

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
    """State of a movement Points layer, stored in its metadata.

    Attributes
    ----------
    loaded
        The data as loaded, incl. the NaN rows dropped from the live
        layer. Used to reconstruct the dataset on save and as the state
        that edits are reset to. Never modified.
    tracks_layer
        The companion Tracks layer, kept in sync with the Points layer.

    """

    loaded: LoadedData
    tracks_layer: Tracks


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


def color_feature(features: pd.DataFrame) -> str:
    """Return the feature to color points, tracks and boxes by.

    The color feature is "individual" by default. If the dataset has only
    one individual and a "keypoint" column (i.e. it is a poses dataset),
    the color feature is "keypoint".
    """
    if features["individual"].nunique() == 1 and "keypoint" in features:
        return "keypoint"
    return "individual"


def tracks_features(loaded: LoadedData) -> pd.DataFrame:
    """Return the loaded features with integer codes of the color feature.

    Tracks and Shapes layers are colored by the ``<feature>_factorized``
    column. The codes are computed from the whole loaded table, so they
    are the same every time.
    """
    feature = color_feature(loaded.features)
    codes, _ = pd.factorize(loaded.features[feature])
    return loaded.features.assign(**{f"{feature}_factorized": codes})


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

    Connected to ``points_layer.events.data``. Handles two actions:

    - ``ActionType.CHANGED`` (a point was dragged): sets the
      confidence score of moved points to NaN, marks them as
      edited, and changes their marker symbol to
      ``EDITED_POINT_SYMBOL`` so edited points are visually
      distinguishable. The Tracks layer row is updated in place
      via `sync_tracks_layer`.
    - ``ActionType.REMOVED`` (one or more points were deleted):
      removes the corresponding rows from
      the Tracks layer via `remove_from_tracks_layer`.
    """
    layer = event.source
    if not isinstance(layer, Points):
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
        sync_tracks_layer(layer, moved_indices)

    elif event.action == ActionType.REMOVED:
        removed_indices = list(event.data_indices)
        remove_from_tracks_layer(layer, removed_indices)


def sync_tracks_layer(points_layer, moved_indices):
    """Update the corresponding Tracks layer to match an edited point.

    A moved point's new (frame, y, x) is written to the same row
    in the Tracks layer, so the track segment connecting the
    previous frame to this one terminates at the dragged position.
    """
    tracks_layer = points_layer.metadata[MOVEMENT_LAYER_KEY].tracks_layer

    # Points and Tracks layers are built from the same NaN-filtered
    # array in the same row order (see _make_points_layer/
    # _make_tracks_layer). The Tracks layer only has an extra
    # leading track_id column.
    tracks_data = tracks_layer.data
    tracks_data[moved_indices, 1:] = points_layer.data[moved_indices]

    set_tracks_layer_data(tracks_layer, tracks_data, tracks_layer.features)


def remove_from_tracks_layer(points_layer, removed_indices):
    """Remove the rows corresponding to deleted points.

    Users edit the Points layer directly, either dragging points
    or removing inaccurate predictions. The Tracks layer has no
    interactive editing of its own, so it must be kept in sync
    with the Points layer instead.

    ``removed_indices`` are indices in the Points layer which line
    up with rows in the Tracks layer, the same way
    :func:`sync_tracks_layer` relies on for edits.
    """
    tracks_layer = points_layer.metadata[MOVEMENT_LAYER_KEY].tracks_layer

    tracks_data = np.delete(tracks_layer.data, removed_indices, axis=0)
    tracks_features = tracks_layer.features.drop(
        index=tracks_layer.features.index[removed_indices]
    )

    set_tracks_layer_data(tracks_layer, tracks_data, tracks_features)


def set_tracks_layer_data(tracks_layer, data, features):
    """Set a Tracks layer's data and features, preserving color_by.

    Setting ``.data`` on a napari Tracks layer resets its internal
    features to empty, which transiently invalidates ``color_by``
    (napari warns and falls back to "track_id") even though we
    restore the same features and ``color_by`` right
    after. Suppress that spurious warning around the sequence.
    """
    color_by = tracks_layer.color_by
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*Previous color_by key.*",
            category=UserWarning,
        )
        tracks_layer.data = data
        tracks_layer.features = features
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
    state: MovementLayerState = points_layer.metadata[MOVEMENT_LAYER_KEY]
    loaded, tracks = state.loaded, state.tracks_layer
    loaded_data, loaded_features = loaded.data, loaded.features
    # NaN rows are never shown in the layers, so never restore them
    restore = ~loaded.position_is_nan
    keep = np.zeros(len(tracks.data), dtype=bool)
    if frame is not None:
        restore &= loaded_data[:, 1] == frame
        keep = tracks.data[:, 1] != frame
    data = np.concatenate([tracks.data[keep], loaded_data[restore]])
    order = np.lexsort((data[:, 1], data[:, 0]))
    data = data[order]

    def merge_features(
        current: pd.DataFrame, loaded: pd.DataFrame
    ) -> pd.DataFrame:
        # Add columns missing on either side as False,
        # so pd.concat doesn't fill them with NaN
        columns = current.columns.union(loaded.columns, sort=False)
        merged = pd.concat(
            [
                current[keep].reindex(columns=columns, fill_value=False),
                loaded[restore].reindex(columns=columns, fill_value=False),
            ],
            ignore_index=True,
        )
        return merged.iloc[order]

    features = merge_features(points_layer.features, loaded_features)
    track_features = merge_features(tracks.features, tracks_features(loaded))
    # napari's auto-generated track_id is absent from the loaded features,
    # so rebuild it from the merged data instead of zero-filling it
    track_features["track_id"] = data[:, 0].astype(int)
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
        points_layer.data = data[:, 1:].copy()
        points_layer.features = features
        points_layer.symbol = symbols
        points_layer.selected_data = set()
        set_tracks_layer_data(tracks, data, track_features)
    points_layer.events.edits_reset(frame=frame)
