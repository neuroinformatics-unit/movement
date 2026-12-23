"""Test the napari plugin edit timeline widget."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba
from napari.layers import Points
from napari.layers.base import ActionType
from napari.utils.theme import get_theme

from movement.io import save_dataset
from movement.napari.convert import LoadedData, napari_layers_to_ds
from movement.napari.edit_timeline_widget import (
    DRAG_THRESHOLD_PIXELS,
    MIN_VISIBLE_FRAMES,
    EditTimelineWidget,
)
from movement.napari.layer_wiring import (
    MOVEMENT_LAYER_KEY,
    MovementLayerState,
    edited_points,
    removed_points,
)


def _bar_colors(edit_timeline_widget):
    """Return the RGBA colour of each drawn bar, as a list of tuples."""
    bars = edit_timeline_widget._bars
    return [] if bars is None else [tuple(c) for c in bars.get_colors()]


def _n_bars(edit_timeline_widget):
    """Return the number of drawn bars."""
    bars = edit_timeline_widget._bars
    return 0 if bars is None else len(bars.get_segments())


@pytest.mark.parametrize(
    "click_offset, expect_jump",
    [
        pytest.param(0.0, True, id="exact_bar"),
        pytest.param(0.9, True, id="within_tolerance_of_bar"),
        pytest.param(5.0, False, id="outside_tolerance"),
    ],
)
def test_click_on_timeline_jumps_only_within_tolerance(
    loader_with_edited_point, click_on_timeline, click_offset, expect_jump
):
    """Clicking near a flagged bar jumps the viewer there.

    A bar is a single vertical line, so a click is rarely pixel-exact;
    ``_handle_click`` accepts anything within ``CLICK_TOLERANCE_FRACTION``
    of the bar as a hit on it, and ignores clicks further away.
    """
    viewer = loader_with_edited_point.viewer
    edit_timeline_widget = EditTimelineWidget(viewer)
    edited_frame = 2

    viewer.dims.current_step = (0,) + viewer.dims.current_step[1:]
    click_on_timeline(edit_timeline_widget, xdata=edited_frame + click_offset)

    expected_frame = edited_frame if expect_jump else 0
    assert viewer.dims.current_step[0] == expected_frame


def test_drag_pans_the_timeline(loader_with_edited_point):
    """Dragging the mouse across the timeline pans the visible range."""
    edit_timeline_widget = EditTimelineWidget(loader_with_edited_point.viewer)
    # Zoom in first: fully zoomed out (the default) there's nowhere to
    # pan to, since the full frame range is already in view.
    edit_timeline_widget._on_scroll(
        Mock(
            inaxes=edit_timeline_widget.ax,
            xdata=sum(edit_timeline_widget.ax.get_xlim()) / 2,
            button="up",
        )
    )
    xmin, xmax = edit_timeline_widget.ax.get_xlim()
    cursor = (xmin + xmax) / 2

    edit_timeline_widget._on_mouse_press(
        Mock(inaxes=edit_timeline_widget.ax, xdata=cursor, x=100)
    )
    edit_timeline_widget._on_mouse_motion(
        Mock(x=50)
    )  # dragged left by 50 pixels
    edit_timeline_widget._on_mouse_release(Mock())

    assert edit_timeline_widget.ax.get_xlim() != (xmin, xmax)


def test_mouse_press_outside_axes_starts_no_drag(loader_with_edited_point):
    """A press outside the timeline (or with no xdata) is ignored."""
    edit_timeline_widget = EditTimelineWidget(loader_with_edited_point.viewer)

    edit_timeline_widget._on_mouse_press(Mock(inaxes=None, xdata=1.0, x=100))

    assert edit_timeline_widget._press_pixel_x is None


def test_mouse_motion_without_a_prior_press_is_a_noop(
    loader_with_edited_point,
):
    """Mouse motion before any press on the timeline pans nothing."""
    edit_timeline_widget = EditTimelineWidget(loader_with_edited_point.viewer)
    xlim_before = edit_timeline_widget.ax.get_xlim()

    edit_timeline_widget._on_mouse_motion(Mock(x=50))

    assert edit_timeline_widget.ax.get_xlim() == xlim_before


def test_small_mouse_movement_is_not_treated_as_a_drag(
    loader_with_edited_point,
):
    """Movement below the drag threshold does not pan the timeline."""
    edit_timeline_widget = EditTimelineWidget(loader_with_edited_point.viewer)
    cursor = sum(edit_timeline_widget.ax.get_xlim()) / 2
    edit_timeline_widget._on_mouse_press(
        Mock(inaxes=edit_timeline_widget.ax, xdata=cursor, x=100)
    )
    xlim_before = edit_timeline_widget.ax.get_xlim()

    edit_timeline_widget._on_mouse_motion(Mock(x=100 + DRAG_THRESHOLD_PIXELS))

    assert edit_timeline_widget.ax.get_xlim() == xlim_before
    assert edit_timeline_widget._dragged is False


def test_mouse_release_without_a_prior_press_is_a_noop(
    loader_with_edited_point,
):
    """Releasing without a preceding press on the timeline does nothing."""
    edit_timeline_widget = EditTimelineWidget(loader_with_edited_point.viewer)

    edit_timeline_widget._on_mouse_release(Mock())  # should not raise


def test_release_without_drag_jumps_to_the_clicked_frame(
    loader_with_edited_point,
):
    """A press+release with no real movement in between is a click.

    Exercises the real ``_on_mouse_press``/``_on_mouse_release`` flow,
    unlike the ``click_on_timeline`` fixture, which calls
    ``_handle_click`` directly and so never touches this "was it a
    click or a drag?" bookkeeping.
    """
    viewer = loader_with_edited_point.viewer
    edit_timeline_widget = EditTimelineWidget(viewer)
    edited_frame = 2
    viewer.dims.current_step = (0,) + viewer.dims.current_step[1:]

    edit_timeline_widget._on_mouse_press(
        Mock(
            inaxes=edit_timeline_widget.ax,
            xdata=edited_frame,
            x=100,
            dblclick=False,
        )
    )
    edit_timeline_widget._on_mouse_release(Mock())

    assert viewer.dims.current_step[0] == edited_frame


def test_click_on_timeline_with_no_edited_frames_is_a_noop(
    loader_with_edited_point, click_on_timeline
):
    """Clicking the timeline when nothing is flagged does nothing."""
    viewer = loader_with_edited_point.viewer
    edit_timeline_widget = EditTimelineWidget(viewer)
    edit_timeline_widget._edited_frames = np.array([])
    viewer.dims.current_step = (0,) + viewer.dims.current_step[1:]

    click_on_timeline(edit_timeline_widget, xdata=2)

    assert viewer.dims.current_step[0] == 0


def test_scroll_up_zooms_in_and_down_zooms_out(loader_with_edited_point):
    """Scrolling up shrinks the visible frame range; down grows it."""
    viewer = loader_with_edited_point.viewer
    edit_timeline_widget = EditTimelineWidget(viewer)
    xmin, xmax = edit_timeline_widget.ax.get_xlim()
    cursor = (xmin + xmax) / 2

    edit_timeline_widget._on_scroll(
        Mock(inaxes=edit_timeline_widget.ax, xdata=cursor, button="up")
    )
    zoomed_in_xmin, zoomed_in_xmax = edit_timeline_widget.ax.get_xlim()
    zoomed_in_span = zoomed_in_xmax - zoomed_in_xmin
    assert zoomed_in_span < (xmax - xmin)

    edit_timeline_widget._on_scroll(
        Mock(inaxes=edit_timeline_widget.ax, xdata=cursor, button="down")
    )
    zoomed_out_xmin, zoomed_out_xmax = edit_timeline_widget.ax.get_xlim()
    zoomed_out_span = zoomed_out_xmax - zoomed_out_xmin
    assert zoomed_out_span > zoomed_in_span


@pytest.mark.parametrize(
    "button",
    [
        pytest.param("up", id="zoom_in_floor"),
        pytest.param("down", id="zoom_out_ceiling"),
    ],
)
def test_scroll_repeatedly_clamps_at_span_limit(
    loader_with_edited_point, button
):
    """Scrolling repeatedly in one direction clamps at that span's limit.

    Zooms in a few times first, so the "zoom out" case has room to
    actually grow back towards the ceiling -- the timeline opens
    already fully zoomed out (``_reset_xlim`` runs on construction),
    so without this, scrolling down would trivially no-op from the
    start instead of exercising the ceiling clamp.
    """
    viewer = loader_with_edited_point.viewer
    edit_timeline_widget = EditTimelineWidget(viewer)
    cursor = sum(edit_timeline_widget.ax.get_xlim()) / 2

    def scroll(direction):
        edit_timeline_widget._on_scroll(
            Mock(
                inaxes=edit_timeline_widget.ax, xdata=cursor, button=direction
            )
        )

    for _ in range(3):
        scroll("up")

    for _ in range(50):  # far more scrolls than needed to hit the limit
        scroll(button)

    xmin, xmax = edit_timeline_widget.ax.get_xlim()
    expected_span = (
        MIN_VISIBLE_FRAMES
        if button == "up"
        else max(edit_timeline_widget._max_frame, 1)
    )
    assert xmax - xmin == pytest.approx(expected_span)


@pytest.mark.parametrize(
    "event_kwargs",
    [
        pytest.param({"inaxes": None, "xdata": 5}, id="outside_axes"),
        pytest.param({"xdata": None}, id="no_xdata"),
    ],
)
def test_scroll_outside_axes_or_without_xdata_is_a_noop(
    loader_with_edited_point, event_kwargs
):
    """A scroll event outside the timeline, or with no xdata, is ignored."""
    viewer = loader_with_edited_point.viewer
    edit_timeline_widget = EditTimelineWidget(viewer)
    event_kwargs.setdefault("inaxes", edit_timeline_widget.ax)
    before = edit_timeline_widget.ax.get_xlim()

    edit_timeline_widget._on_scroll(Mock(button="up", **event_kwargs))

    assert edit_timeline_widget.ax.get_xlim() == before


def test_double_click_resets_zoomed_view(
    loader_with_edited_point, click_on_timeline
):
    """Double-clicking the timeline resets it to the full frame range."""
    viewer = loader_with_edited_point.viewer
    edit_timeline_widget = EditTimelineWidget(viewer)
    full_xlim = edit_timeline_widget.ax.get_xlim()
    cursor = sum(full_xlim) / 2

    edit_timeline_widget._on_scroll(
        Mock(inaxes=edit_timeline_widget.ax, xdata=cursor, button="up")
    )
    assert (
        edit_timeline_widget.ax.get_xlim() != full_xlim
    )  # sanity: actually zoomed

    click_on_timeline(edit_timeline_widget, dblclick=True)

    assert edit_timeline_widget.ax.get_xlim() == full_xlim


def test_selecting_non_points_layer_keeps_timeline(loader_with_edited_point):
    """Selecting an unrelated layer must not blank the timeline.

    Selecting e.g. an image layer previously reset ``active_layer`` to
    ``None`` and collapsed the frame axis to 0-1; the timeline should
    instead keep showing the last movement Points layer.
    """
    viewer = loader_with_edited_point.viewer
    edit_timeline_widget = EditTimelineWidget(viewer)
    points_layer = edit_timeline_widget.active_layer
    full_xlim = edit_timeline_widget.ax.get_xlim()

    other_layer = viewer.add_image(np.zeros((4, 4)))
    viewer.layers.selection.active = other_layer

    assert edit_timeline_widget.active_layer is points_layer
    assert edit_timeline_widget.ax.get_xlim() == full_xlim


def test_reselecting_the_active_layer_is_a_noop(
    loader_with_edited_point, mocker
):
    """Re-selecting the layer already shown redraws nothing."""
    edit_timeline_widget = EditTimelineWidget(loader_with_edited_point.viewer)
    redraw = mocker.spy(edit_timeline_widget, "_redraw_bars")

    # same active layer as before
    edit_timeline_widget._on_active_layer_changed()

    redraw.assert_not_called()


def _layer_with_loaded_state(features, live_rows, position_is_nan):
    """Mock a Points layer whose live rows are a subset of ``features``.

    Row ``i`` of ``features`` is loaded on frame ``i``.
    ``position_is_nan`` marks the rows loaded with a NaN position.
    """
    loaded_data = np.zeros((len(features), 4))
    loaded_data[:, 1] = np.arange(len(features))
    loaded_data[position_is_nan, 2:] = np.nan
    return Mock(
        spec=Points,
        metadata={
            MOVEMENT_LAYER_KEY: MovementLayerState(
                LoadedData(loaded_data, features), tracks_layer=None
            )
        },
        data=np.array([[i, 0.0, 0.0] for i in live_rows]).reshape(-1, 3),
        features=features.iloc[live_rows].reset_index(drop=True),
    )


def test_edited_points_lists_moved_then_removed():
    """Dragged and removed points are listed by (frame, individual), one
    row per point, dragged points first.
    """
    loaded_features = pd.DataFrame(
        {
            "time": [0, 0, 1, 1],
            "keypoint": ["k0", "k1", "k0", "k1"],
            "individual": ["a"] * 4,
        }
    )
    loaded_data = np.array(
        [[0, 0, 1, 1], [1, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1]]
    )
    # Both keypoints of frame 0 were dragged; k1 of frame 1 was removed
    live_features = loaded_features.iloc[:3].assign(edited=[True, True, False])
    layer = Mock(
        spec=Points,
        metadata={
            MOVEMENT_LAYER_KEY: MovementLayerState(
                LoadedData(loaded_data, loaded_features), tracks_layer=None
            )
        },
        data=loaded_data[:3, 1:],
        features=live_features,
    )

    points = edited_points(layer)

    assert list(points.itertuples(index=False, name=None)) == [
        (0, "a"),
        (0, "a"),
        (1, "a"),
    ]


def test_removed_points_without_loaded_state():
    """A layer without loaded state has no removed points."""
    frames, individuals = removed_points(Mock(metadata={}))
    assert frames.size == individuals.size == 0


@pytest.mark.parametrize(
    "times, removed_idx",
    [
        pytest.param([0, 1, 2], 1, id="integer_times_fps1"),
        pytest.param([0.0, 0.5, 1.0], 1, id="subsecond_times_fps2"),
        pytest.param([0.0, 0.1, 0.2, 0.3], 2, id="subsecond_times_fps10"),
        pytest.param([0.0, 0.5, 1.0], 2, id="removed_at_last_frame"),
    ],
)
@pytest.mark.parametrize("earlier_session", [True, False])
def test_removed_point_maps_time_to_frame_index(
    times, removed_idx, earlier_session
):
    """A removed point is reported at its frame index, not its time.

    The timeline is indexed by integer frame, but a row's ``time`` is in
    seconds when ``fps`` is set. This holds both for points removed in
    this session (present at load, missing now) and for points removed
    in an earlier session (NaN and ``edited`` at load).
    """
    n = len(times)
    removed_before_load = [
        earlier_session and i == removed_idx for i in range(n)
    ]
    features = pd.DataFrame(
        {
            "time": times,
            "individual": ["id_0"] * n,
            "edited": removed_before_load,
        }
    )
    live_rows = [i for i in range(n) if i != removed_idx]
    layer = _layer_with_loaded_state(
        features, live_rows, position_is_nan=removed_before_load
    )

    frames, individuals = removed_points(layer)

    assert list(zip(frames, individuals, strict=True)) == [
        (removed_idx, "id_0")
    ]


@pytest.mark.parametrize(
    "position_is_nan, edited",
    [
        pytest.param(False, True, id="edited_but_present"),
        pytest.param(True, False, id="missing_at_load_unedited"),
    ],
)
def test_removed_points_ignores_points_not_removed(position_is_nan, edited):
    """Dragged points still present, and points missing at load without
    an ``edited`` flag (i.e. never tracked), are not reported as removed.
    """
    features = pd.DataFrame(
        {
            "time": [0, 1],
            "individual": ["id_0", "id_0"],
            "edited": [edited, False],
        }
    )
    live_rows = [1] if position_is_nan else [0, 1]
    layer = _layer_with_loaded_state(
        features, live_rows, position_is_nan=[position_is_nan, False]
    )

    frames, _ = removed_points(layer)

    assert frames.size == 0


def _timeline_removals(layer):
    """Return the sorted (frame, individual) pairs the timeline flags."""
    frames, individuals = removed_points(layer)
    return sorted(zip(frames.tolist(), individuals.tolist(), strict=True))


def _saved_removals(layer):
    """Save ``layer`` as the save widget does, and return the dataset and
    the sorted (frame, individual) pairs saved as removed points, i.e.
    flagged ``edited`` with a NaN position.
    """
    ds = napari_layers_to_ds(
        points_as_napari=layer.data,
        features=layer.features,
        loaded=layer.metadata[MOVEMENT_LAYER_KEY].loaded,
    )
    removed = (ds["edited"] & ds["position"].isnull().all("space")).transpose(
        "time", "keypoint", "individual"
    )
    frames, _, individual_idx = np.nonzero(removed.values)
    individuals = ds["individual"].values[individual_idx]
    return ds, sorted(zip(frames.tolist(), individuals.tolist(), strict=True))


def test_timeline_removals_match_saved_edits(
    valid_poses_path_and_ds, loaded_points_layer, remove_point, tmp_path
):
    """The timeline flags exactly the points that save marks as removed.

    Covers points removed in the current session and, after saving and
    reloading the file, points removed in an earlier session.
    """
    filepath, ds_loaded = valid_poses_path_and_ds()
    points_layer = loaded_points_layer(filepath, ds_loaded)
    remove_point(points_layer, frame=2, keypoint="centroid", individual="id_0")
    remove_point(points_layer, frame=5, keypoint="left", individual="id_1")

    ds, saved = _saved_removals(points_layer)
    assert saved == [(2, "id_0"), (5, "id_1")]
    assert _timeline_removals(points_layer) == saved

    # Reopen the saved file in a new session and remove one more point
    nc_path = tmp_path / "edited.nc"
    save_dataset(ds, nc_path)
    points_layer = loaded_points_layer(
        nc_path, ds.assign_attrs(source_software="movement")
    )
    remove_point(points_layer, frame=7, keypoint="right", individual="id_0")

    _, saved = _saved_removals(points_layer)
    assert saved == [(2, "id_0"), (5, "id_1"), (7, "id_0")]
    assert _timeline_removals(points_layer) == saved


def test_layer_data_changed_ignores_other_layers(
    loader_with_edited_point, mocker
):
    """Data changes on a layer other than the active one are ignored."""
    edit_timeline_widget = EditTimelineWidget(loader_with_edited_point.viewer)
    redraw = mocker.spy(edit_timeline_widget, "_redraw_bars")

    edit_timeline_widget._on_layer_data_changed(Mock(source=object()))

    redraw.assert_not_called()


@pytest.mark.parametrize("action", [ActionType.CHANGED, ActionType.REMOVED])
def test_editing_a_point_defers_a_redraw(
    loader_with_edited_point, mocker, action
):
    """A drag or removal on the active layer redraws once Qt catches up.

    The redraw is deferred via ``QTimer.singleShot`` so that
    ``DataLoader``'s own handler (which sets the ``edited`` feature
    this widget reads) runs first; run the callback synchronously here
    so the test does not need to pump the Qt event loop.
    """
    edit_timeline_widget = EditTimelineWidget(loader_with_edited_point.viewer)
    mocker.patch(
        "movement.napari.edit_timeline_widget.QTimer.singleShot",
        side_effect=lambda _ms, cb: cb(),
    )
    redraw = mocker.spy(edit_timeline_widget, "_redraw_bars")

    edit_timeline_widget._on_layer_data_changed(
        Mock(source=edit_timeline_widget.active_layer, action=action)
    )

    redraw.assert_called_once()


def test_step_changed_leaves_playhead_alone_without_a_current_step(
    loader_with_edited_point,
):
    """No current step (e.g. dims not yet set up) leaves the playhead put."""
    edit_timeline_widget = EditTimelineWidget(loader_with_edited_point.viewer)
    xdata_before = list(edit_timeline_widget.playhead.get_xdata())
    edit_timeline_widget.viewer = Mock(dims=Mock(current_step=()))

    edit_timeline_widget._on_step_changed()

    assert list(edit_timeline_widget.playhead.get_xdata()) == xdata_before


def test_playhead_and_bars_follow_the_napari_theme(loader_with_edited_point):
    """The playhead and edit-bar colours are taken from the napari theme.

    The playhead is the theme's ``secondary`` colour and collapsed bars
    the theme's ``current`` colour; switching the viewer theme re-styles
    both live (``_apply_theme`` recreates the bars).
    """
    viewer = loader_with_edited_point.viewer
    viewer.theme = "dark"
    edit_timeline_widget = EditTimelineWidget(viewer)

    dark = get_theme("dark")
    assert to_rgba(edit_timeline_widget.playhead.get_color()) == to_rgba(
        dark.secondary.as_hex()
    )
    assert edit_timeline_widget._edit_bar_color == dark.current.as_hex()
    assert _bar_colors(edit_timeline_widget) == [
        to_rgba(dark.current.as_hex())
    ]

    viewer.theme = "light"
    light = get_theme("light")
    assert to_rgba(edit_timeline_widget.playhead.get_color()) == to_rgba(
        light.secondary.as_hex()
    )
    assert edit_timeline_widget._edit_bar_color == light.current.as_hex()
    assert _bar_colors(edit_timeline_widget) == [
        to_rgba(light.current.as_hex())
    ]


def test_lanes_collapse_by_frame_or_split_by_individual(
    loader_with_two_edited_individuals,
):
    """Lane structure follows the "Display individuals" toggle.

    Collapsed (the default): one bar per edited *frame* (individuals
    sharing a frame merge into one bar), no y-ticks and no lane
    dividers. Displaying individuals: one bar per (frame, individual),
    one y-tick per individual, and a divider between each lane pair.
    Toggling back collapses everything again.
    """
    edit_timeline_widget = EditTimelineWidget(
        loader_with_two_edited_individuals.viewer
    )
    n_individuals = len(
        set(edit_timeline_widget.active_layer.features["individual"])
    )

    # Edits are on frames {2, 5}; frame 2 is shared by both individuals.
    assert _n_bars(edit_timeline_widget) == 2
    assert list(edit_timeline_widget.ax.get_yticks()) == []
    assert edit_timeline_widget._lane_dividers == []

    edit_timeline_widget.set_show_individuals(True)

    # (2, id_0), (2, id_1) and (5, id_1) -> three separate bars.
    assert _n_bars(edit_timeline_widget) == 3
    assert len(edit_timeline_widget.ax.get_yticks()) == n_individuals
    assert len(edit_timeline_widget._lane_dividers) == n_individuals - 1

    edit_timeline_widget.set_show_individuals(False)

    assert _n_bars(edit_timeline_widget) == 2
    assert edit_timeline_widget._lane_dividers == []


def test_bar_colours_follow_display_mode_not_edited_data(
    loader_with_two_edited_individuals,
):
    """Bar colours depend on the display mode, not on what was edited.

    Collapsed: every bar is the napari theme's edit-bar colour,
    whatever mix of individuals or keypoints was edited. Displaying
    individuals: each bar takes its individual's face colour, read
    straight from the Points layer. Toggling the option off restores
    the single colour.
    """
    edit_timeline_widget = EditTimelineWidget(
        loader_with_two_edited_individuals.viewer
    )
    single = to_rgba(edit_timeline_widget._edit_bar_color)

    assert _bar_colors(edit_timeline_widget) == [single, single]

    edit_timeline_widget.set_show_individuals(True)
    layer = edit_timeline_widget.active_layer
    # Paint each individual a known, distinctive colour; then redraw.
    # Bars must come back as these exact colours
    known = {"id_0": (1.0, 0.0, 0.0, 1.0), "id_1": (0.0, 0.0, 1.0, 1.0)}
    layer.face_color = np.array(
        [known[ind] for ind in layer.features["individual"]]
    )
    edit_timeline_widget._redraw_bars()

    # id_0 edited on frame 2; id_1 on frames 2 and 5, so  red once, blue twice.
    np.testing.assert_allclose(
        sorted(_bar_colors(edit_timeline_widget)),
        sorted([known["id_0"], known["id_1"], known["id_1"]]),
    )

    edit_timeline_widget.set_show_individuals(False)
    assert _bar_colors(edit_timeline_widget) == [single, single]


def test_bar_color_lookup_falls_back_without_individual_feature(
    loader_with_edited_point,
):
    """Falls back to the shared edit colour if there's no individual data."""
    edit_timeline_widget = EditTimelineWidget(loader_with_edited_point.viewer)
    edit_timeline_widget._show_individuals = True
    edit_timeline_widget.active_layer = Mock(features=pd.DataFrame())

    color_of = edit_timeline_widget._bar_color_lookup()

    assert color_of("id_0") == edit_timeline_widget._edit_bar_color


def test_removal_shown_on_timeline_created_after_it(
    valid_poses_path_and_ds, loaded_data_loader, remove_point
):
    """A removal made before any timeline exists is flagged once one is
    created, e.g. when the first edit auto-expands the edit section.
    Reopening a closed timeline is covered in test_meta_widget.py.
    """
    filepath, ds = valid_poses_path_and_ds()
    loader = loaded_data_loader(filepath, ds)
    points_layer = loader.viewer.layers.selection.active
    remove_point(points_layer, frame=3, keypoint="centroid", individual="id_0")

    timeline = EditTimelineWidget(loader.viewer)

    np.testing.assert_array_equal(timeline._edited_frames, [3])
