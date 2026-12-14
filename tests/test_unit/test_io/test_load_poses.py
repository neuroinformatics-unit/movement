"""Test suite for the load_poses module."""

import warnings

import numpy as np
import pytest
import sleap_io as sio
import xarray as xr

from movement.io import load_poses
from movement.validators.datasets import ValidPosesInputs

expected_values_poses = {
    "vars_dims": {"position": 4, "confidence": 3},
    "dim_names": ValidPosesInputs.DIM_NAMES,
}


def test_load_from_sleap_file(sleap_file, helpers):
    """Test that loading pose tracks from valid SLEAP files
    returns a proper Dataset.
    """
    ds = load_poses.from_sleap_file(sleap_file)
    expected_values = {
        **expected_values_poses,
        "source_software": "SLEAP",
        "file_path": sleap_file,
    }
    helpers.assert_valid_dataset(ds, expected_values)


def test_load_from_sleap_file_without_tracks(sleap_file_without_tracks):
    """Test that loading pose tracks from valid SLEAP files
    with tracks removed returns a dataset that matches the
    original file, except for the individual names which are
    set to default.
    """
    ds_from_trackless = load_poses.from_sleap_file(sleap_file_without_tracks)
    ds_from_tracked = load_poses.from_sleap_file(
        pytest.DATA_PATHS.get("SLEAP_single-mouse_EPM.analysis.h5")
    )
    # Check if the "individual" coordinate matches
    # the assigned default "id_0"
    assert ds_from_trackless.individual.values.tolist() == ["id_0"]
    xr.testing.assert_allclose(
        ds_from_trackless.drop_vars("individual"),
        ds_from_tracked.drop_vars("individual"),
    )


@pytest.mark.parametrize(
    "slp_file, h5_file",
    [
        (
            "SLEAP_single-mouse_EPM.analysis.h5",
            "SLEAP_single-mouse_EPM.predictions.slp",
        ),
        (
            "SLEAP_three-mice_Aeon_proofread.analysis.h5",
            "SLEAP_three-mice_Aeon_proofread.predictions.slp",
        ),
        (
            "SLEAP_three-mice_Aeon_mixed-labels.analysis.h5",
            "SLEAP_three-mice_Aeon_mixed-labels.predictions.slp",
        ),
    ],
)
def test_load_from_sleap_slp_file_or_h5_file_returns_same(slp_file, h5_file):
    """Test that loading pose tracks from SLEAP .slp and .h5 files
    return the same Dataset.
    """
    slp_file_path = pytest.DATA_PATHS.get(slp_file)
    h5_file_path = pytest.DATA_PATHS.get(h5_file)
    ds_from_slp = load_poses.from_sleap_file(slp_file_path)
    ds_from_h5 = load_poses.from_sleap_file(h5_file_path)
    xr.testing.assert_allclose(ds_from_h5, ds_from_slp)


def _write_slp_fixture(
    file_path,
    frame_specs,
    *,
    with_track=False,
):
    """Write a minimal SLEAP .slp file for testing."""
    skeleton = sio.Skeleton([sio.Node("head"), sio.Node("tail")])
    video = sio.Video(filename="dummy.mp4")
    track = sio.Track("mouse_0") if with_track else None
    labeled_frames = []
    for frame_idx, entries in frame_specs:
        instances = []
        for pts, use_track, is_user in entries:
            inst_track = track if use_track else None
            if is_user:
                inst = sio.Instance.from_numpy(
                    np.asarray(pts, dtype=float),
                    skeleton=skeleton,
                    track=inst_track,
                )
            else:
                inst = sio.PredictedInstance.from_numpy(
                    np.asarray(pts, dtype=float),
                    skeleton=skeleton,
                    point_scores=np.array([0.9, 0.8]),
                    track=inst_track,
                )
            instances.append(inst)
        labeled_frames.append(
            sio.LabeledFrame(
                video=video, frame_idx=frame_idx, instances=instances
            )
        )
    sio.save_slp(
        sio.Labels(
            labeled_frames=labeled_frames,
            videos=[video],
            skeletons=[skeleton],
            tracks=[track] if track is not None else [],
        ),
        file_path.as_posix(),
    )
    return file_path


def test_sleap_untracked_multi_instance_warns_and_keeps_last(tmp_path, caplog):
    """Warn when a trackless .slp file drops extra instances per frame."""
    slp_path = _write_slp_fixture(
        tmp_path / "untracked_multi.slp",
        [
            (
                0,
                [
                    ([[1.0, 1.0], [2.0, 2.0]], False, False),
                    ([[3.0, 3.0], [4.0, 4.0]], False, False),
                    ([[5.0, 5.0], [6.0, 6.0]], False, False),
                ],
            ),
            (
                1,
                [
                    ([[10.0, 10.0], [11.0, 11.0]], False, True),
                    ([[20.0, 20.0], [21.0, 21.0]], False, True),
                ],
            ),
        ],
    )
    with caplog.at_level("INFO"):
        ds = load_poses.from_sleap_file(slp_path)

    warnings_logged = [
        r.getMessage() for r in caplog.records if r.levelname == "WARNING"
    ]
    assert len(warnings_logged) == 1
    msg = warnings_logged[0]
    assert "Dropped 3 untracked instance(s)" in msg
    assert "up to 3 per frame" in msg
    assert "only the last instance per frame was kept" in msg
    guide_url = (
        "https://docs.sleap.ai/latest/guides/tracking-and-proofreading/"
    )
    assert guide_url in msg
    assert "Could not find SLEAP Track" in caplog.text
    assert ds.individual.values.tolist() == ["id_0"]
    np.testing.assert_allclose(
        ds.position.isel(time=0, individual=0).values,
        np.array([[5.0, 6.0], [5.0, 6.0]]),
    )
    np.testing.assert_allclose(
        ds.position.isel(time=1, individual=0).values,
        np.array([[20.0, 21.0], [20.0, 21.0]]),
    )


def test_sleap_untracked_single_instance_no_warning(tmp_path, caplog):
    """Single-instance trackless .slp files log INFO only, without WARNING."""
    slp_path = _write_slp_fixture(
        tmp_path / "untracked_single.slp",
        [
            (0, [([[1.0, 2.0], [3.0, 4.0]], False, False)]),
            (1, [([[5.0, 6.0], [7.0, 8.0]], False, False)]),
        ],
    )
    with caplog.at_level("WARNING"):
        load_poses.from_sleap_file(slp_path)
    assert not caplog.records

    caplog.clear()
    with caplog.at_level("INFO"):
        load_poses.from_sleap_file(slp_path)
    assert "Could not find SLEAP Track" in caplog.text


def test_sleap_tracked_with_untracked_instances_warns(tmp_path, caplog):
    """Warn when a tracked .slp file also contains untracked instances."""
    slp_path = _write_slp_fixture(
        tmp_path / "tracked_with_untracked.slp",
        [
            (
                0,
                [
                    ([[1.0, 2.0], [3.0, 4.0]], True, False),
                    ([[5.0, 5.0], [6.0, 6.0]], False, False),
                    ([[7.0, 7.0], [8.0, 8.0]], False, True),
                ],
            ),
            (
                1,
                [
                    ([[9.0, 10.0], [11.0, 12.0]], True, False),
                    ([[13.0, 13.0], [14.0, 14.0]], False, False),
                ],
            ),
        ],
        with_track=True,
    )
    with caplog.at_level("WARNING"):
        ds = load_poses.from_sleap_file(slp_path)

    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert "Dropped 3 untracked instance(s)" in msg
    assert "up to 2 per frame" in msg
    assert "only tracked instances were kept" in msg
    guide_url = (
        "https://docs.sleap.ai/latest/guides/tracking-and-proofreading/"
    )
    assert guide_url in msg
    assert ds.individual.values.tolist() == ["mouse_0"]
    np.testing.assert_allclose(
        ds.position.isel(time=0, individual=0).values,
        np.array([[1.0, 3.0], [2.0, 4.0]]),
    )


def test_sleap_tracked_mixed_labels_no_warning(caplog):
    """Tracked .slp files without untracked instances emit no warning."""
    slp_path = pytest.DATA_PATHS.get(
        "SLEAP_three-mice_Aeon_mixed-labels.predictions.slp"
    )
    with caplog.at_level("WARNING"):
        load_poses.from_sleap_file(slp_path)
    assert not caplog.records


@pytest.mark.parametrize(
    "file_name",
    [
        "DLC_single-wasp.predictions.h5",
        "DLC_single-wasp.predictions.csv",
        "DLC_two-mice.predictions.csv",
    ],
)
def test_load_from_dlc_file(file_name, helpers):
    """Test that loading pose tracks from valid DLC files
    returns a proper Dataset.
    """
    file_path = pytest.DATA_PATHS.get(file_name)
    ds = load_poses.from_dlc_file(file_path)
    expected_values = {
        **expected_values_poses,
        "source_software": "DeepLabCut",
        "file_path": file_path,
    }
    helpers.assert_valid_dataset(ds, expected_values)


@pytest.mark.parametrize(
    "poses_df_fixture, source_software",
    [
        ("valid_dlc_poses_df", "DeepLabCut"),
        ("valid_dlc_poses_df", "LightningPose"),
        ("valid_dlc_poses_df", None),
        ("valid_dlc_3d_poses_df", "DeepLabCut"),
    ],
)
def test_load_from_dlc_style_df(
    poses_df_fixture, source_software, helpers, request
):
    """Test loading pose tracks from DLC-style DataFrames (2D and 3D)."""
    df = request.getfixturevalue(poses_df_fixture)
    ds = load_poses.from_dlc_style_df(df, source_software=source_software)
    expected_values = {
        **expected_values_poses,
        "source_software": source_software,
    }
    helpers.assert_valid_dataset(ds, expected_values)


def test_load_from_dlc_file_csv_or_h5_file_returns_same():
    """Test that loading pose tracks from DLC .csv and .h5 files
    return the same Dataset.
    """
    csv_file_path = pytest.DATA_PATHS.get("DLC_single-wasp.predictions.csv")
    h5_file_path = pytest.DATA_PATHS.get("DLC_single-wasp.predictions.h5")
    ds_from_csv = load_poses.from_dlc_file(csv_file_path)
    ds_from_h5 = load_poses.from_dlc_file(h5_file_path)
    xr.testing.assert_allclose(ds_from_h5, ds_from_csv)


@pytest.mark.filterwarnings(
    "ignore:.*Setting fps to None.:UserWarning",
)
@pytest.mark.parametrize(
    "fps, expected_fps, expected_time_unit",
    [
        (None, None, "frames"),
        (-5, None, "frames"),
        (0, None, "frames"),
        (30, 30, "seconds"),
        (60.0, 60, "seconds"),
    ],
)
def test_fps_and_time_coords(fps, expected_fps, expected_time_unit):
    """Test that time coordinates are set according to the provided fps."""
    ds = load_poses.from_sleap_file(
        pytest.DATA_PATHS.get("SLEAP_three-mice_Aeon_proofread.analysis.h5"),
        fps=fps,
    )
    assert ds.time_unit == expected_time_unit
    if expected_fps is None:
        assert "fps" not in ds.attrs
    else:
        assert ds.fps == expected_fps
        np.testing.assert_allclose(
            ds.coords["time"].data,
            np.arange(ds.sizes["time"], dtype=int) / ds.attrs["fps"],
        )


@pytest.mark.parametrize(
    "file_name",
    [
        "LP_mouse-face_AIND.predictions.csv",
        "LP_mouse-twoview_AIND.predictions.csv",
    ],
)
def test_load_from_lp_file(file_name, helpers):
    """Test that loading pose tracks from valid LightningPose (LP) files
    returns a proper Dataset.
    """
    file_path = pytest.DATA_PATHS.get(file_name)
    ds = load_poses.from_lp_file(file_path)
    expected_values = {
        **expected_values_poses,
        "source_software": "LightningPose",
        "file_path": file_path,
    }
    helpers.assert_valid_dataset(ds, expected_values)


def test_load_from_lp_or_dlc_file_returns_same():
    """Test that loading a single-animal DeepLabCut-style .csv file
    using either the `from_lp_file` or `from_dlc_file` function
    returns the same Dataset (except for the source_software).
    """
    file_path = pytest.DATA_PATHS.get("LP_mouse-face_AIND.predictions.csv")
    ds_drom_lp = load_poses.from_lp_file(file_path)
    ds_from_dlc = load_poses.from_dlc_file(file_path)
    xr.testing.assert_allclose(ds_from_dlc, ds_drom_lp)
    assert ds_drom_lp.source_software == "LightningPose"
    assert ds_from_dlc.source_software == "DeepLabCut"


def test_load_multi_individual_from_lp_file_raises():
    """Test that loading a multi-individual .csv file using the
    `from_lp_file` function raises a ValueError.
    """
    file_path = pytest.DATA_PATHS.get("DLC_two-mice.predictions.csv")
    with pytest.raises(ValueError, match="only supports single-individual"):
        load_poses.from_lp_file(file_path)


@pytest.mark.parametrize("with_frame_array", [True, False])
@pytest.mark.parametrize("fps", [None, 30, 60.0])
@pytest.mark.parametrize("source_software", [None, "SLEAP"])
def test_from_numpy_valid(
    valid_poses_arrays, with_frame_array, fps, source_software, helpers
):
    """Test that loading pose tracks from a multi-animal numpy array
    with valid parameters returns a proper Dataset.
    """
    poses_arrays = valid_poses_arrays("multi_individual_array")
    frame_array = (
        np.arange(1200, 1210).reshape(-1, 1) if with_frame_array else None
    )
    ds = load_poses.from_numpy(
        poses_arrays["position"],
        poses_arrays["confidence"],
        individual_names=["id_0", "id_1"],
        keypoint_names=["centroid", "left", "right"],
        frame_array=frame_array,
        fps=fps,
        source_software=source_software,
    )
    expected_values = {
        **expected_values_poses,
        "source_software": source_software,
        "fps": fps,
    }
    helpers.assert_valid_dataset(ds, expected_values)


def test_load_from_anipose_file():
    """Test that loading pose tracks from an Anipose triangulation
    csv file returns the same Dataset.
    """
    file_path = pytest.DATA_PATHS.get(
        "anipose_mouse-paw_anipose-paper.triangulation.csv"
    )
    ds = load_poses.from_anipose_file(file_path)
    assert ds.position.shape == (246, 3, 6, 1)
    assert ds.confidence.shape == (246, 6, 1)
    assert ds.coords["keypoint"].values.tolist() == [
        "l-base",
        "l-edge",
        "l-middle",
        "r-base",
        "r-edge",
        "r-middle",
    ]


@pytest.mark.parametrize("kwargs", [{}, {"rate": 10.0, "starting_time": 0.0}])
@pytest.mark.parametrize("input_type", ["nwb_file", "nwbfile_object"])
def test_load_from_nwb_file(input_type, kwargs, request):
    """Test loading poses from an NWB file path or NWBFile object.
    ``kwargs`` determine whether the PoseEstimationSeries in the NWB file
    are created with default ``timestamps`` (empty kwargs) or without
    timestamps, by providing ``rate`` and ``starting_time``.
    """
    nwb_file = request.getfixturevalue(input_type)(**kwargs)
    ds_from_file_path = load_poses.from_nwb_file(nwb_file)
    assert ds_from_file_path.sizes == {
        "time": 100,
        "individual": 1,
        "keypoint": 3,
        "space": 2,
    }
    expected_attrs = {
        "ds_type": "poses",
        "fps": 10.0,
        "time_unit": "seconds",
        "source_software": "DeepLabCut",
    }
    if input_type == "nwb_file":
        expected_attrs["source_file"] = nwb_file
    assert ds_from_file_path.attrs == expected_attrs


def test_from_coco_file(coco_keypoint_results_file_valid):
    """Test loading COCO keypoint results and expect a warning about
    cross-frame track identities because image 10 has multiple detections.
    """
    with pytest.warns(UserWarning, match="cross-frame track identities"):
        ds = load_poses.from_coco_file(coco_keypoint_results_file_valid)

    expected = xr.Dataset(
        {
            "position": (
                ("time", "space", "keypoint", "individual"),
                np.array(
                    [
                        [
                            [[10, 50], [30, 70]],
                            [[20, 60], [40, 80]],
                        ],
                        [
                            [[15, np.nan], [35, np.nan]],
                            [[25, np.nan], [45, np.nan]],
                        ],
                    ],
                    dtype=np.float32,
                ),
            ),
            "confidence": (
                ("time", "individual"),
                np.array(
                    [
                        [0.9, 0.8],
                        [0.7, np.nan],
                    ],
                    dtype=np.float32,
                ),
            ),
        },
        coords={
            "time": [0, 10],
            "space": ["x", "y"],
            "keypoint": ["keypoint_0", "keypoint_1"],
            "individual": ["id_0", "id_1"],
        },
    )

    xr.testing.assert_allclose(ds, expected)


# Decorator to suppress the COCO positional assignment warning
ignore_coco_positional_warning = pytest.mark.filterwarnings(
    "ignore:COCO results do not contain cross-frame:UserWarning"
)


@pytest.mark.parametrize(
    "with_annotations, category_as_track, expected_keypoints, "
    "expected_individuals, expected_position",
    [
        pytest.param(
            False,
            False,
            ["keypoint_0", "keypoint_1"],
            ["id_0", "id_1"],
            [
                [[50, 10], [70, 30]],
                [[60, 20], [80, 40]],
            ],
            id="without-annotations-positional",
            marks=ignore_coco_positional_warning,
        ),
        pytest.param(
            False,
            True,
            ["keypoint_0", "keypoint_1"],
            ["1", "2"],
            [
                [[10, 50], [30, 70]],
                [[20, 60], [40, 80]],
            ],
            id="without-annotations-category-as-track",
        ),
        pytest.param(
            True,
            False,
            ["nose", "left_eye"],
            ["id_0", "id_1"],
            [
                [[50, 10], [70, 30]],
                [[60, 20], [80, 40]],
            ],
            id="with-annotations-positional",
            marks=ignore_coco_positional_warning,
        ),
        pytest.param(
            True,
            True,
            ["nose", "left_eye"],
            ["person", "cat"],
            [
                [[10, 50], [30, 70]],
                [[20, 60], [40, 80]],
            ],
            id="with-annotations-category-as-track",
        ),
    ],
)
def test_from_coco_file_naming_and_order(
    coco_keypoint_results_file_categories_out_of_order,
    coco_keypoint_annotations_file_valid,
    with_annotations,
    category_as_track,
    expected_keypoints,
    expected_individuals,
    expected_position,
):
    """Test keypoint and individual naming and ordering for COCO files."""
    annotations_file = (
        coco_keypoint_annotations_file_valid if with_annotations else None
    )

    ds = load_poses.from_coco_file(
        coco_keypoint_results_file_categories_out_of_order,
        annotations_file=annotations_file,
        category_as_track=category_as_track,
    )

    assert list(ds.keypoint.values) == expected_keypoints
    assert list(ds.individual.values) == expected_individuals

    np.testing.assert_allclose(
        ds.position.values[0],
        np.asarray(expected_position, dtype=np.float32),
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "fps, use_frame_numbers_from_file, expected_time",
    [
        pytest.param(None, False, [0, 10], id="frames"),
        pytest.param(None, True, [10, 20], id="frames-from-file"),
        pytest.param(10, False, [0.0, 1.0], id="seconds"),
        pytest.param(10, True, [1.0, 2.0], id="seconds-from-file"),
    ],
)
def test_from_coco_file_time(
    coco_keypoint_results_file_valid,
    fps,
    use_frame_numbers_from_file,
    expected_time,
):
    """Test that image IDs are mapped to time coordinates."""
    ds = load_poses.from_coco_file(
        coco_keypoint_results_file_valid,
        fps=fps,
        use_frame_numbers_from_file=use_frame_numbers_from_file,
        category_as_track=True,  # Avoid positional assignment warning
    )
    np.testing.assert_allclose(ds.time.values, expected_time)


def test_from_coco_file_duplicate_category(
    coco_keypoint_results_file_duplicate_category,
    coco_keypoint_annotations_file_valid,
):
    """Test that duplicate category detections raise an error."""
    with pytest.raises(ValueError, match="multiple detections"):
        load_poses.from_coco_file(
            coco_keypoint_results_file_duplicate_category,
            annotations_file=coco_keypoint_annotations_file_valid,
            category_as_track=True,
        )


@pytest.mark.parametrize(
    "results_fixture, category_as_track, expect_warning",
    [
        pytest.param(
            "coco_keypoint_results_file_categories_out_of_order",
            False,
            True,
            id="positional-multiple-detections",
        ),
        pytest.param(
            "coco_keypoint_results_file_categories_out_of_order",
            True,
            False,
            id="category-as-track",
        ),
        pytest.param(
            "coco_keypoint_results_file_single_detection",
            False,
            False,
            id="positional-single-detection",
        ),
    ],
)
def test_from_coco_file_multiple_detections_warning(
    request,
    category_as_track,
    expect_warning,
    results_fixture,
):
    """Test warning when positional assignment has multiple detections
    otherwise no warning should be raised.
    """
    results_file = request.getfixturevalue(results_fixture)
    expected_context = (
        pytest.warns(UserWarning, match="cross-frame track identities")
        if expect_warning
        else warnings.catch_warnings(action="error")
    )  # Convert unexpected warnings to errors when not expecting a warning
    with expected_context:
        load_poses.from_coco_file(
            results_file,
            category_as_track=category_as_track,
        )
